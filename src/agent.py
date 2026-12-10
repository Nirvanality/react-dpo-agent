"""ReAct 主循环：Thought -> Action -> Observation -> ... -> Final Answer。

同时产出结构化 Trajectory，包含成功判定与失败分类（幻觉 / 循环调用 / 参数错误）。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .backend import ModelBackend
from .parser import assistant_turn, detect_loop, parse_action, parse_final_answer
from .prompts import build_messages
from .retriever import HotpotRetriever
from .tools import build_tools
from .utils import exact_match, f1_score, get_logger

log = get_logger("agent")


@dataclass
class Trajectory:
    question_id: str
    question: str
    gold_answer: str
    final_answer: str | None = None
    success: bool = False
    failure_type: str | None = None  # 干净成功为 None；否则为 primary failure type
    num_tool_calls: int = 0
    loop_detected: bool = False
    hallucination_events: int = 0
    param_error_events: int = 0
    loop_events: int = 0
    conversation: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class ReActAgent:
    def __init__(self, backend: ModelBackend, cfg: dict):
        self.backend = backend
        self.agent_cfg = cfg["agent"]
        self.fail_cfg = cfg["failure"]
        self.max_steps = self.agent_cfg["max_steps"]
        self.max_repeat = self.agent_cfg["max_repeat"]
        self.top_k = self.agent_cfg["top_k_retrieval"]
        self.max_retrieval_chars = self.agent_cfg["max_retrieval_chars"]
        self.few_shot = self.agent_cfg.get("few_shot", False)

    def run(
        self,
        question_id: str,
        question: str,
        gold_answer: str,
        context_paragraphs: list[tuple[str, str]],
    ) -> Trajectory:
        session = self.interact(question_id, question, gold_answer, context_paragraphs)
        messages = next(session)
        while True:
            reply = self.backend.generate(messages)
            try:
                messages = session.send(reply)
            except StopIteration as finished:
                return finished.value

    def interact(self, question_id, question, gold_answer, context_paragraphs):
        """Yield the current conversation and receive one assistant turn at a time."""
        retriever = HotpotRetriever(context_paragraphs, top_k=self.top_k, max_chars=self.max_retrieval_chars)
        tools = build_tools(retriever)

        messages = build_messages(question, few_shot=self.few_shot)
        traj = Trajectory(question_id=question_id, question=question, gold_answer=gold_answer)
        traj.conversation = [dict(m) for m in messages]

        action_history: list[tuple[str, str]] = []
        final_answer: str | None = None

        for _step in range(self.max_steps):
            completion = yield messages
            if self.agent_cfg.get("strict_tool_turn", True):
                completion = assistant_turn(completion)
            messages.append({"role": "assistant", "content": completion})
            traj.conversation.append({"role": "assistant", "content": completion})

            action = parse_action(completion)
            final = parse_final_answer(completion)

            # 出现了 Final Answer 且本轮没有 Action -> 正常结束
            if final is not None and not action.ok:
                final_answer = final
                break

            if not action.ok:
                traj.failure_type = "no_action"
                break

            tool = tools.get(action.tool)
            if tool is None:
                # 幻觉：调用了不存在的工具
                traj.hallucination_events += 1
            else:
                result = tool.run(action.args or "")
            traj.num_tool_calls += 1
            action_history.append((action.tool, action.args or ""))

            if detect_loop(action_history, self.max_repeat):
                traj.loop_detected = True
                traj.loop_events += 1
                traj.failure_type = "repeated_call"
                break

            if tool is None:
                obs = f"Observation: Error: unknown tool '{action.tool}'. Available tools: {', '.join(tools)}."
            elif result.ok:
                obs = f"Observation: {result.text}"
            else:
                traj.param_error_events += 1
                obs = f"Observation: Error: {result.error}"

            messages.append({"role": "user", "content": obs})
            traj.conversation.append({"role": "user", "content": obs})

        # 循环结束后仍未得到 Final Answer 的兜底分类
        if final_answer is None and traj.failure_type is None:
            traj.failure_type = "max_steps" if traj.num_tool_calls >= self.max_steps else "no_final"

        traj.final_answer = final_answer
        traj.success = self._is_success(final_answer, gold_answer)

        # 重算 primary failure_type：答案错误，或有任意缺陷事件
        has_defects = traj.hallucination_events > 0 or traj.param_error_events > 0 or traj.loop_events > 0
        if has_defects:
            if traj.loop_events > 0:
                traj.failure_type = "repeated_call"
            elif traj.hallucination_events > 0:
                traj.failure_type = "hallucination"
            else:
                traj.failure_type = "param_error"
        elif traj.success:
            traj.failure_type = None  # 干净成功
        elif traj.failure_type is None:
            traj.failure_type = "wrong_answer"

        return traj

    def _is_success(self, pred: str | None, gold: str | None) -> bool:
        if self.fail_cfg.get("em_success", True):
            return exact_match(pred, gold)
        return f1_score(pred, gold) >= self.fail_cfg.get("f1_threshold", 0.6)
