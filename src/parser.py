"""解析 ReAct 输出：Action / Final Answer 提取与循环调用检测。"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

ACTION_RE = re.compile(r"Action:\s*([A-Za-z_][\w]*)\s*\[(.*)\]\s*$", re.MULTILINE)
FINAL_RE = re.compile(r"Final Answer:\s*(.+?)\s*$", re.DOTALL)


def assistant_turn(text: str) -> str:
    """Keep the assistant's first action; observations belong to the tool runtime."""
    prefix = re.split(r"(?im)^\s*Observation\s*:", text, maxsplit=1)[0].strip()
    action = ACTION_RE.search(prefix)
    return prefix[:action.end()].rstrip() if action else prefix


@dataclass
class ParsedAction:
    tool: str | None = None
    args: str | None = None
    ok: bool = False


def parse_action(text: str) -> ParsedAction:
    m = ACTION_RE.search(text or "")
    if not m:
        return ParsedAction()
    return ParsedAction(tool=m.group(1), args=m.group(2), ok=True)


def parse_final_answer(text: str) -> str | None:
    m = FINAL_RE.search(text or "")
    return m.group(1).strip() if m else None


def detect_loop(action_history: list[tuple[str, str]], max_repeat: int = 3) -> bool:
    """同一 (tool, args) 在整条轨迹中出现 >= max_repeat 次，即判为无效循环调用。

    不要求「连续」出现：模型常常穿插不同查询后又绕回同一动作，
    只按连续重复判定会漏掉这类真实的无效循环（会被误记成 max_steps）。
    """
    if not action_history:
        return False
    counts = Counter(action_history)
    return any(c >= max_repeat for c in counts.values())
