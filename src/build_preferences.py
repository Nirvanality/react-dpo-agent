"""必做② 构造 DPO 偏好对：chosen=干净成功轨迹，rejected=失败/幻觉轨迹。

数据格式（TRL DPOTrainer 直接可用）:
{"prompt": [{"role","content"},...], "chosen": [...], "rejected": [...], "question_id": ..., "rejected_type": ...}
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import get_logger, load_config, read_jsonl, resolve_path, setup_logging, write_jsonl

log = get_logger("preferences")

REJECTED_TYPES = {"hallucination", "repeated_call", "param_error", "max_steps", "wrong_answer", "no_action", "no_final"}


def split_prompt_completion(conversation: list[dict]) -> tuple[list[dict], list[dict]]:
    """conversation 前两条为 system + user（prompt），其余为模型响应轮次（completion）。"""
    prompt = conversation[:2]
    completion = conversation[2:]
    return prompt, completion


def build_dpo_pairs(
    trajectories: list[dict],
    max_pairs: int,
    prefer_same_question: bool = True,
    same_question_only: bool = True,
) -> list[dict]:
    by_qid: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"chosen": [], "rejected": []})
    for t in trajectories:
        if t.get("success") and t.get("failure_type") is None:
            by_qid[t["question_id"]]["chosen"].append(t)
        elif t.get("failure_type") in REJECTED_TYPES:
            by_qid[t["question_id"]]["rejected"].append(t)

    pairs: list[dict] = []

    def make_pair(chosen: dict, rejected: dict) -> dict:
        p, c = split_prompt_completion(chosen["conversation"])
        _, r = split_prompt_completion(rejected["conversation"])
        return {
            "prompt": p,
            "chosen": c,
            "rejected": r,
            "question_id": chosen["question_id"],
            "rejected_type": rejected.get("failure_type"),
        }

    # 1) 同题配对（成功 vs 失败，可比性最强）
    if prefer_same_question:
        for qid, g in by_qid.items():
            if g["chosen"] and g["rejected"] and len(pairs) < max_pairs:
                pairs.append(make_pair(g["chosen"][0], g["rejected"][0]))

    # 2) 跨题补充到上限（same_question_only 时跳过，保证 DPO 的 prompt 一致）
    if (not same_question_only) and len(pairs) < max_pairs:
        all_chosen = [t for g in by_qid.values() for t in g["chosen"]]
        all_rejected = [t for g in by_qid.values() for t in g["rejected"]]
        for c, r in zip(all_chosen, all_rejected):
            if len(pairs) >= max_pairs:
                break
            if c["question_id"] == r["question_id"] and prefer_same_question:
                continue
            pairs.append(make_pair(c, r))

    return pairs[:max_pairs]


def build_sft_examples(trajectories: list[dict], msagent_convs: list[dict] | None = None) -> list[dict]:
    """干净成功轨迹 + 可选 MSAgent-Bench 会话 -> SFT 预热样本。"""
    examples = [{"messages": t["conversation"]} for t in trajectories if t.get("failure_type") is None]
    if msagent_convs:
        for c in msagent_convs:
            examples.append({"messages": c["messages"]})
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="构造 DPO 偏好对")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--trajectories", default=None)
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    traj_path = Path(args.trajectories) if args.trajectories else resolve_path(args.config, cfg, "trajectories_dir") / "trajectories.jsonl"
    prefs_path = resolve_path(args.config, cfg, "preferences_file")

    trajectories = read_jsonl(traj_path)
    log.info("读取轨迹 %d 条", len(trajectories))

    pairs = build_dpo_pairs(
        trajectories,
        cfg["preferences"]["max_pairs"],
        cfg["preferences"]["prefer_same_question"],
        cfg["preferences"].get("same_question_only", True),
    )
    write_jsonl(prefs_path, pairs)
    log.info("偏好对 %d 条 -> %s", len(pairs), prefs_path)

    # 选做：SFT 预热样本（干净成功轨迹 + 可选 MSAgent-Bench）
    msagent_convs = None
    if cfg["preferences"].get("supplement_msagent"):
        msagent_path = resolve_path(args.config, cfg, "msagent_file")
        if Path(msagent_path).exists():
            from src.data.load_msagent import load_msagent
            msagent_convs = load_msagent(msagent_path, num=5000)  # 仅取少量用于 SFT 预热，避免全量 598k
    sft = build_sft_examples(trajectories, msagent_convs)
    write_jsonl(resolve_path(args.config, cfg, "sft_file"), sft)
    log.info("SFT 预热样本 %d 条 -> %s", len(sft), resolve_path(args.config, cfg, "sft_file"))


if __name__ == "__main__":
    main()
