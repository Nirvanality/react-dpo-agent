"""必做① 采集轨迹：加载题目 -> 跑 ReAct Agent -> 保存轨迹 JSONL。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent import ReActAgent
from src.backend import build_backend
from src.data.load_hotpotqa import load_hotpotqa
from src.utils import get_logger, load_config, resolve_path, setup_logging, write_jsonl

log = get_logger("collect")


def main() -> None:
    parser = argparse.ArgumentParser(description="采集 ReAct 交互轨迹")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--num", type=int, default=None, help="题目数，覆盖 config.evaluate.num_questions")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    num = args.num if args.num is not None else cfg["evaluate"]["num_questions"]

    hotpotqa_path = resolve_path(args.config, cfg, "hotpotqa_file")
    out_dir = resolve_path(args.config, cfg, "trajectories_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("加载 HotpotQA: %s (num=%s)", hotpotqa_path, num)
    items = load_hotpotqa(hotpotqa_path, num=num, shuffle=cfg["evaluate"].get("shuffle", True), seed=cfg["seed"])

    backend = build_backend(cfg)
    agent = ReActAgent(backend, cfg)

    trajectories = []
    for i, item in enumerate(items, 1):
        traj = agent.run(item["question_id"], item["question"], item["gold_answer"], item["context_paragraphs"])
        trajectories.append(traj.to_dict())
        log.info(
            "[%d/%d] %s | success=%s failure=%s steps=%d",
            i, len(items), item["question_id"], traj.success, traj.failure_type, traj.num_tool_calls,
        )

    out_path = out_dir / "trajectories.jsonl"
    write_jsonl(out_path, trajectories)
    n_success = sum(1 for t in trajectories if t["success"])
    log.info("完成：共 %d 条轨迹，成功 %d 条，保存到 %s", len(trajectories), n_success, out_path)


if __name__ == "__main__":
    main()
