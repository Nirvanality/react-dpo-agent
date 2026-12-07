"""为「成功题」补齐同题失败轨迹（rejected），用于扩充偏好对。

对「只有成功、没有失败」的题目，用较高温度重跑，尝试制造一条失败轨迹，
使每题同时拥有 chosen(成功) 与 rejected(失败)，从而配出同题偏好对。
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent import ReActAgent
from src.backend import build_backend
from src.data.load_hotpotqa import load_hotpotqa
from src.utils import get_logger, load_config, read_jsonl, resolve_path, setup_logging, write_jsonl

log = get_logger("pref_rejected")


def main() -> None:
    parser = argparse.ArgumentParser(description="为成功题补齐同题失败轨迹")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--trajectories", default=None)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-attempts", type=int, default=4)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    traj_path = (
        Path(args.trajectories)
        if args.trajectories
        else resolve_path(args.config, cfg, "trajectories_dir") / "trajectories_for_pref.jsonl"
    )
    trajs = read_jsonl(traj_path)
    log.info("读取轨迹 %d 条", len(trajs))

    # 找出「只有成功、没有失败」的题目
    has_rejected = {t["question_id"] for t in trajs if t.get("failure_type") is not None}
    success_only: list[dict] = []
    seen: set[str] = set()
    for t in trajs:
        qid = t["question_id"]
        if t.get("failure_type") is None and qid not in has_rejected and qid not in seen:
            success_only.append(t)
            seen.add(qid)
    log.info("成功但缺少失败轨迹的题目 %d 个", len(success_only))

    hotpotqa_path = resolve_path(args.config, cfg, "hotpotqa_file")
    all_items = load_hotpotqa(hotpotqa_path, num=-1)
    id2item = {it["question_id"]: it for it in all_items}

    eval_cfg = copy.deepcopy(cfg)
    eval_cfg["inference"]["temperature"] = args.temperature
    backend = build_backend(eval_cfg)
    agent = ReActAgent(backend, eval_cfg)

    new_fail: list[dict] = []
    n_ok = 0
    for t in success_only:
        qid = t["question_id"]
        item = id2item.get(qid)
        if item is None:
            log.warning("找不到题目 %s", qid)
            continue
        got = False
        for attempt in range(1, args.max_attempts + 1):
            traj = agent.run(qid, item["question"], item["gold_answer"], item["context_paragraphs"])
            if traj.failure_type is not None:
                new_fail.append(traj.to_dict())
                log.info("[ok] %s 第 %d 次获得失败轨迹 (%s)", qid, attempt, traj.failure_type)
                got = True
                n_ok += 1
                break
            log.info("[..] %s 第 %d 次仍成功", qid, attempt)
        if not got:
            log.info("[x] %s 未获得失败轨迹", qid)

    out = Path(args.out) if args.out else resolve_path(args.config, cfg, "trajectories_dir") / "trajectories_for_pref.jsonl"
    write_jsonl(out, trajs + new_fail)
    log.info("完成：新增失败 %d 条，合并文件 %d 条 -> %s", n_ok, len(trajs) + n_ok, out)
    log.info("下一步：python -m src.build_preferences --config %s --trajectories %s", args.config, out)


if __name__ == "__main__":
    main()
