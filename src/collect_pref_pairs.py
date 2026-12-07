"""为构造「同题」偏好对：对基线中的失败题目，用更高温度重跑，尝试获得成功轨迹。

背景：基线采集每题只跑一次，导致没有「同一道题同时有成功和失败轨迹」的配对；
而 DPO 要求 chosen/rejected 是同一个 prompt 的两个回答。本脚本重跑失败题目，
把得到的成功轨迹追加进去，使 build_preferences 能配出同题偏好对。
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

log = get_logger("pref_pairs")


def main() -> None:
    parser = argparse.ArgumentParser(description="重跑失败题目，构造同题偏好对数据")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--trajectories", default=None)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    traj_path = (
        Path(args.trajectories)
        if args.trajectories
        else resolve_path(args.config, cfg, "trajectories_dir") / "trajectories.jsonl"
    )
    trajs = read_jsonl(traj_path)
    log.info("基线轨迹 %d 条", len(trajs))

    failed = [t for t in trajs if t.get("failure_type") is not None]
    log.info("失败题目 %d 个，将用 temperature=%.2f 重跑（最多 %d 次/题）", len(failed), args.temperature, args.max_attempts)

    # 加载全部 HotpotQA，按 id 建索引，拿到每题 context（避免依赖 shuffle 顺序）
    hotpotqa_path = resolve_path(args.config, cfg, "hotpotqa_file")
    all_items = load_hotpotqa(hotpotqa_path, num=-1)
    id2item = {it["question_id"]: it for it in all_items}

    eval_cfg = copy.deepcopy(cfg)
    eval_cfg["inference"]["temperature"] = args.temperature
    backend = build_backend(eval_cfg)
    agent = ReActAgent(backend, eval_cfg)

    new_success: list[dict] = []
    n_ok = 0
    for t in failed:
        qid = t["question_id"]
        item = id2item.get(qid)
        if item is None:
            log.warning("找不到题目 %s，跳过", qid)
            continue
        got = False
        for attempt in range(1, args.max_attempts + 1):
            traj = agent.run(qid, item["question"], item["gold_answer"], item["context_paragraphs"])
            if traj.success and traj.failure_type is None:
                new_success.append(traj.to_dict())
                log.info("[ok] %s 第 %d 次尝试成功", qid, attempt)
                got = True
                n_ok += 1
                break
            log.info("[..] %s 第 %d 次失败 (%s)", qid, attempt, traj.failure_type)
        if not got:
            log.info("[x] %s 未获得成功", qid)

    out = Path(args.out) if args.out else resolve_path(args.config, cfg, "trajectories_dir") / "trajectories_for_pref.jsonl"
    write_jsonl(out, trajs + new_success)
    log.info("完成：新增成功 %d 条，合并文件 %d 条 -> %s", n_ok, len(trajs) + n_ok, out)
    log.info("下一步：python -m src.build_preferences --config %s --trajectories %s", args.config, out)


if __name__ == "__main__":
    main()
