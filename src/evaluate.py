"""必做③④ 评测：跑 N 题，统计成功率 / 幻觉占比 / 循环调用 / 参数错误 / 平均步数。

用法:
  python -m src.evaluate --config configs/config.yaml --num 100                 # 原始 ReAct 基线
  python -m src.evaluate --config configs/config.yaml --num 100 --adapter <path>  # DPO 后 ReAct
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
from src.failure_analysis import compute_stats
from src.utils import get_logger, load_config, resolve_path, setup_logging, write_json, write_jsonl

log = get_logger("evaluate")


def run_eval(cfg: dict, config_path: str, num: int, adapter: str | None, out_dir: Path, tag: str) -> dict:
    hotpotqa_path = resolve_path(config_path, cfg, "hotpotqa_file")
    items = load_hotpotqa(hotpotqa_path, num=num, shuffle=cfg["evaluate"].get("shuffle", True), seed=cfg["seed"])

    eval_cfg = copy.deepcopy(cfg)
    if adapter and eval_cfg["inference"]["backend"] == "vllm":
        log.warning("vLLM 后端不支持直接加载 LoRA，自动切换为 transformers 后端评测 DPO 模型")
        eval_cfg["inference"]["backend"] = "transformers"

    backend = build_backend(eval_cfg, adapter_path=adapter)
    agent = ReActAgent(backend, eval_cfg)

    trajectories = []
    for i, item in enumerate(items, 1):
        traj = agent.run(item["question_id"], item["question"], item["gold_answer"], item["context_paragraphs"])
        trajectories.append(traj.to_dict())
        log.info("[%d/%d] %s success=%s failure=%s steps=%d", i, len(items), item["question_id"], traj.success, traj.failure_type, traj.num_tool_calls)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / f"trajectories_{tag}.jsonl", trajectories)
    stats = compute_stats(trajectories)
    stats["tag"] = tag
    stats["adapter"] = adapter
    write_json(out_dir / f"summary_{tag}.json", stats)

    log.info("[%s] 成功率=%.4f 幻觉占比=%.4f 循环占比=%.4f 参数错占比=%.4f 平均步数=%.2f",
             tag, stats["success_rate"], stats["failure_ratio_by_type"]["hallucination"],
             stats["failure_ratio_by_type"]["repeated_call"], stats["failure_ratio_by_type"]["param_error"],
             stats["avg_tool_calls"])
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="评测 ReAct Agent")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--num", type=int, default=None)
    parser.add_argument("--adapter", default=None, help="DPO/LoRA adapter 路径")
    parser.add_argument("--tag", default=None, help="结果文件后缀，默认 baseline 或 dpo")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    num = args.num if args.num is not None else cfg["evaluate"]["num_questions"]
    results_dir = resolve_path(args.config, cfg, "results_dir")
    tag = args.tag or ("baseline" if args.adapter is None else "dpo")

    run_eval(cfg, args.config, num, args.adapter, results_dir, tag)


if __name__ == "__main__":
    main()
