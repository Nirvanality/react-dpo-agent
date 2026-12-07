"""必做④ β 消融实验：遍历 betas -> DPO 训练 -> 评测 -> 汇总表 CSV/MD。"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluate import run_eval
from src.train_dpo import train
from src.utils import get_logger, load_config, resolve_path, setup_logging

log = get_logger("ablation")


def main() -> None:
    parser = argparse.ArgumentParser(description="DPO 超参 β 消融")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    ab_cfg = cfg["ablation"]
    betas = ab_cfg["betas"]
    num = ab_cfg["num_questions"]
    out_root = Path(ab_cfg["output_dir"])
    if not out_root.is_absolute():
        out_root = Path(args.config).resolve().parent.parent / out_root
    results_dir = resolve_path(args.config, cfg, "results_dir")

    import gc
    import torch

    rows = []
    for beta in betas:
        model_dir = out_root / f"beta_{beta}"
        log.info("===== β=%s =====", beta)
        if (model_dir / "adapter_model.safetensors").exists():
            log.info("β=%s 已训练，跳过训练", beta)
        else:
            train(cfg, args.config, beta, model_dir)
        gc.collect()
        torch.cuda.empty_cache()
        stats = run_eval(cfg, args.config, num, str(model_dir), results_dir, tag=f"beta_{beta}")
        rows.append(
            {
                "beta": beta,
                "success_rate": round(stats["success_rate"], 4),
                "hallucination_rate": round(stats["failure_ratio_by_type"]["hallucination"], 4),
                "repeated_call_rate": round(stats["failure_ratio_by_type"]["repeated_call"], 4),
                "param_error_rate": round(stats["failure_ratio_by_type"]["param_error"], 4),
                "avg_tool_calls": round(stats["avg_tool_calls"], 2),
            }
        )

    csv_path = results_dir / "ablation_table.csv"
    md_path = results_dir / "ablation_table.md"
    header = ["beta", "success_rate", "hallucination_rate", "repeated_call_rate", "param_error_rate", "avg_tool_calls"]

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)

    md_lines = ["# DPO 超参 β 消融\n", "| β | 成功率 | 幻觉占比 | 循环调用占比 | 参数错误占比 | 平均步数 |", "|---|---|---|---|---|---|"]
    for r in rows:
        md_lines.append(f"| {r['beta']} | {r['success_rate']} | {r['hallucination_rate']} | {r['repeated_call_rate']} | {r['param_error_rate']} | {r['avg_tool_calls']} |")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    log.info("消融表 -> %s / %s", csv_path, md_path)
    print("\n".join(md_lines[2:]))


if __name__ == "__main__":
    main()
