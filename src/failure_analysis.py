"""必做① 失败分类与统计：读轨迹 -> 汇总统计表(CSV/MD) -> 各类失败案例。"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import get_logger, load_config, read_jsonl, resolve_path, setup_logging, write_json

log = get_logger("failure")

FAILURE_TYPES = ["hallucination", "repeated_call", "param_error", "max_steps", "no_action", "no_final", "wrong_answer"]

TYPE_LABELS = {
    "hallucination": "工具幻觉",
    "repeated_call": "无效循环调用",
    "param_error": "参数填写错误",
    "max_steps": "步数用尽",
    "no_action": "无有效动作",
    "no_final": "缺少最终答案",
    "wrong_answer": "答案错误",
}


def compute_stats(trajectories: list[dict]) -> dict:
    total = len(trajectories)
    success = sum(1 for t in trajectories if t.get("success"))
    clean = sum(1 for t in trajectories if t.get("failure_type") is None)

    per_type = {ft: 0 for ft in FAILURE_TYPES}
    for t in trajectories:
        ft = t.get("failure_type")
        if ft in per_type:
            per_type[ft] += 1

    total_hallu = sum(t.get("hallucination_events", 0) for t in trajectories)
    total_param = sum(t.get("param_error_events", 0) for t in trajectories)
    total_loop = sum(t.get("loop_events", 0) for t in trajectories)

    tool_calls = [t.get("num_tool_calls", 0) for t in trajectories]
    avg_steps = sum(tool_calls) / max(1, total)
    fail_calls = [t["num_tool_calls"] for t in trajectories if not t.get("success")]
    avg_fail_steps = sum(fail_calls) / max(1, len(fail_calls))

    return {
        "total": total,
        "success": success,
        "success_rate": success / max(1, total),
        "clean_success": clean,
        "clean_success_rate": clean / max(1, total),
        "failure_by_type": per_type,
        "failure_ratio_by_type": {ft: per_type[ft] / max(1, total) for ft in FAILURE_TYPES},
        "event_totals": {"hallucination": total_hallu, "param_error": total_param, "repeated_call": total_loop},
        "avg_tool_calls": avg_steps,
        "avg_fail_tool_calls": avg_fail_steps,
    }


def collect_examples(trajectories: list[dict], per_type: int = 3) -> dict:
    examples: dict[str, list[dict]] = {ft: [] for ft in FAILURE_TYPES}
    for t in trajectories:
        ft = t.get("failure_type")
        if ft in examples and len(examples[ft]) < per_type:
            examples[ft].append(
                {
                    "question_id": t.get("question_id"),
                    "question": t.get("question"),
                    "gold_answer": t.get("gold_answer"),
                    "final_answer": t.get("final_answer"),
                    "num_tool_calls": t.get("num_tool_calls"),
                    "conversation": t.get("conversation"),
                }
            )
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="失败分类统计")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--trajectories", default=None, help="轨迹 JSONL，默认 config.paths.trajectories_dir/trajectories.jsonl")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    traj_path = Path(args.trajectories) if args.trajectories else resolve_path(args.config, cfg, "trajectories_dir") / "trajectories.jsonl"
    results_dir = resolve_path(args.config, cfg, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)

    trajectories = read_jsonl(traj_path)
    stats = compute_stats(trajectories)

    # CSV
    csv_path = results_dir / "failure_stats.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["指标", "数量", "占比"])
        w.writerow(["总样本", stats["total"], 1.0])
        w.writerow(["成功(答案正确)", stats["success"], f"{stats['success_rate']:.4f}"])
        w.writerow(["干净成功(无缺陷)", stats["clean_success"], f"{stats['clean_success_rate']:.4f}"])
        for ft in FAILURE_TYPES:
            w.writerow([TYPE_LABELS[ft], stats["failure_by_type"][ft], f"{stats['failure_ratio_by_type'][ft]:.4f}"])
        w.writerow(["平均工具调用步数", f"{stats['avg_tool_calls']:.2f}", ""])
        w.writerow(["失败样本平均步数", f"{stats['avg_fail_tool_calls']:.2f}", ""])

    # Markdown
    md_path = results_dir / "failure_stats.md"
    lines = ["# 失败案例统计\n", "| 指标 | 数量 | 占比 |", "|---|---|---|"]
    lines.append(f"| 总样本 | {stats['total']} | 1.0000 |")
    lines.append(f"| 成功(答案正确) | {stats['success']} | {stats['success_rate']:.4f} |")
    lines.append(f"| 干净成功(无缺陷) | {stats['clean_success']} | {stats['clean_success_rate']:.4f} |")
    for ft in FAILURE_TYPES:
        lines.append(f"| {TYPE_LABELS[ft]} | {stats['failure_by_type'][ft]} | {stats['failure_ratio_by_type'][ft]:.4f} |")
    lines.append(f"| 平均工具调用步数 | {stats['avg_tool_calls']:.2f} | |")
    lines.append(f"| 失败样本平均步数 | {stats['avg_fail_tool_calls']:.2f} | |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 失败案例
    examples = collect_examples(trajectories)
    write_json(results_dir / "failure_examples.json", examples)

    log.info("统计完成 -> %s / %s / %s", csv_path, md_path, results_dir / "failure_examples.json")
    print("\n".join(lines[1:]))


if __name__ == "__main__":
    main()
