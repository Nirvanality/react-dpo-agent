"""Recompute held-out comparisons and failure tables without inference or training."""
import argparse
import csv
from collections import Counter
from math import comb, sqrt
from pathlib import Path

from src.failure_analysis import FAILURE_TYPES, collect_examples, compute_stats
from src.parser import parse_action, parse_final_answer
from src.utils import exact_match, f1_score, read_json, read_jsonl, write_json


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval(k, n):
    z = 1.95996398454
    p = k / n
    scale = 1 + z*z/n
    centre = (p + z*z/(2*n)) / scale
    half = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / scale
    return [max(0., centre-half), min(1., centre+half)]


def summarize(out):
    protocol = read_json(out / "protocol.json")
    expected = protocol["test"]
    train_ids = set(protocol["train"])
    if train_ids & set(expected) or len(set(expected)) != len(expected):
        raise ValueError("Training/holdout overlap or duplicate holdout IDs")
    pairs = read_jsonl(out / "preferences.jsonl")
    decisions = read_jsonl(out / "decisions.jsonl")
    decision_ids = [p["question_id"] for p in decisions]
    if (len(set(decision_ids)) != len(decision_ids) or not set(decision_ids) <= {p["question_id"] for p in pairs}
        or len({p["question_id"] for p in pairs}) != len(pairs)
        or not all(p["question_id"] in train_ids for p in pairs)):
        raise ValueError("Invalid or mismatched preference IDs")
    pref_stats = dict(training_questions=len(train_ids), collected_trajectories=len(read_jsonl(out/"training_trajectories.jsonl")),
                      paired_questions=len(pairs), decision_pairs=len(decisions), rejected_types=dict(Counter(p["rejected_type"] for p in pairs)))
    def decision_signature(turn):
        text = turn[0]["content"]
        action = parse_action(text)
        return (action.tool, action.args) if action.ok else ("final", parse_final_answer(text))

    changes = Counter()
    for pair in decisions:
        a, b = (decision_signature(pair[k]) for k in ("chosen", "rejected"))
        category = "same_execution" if a == b else ("different_tool_or_stop" if a[0] != b[0] else "different_argument_or_answer")
        changes[category] += 1
    pref_stats["decision_changes"] = dict(changes)
    rows, failures, comparison, examples = [], [], [], {}
    base = None
    for tag in ["baseline"] + [f"beta_{b}" for b in protocol["betas"]]:
        trajectories = read_jsonl(out / f"{tag}.jsonl")
        if [t["question_id"] for t in trajectories] != expected:
            raise ValueError(f"Incomplete or mismatched evaluation: {tag}")
        if base is None:
            base = trajectories
        for current, reference in zip(trajectories, base):
            if current["conversation"][:2] != reference["conversation"][:2] or current["gold_answer"] != reference["gold_answer"]:
                raise ValueError(f"Prompt or reference answer differs: {tag} {current['question_id']}")
            policy = protocol["config"]["failure"]
            pred, gold = current["final_answer"], current["gold_answer"]
            correct = exact_match(pred, gold) if policy["em_success"] else f1_score(pred, gold) >= policy["f1_threshold"]
            if correct != current["success"]:
                raise ValueError(f"Stored success flag differs from rescoring: {tag} {current['question_id']}")
        n = len(trajectories)
        stats = compute_stats(trajectories)
        tools = Counter()
        for t in trajectories:
            for m in t["conversation"]:
                if m["role"] == "assistant" and (a := parse_action(m["content"])).ok:
                    tools[a.tool] += 1
        if sum(tools.values()) != sum(t["num_tool_calls"] for t in trajectories):
            raise ValueError(f"Tool-call count does not match saved actions: {tag}")
        counts = {key:sum(t[key]>0 for t in trajectories) for key in
                  ("hallucination_events", "loop_events", "param_error_events")}
        wins = sum(t["success"] and not b["success"] for t,b in zip(trajectories,base))
        losses = sum(b["success"] and not t["success"] for t,b in zip(trajectories,base))
        flipped = wins + losses
        p = min(1., 2 * sum(comb(flipped,i) for i in range(min(wins,losses)+1)) / 2**flipped)
        lo, hi = interval(stats["success"],n)
        rows.append(dict(model=tag,n=n,correct=stats["success"],success_rate=stats["success_rate"],
                         em_wilson_low=lo,em_wilson_high=hi,
                         mean_answer_f1=sum(f1_score(t["final_answer"],t["gold_answer"]) for t in trajectories)/n,
                         hallucination_rate=counts["hallucination_events"]/n,
                         loop_rate=counts["loop_events"]/n,param_error_rate=counts["param_error_events"]/n,
                         avg_tool_calls=stats["avg_tool_calls"],search_calls=tools["search"],
                         calculator_calls=tools["calculator"],gained=wins,lost=losses,paired_exact_p=p))
        for ft in FAILURE_TYPES:
            k = stats["failure_by_type"][ft]
            failures.append(dict(model=tag,primary_failure=ft,count=k,total=n,rate=k/n))
        examples[tag] = collect_examples(trajectories)
        for t,b in zip(trajectories,base):
            comparison.append(dict(model=tag,question_id=t["question_id"],question=t["question"],gold=t["gold_answer"],
                                   prediction=t["final_answer"],em=int(t["success"]),baseline_em=int(b["success"]),
                                   primary_failure=t["failure_type"],calls=t["num_tool_calls"],baseline_calls=b["num_tool_calls"]))
    table(out/"ablation.csv",rows)
    table(out/"failures.csv",failures)
    table(out/"paired_predictions.csv",comparison)
    write_json(out/"failure_examples.json",examples)
    write_json(out/"summary.json",dict(preferences=pref_stats,models=rows))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    summarize(p.parse_args().out)

