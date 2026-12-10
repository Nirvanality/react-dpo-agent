"""Re-score the fixed 120 questions from saved trajectories without a GPU."""
from collections import Counter
from pathlib import Path
from statistics import mean

from scripts.summarize_controls import paired
from scripts.summarize_study import interval, table
from src.parser import parse_action
from src.utils import exact_match, f1_score, read_json, read_jsonl

ROOT = Path("experiments/action_beta")


def summarize():
    protocol = read_json(ROOT / "protocol.json")
    ids = protocol["ids"]
    if len(set(ids)) != len(ids) or set(ids) & set(protocol["excluded"]):
        raise ValueError("Holdout IDs invalid")
    scores, metrics, failures = {}, [], []
    reference = None
    by_question = []
    for arm in protocol["arms"]:
        rows = read_jsonl(ROOT / f"react_{arm}.jsonl")
        if [r["question_id"] for r in rows] != ids:
            raise ValueError(f"Incomplete or misordered arm {arm}")
        inputs = [(r["question"], r["gold_answer"], r["conversation"][:2]) for r in rows]
        if reference is None:
            reference = inputs
            by_question = [dict(id=r["question_id"], question=r["question"], gold=r["gold_answer"]) for r in rows]
        elif inputs != reference:
            raise ValueError(f"Mismatched prompts or gold in arm {arm}")
        flags = [exact_match(r["final_answer"], r["gold_answer"]) for r in rows]
        if flags != [r["success"] for r in rows]:
            raise ValueError(f"Incorrect exact matches in arm {arm}")
        for item, r, flag in zip(by_question, rows, flags, strict=True):
            item[arm+"_answer"] = r["final_answer"]
            item[arm+"_correct"] = int(flag)
            item[arm+"_calls"] = r["num_tool_calls"]
            acts = [parse_action(m["content"]) for m in r["conversation"] if m["role"] == "assistant"]
            calls = Counter((a.tool, a.args) for a in acts if a.ok)
            unknown = sum(n for (t, _), n in calls.items() if t not in {"search","calculator"})
            loop = max(calls.values(), default=0) >= 3
            if (sum(calls.values()), unknown, loop) != (r["num_tool_calls"], r["hallucination_events"], bool(r["loop_events"])):
                raise ValueError(f"Tool events disagree with trajectory {r['question_id']}")
        scores[arm] = flags
        n = len(rows)
        correct = sum(flags)
        lo, hi = interval(correct,n)
        row = dict(arm=arm, n=n, correct=correct, success_rate=correct/n, wilson_low=lo, wilson_high=hi,
                   answer_f1=mean(f1_score(r["final_answer"],r["gold_answer"]) for r in rows),
                   avg_tool_calls=mean(r["num_tool_calls"] for r in rows))
        for label, attr in [("unknown","hallucination_events"),("loop","loop_events"),("parameter","param_error_events")]:
            affected = sum(r[attr] > 0 for r in rows)
            row[label+"_n"] = affected
            row[label+"_rate"] = affected/n
        metrics.append(row)
        for label, count in Counter(r["failure_type"] or "clean_success" for r in rows).items():
            failures.append(dict(arm=arm,primary=label,count=count,n=n,rate=count/n))
    comparisons = [dict(reference="0.1", other=a, **paired(scores["0.1"],scores[a])) for a in ["0.01","0.5"]]
    running = 0.
    for i, comp in enumerate(sorted(comparisons,key=lambda c:c["p"])):
        running = max(running, min(1.,(len(comparisons)-i)*comp["p"]))
        comp["holm_p"] = running
    table(ROOT/"ablation.csv",metrics)
    table(ROOT/"paired.csv",comparisons)
    table(ROOT/"failures.csv",failures)
    table(ROOT/"predictions.csv",by_question)


if __name__ == "__main__":
    summarize()
