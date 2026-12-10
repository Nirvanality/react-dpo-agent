"""Evaluate selective answer review against the same saved ReAct trajectories."""
import argparse
from math import comb
from pathlib import Path

from scripts.summarize_study import table
from src.answer_policy import answer_batch, select_answer
from src.backend import build_backend
from src.course_study import digest
from src.data.load_hotpotqa import load_hotpotqa
from src.utils import exact_match, f1_score, read_json, read_jsonl


def run(args):
    course, out = args.course, args.out
    protocol = read_json(course/"protocol.json")
    reader_protocol = read_json(out/"protocol.json")
    if digest(args.hotpot) != protocol["data_sha256"]:
        raise ValueError("Dataset differs from the original")
    cfg = protocol["config"]
    cfg["model"]["name"] = str(args.model.resolve())
    model = build_backend(cfg, str(course/"adapters"/"beta_0.1"))
    items = {i["question_id"]: i for i in load_hotpotqa(args.hotpot)}
    scores = []
    batch = reader_protocol["batch"]
    for split, path in [("diagnostic",course/"beta_0.1.jsonl"),("fresh",out/"fresh_react.jsonl")]:
        traces = read_jsonl(path)
        if [t["question_id"] for t in traces] != reader_protocol[split]:
            raise ValueError("Incomplete or mismatched comparison")
        calls = 0
        predictions = []
        for start in range(0,len(traces),batch):
            group = traces[start:start+batch]
            questions = [items[t["question_id"]] for t in group]
            answers, n_calls = answer_batch(model, questions, group)
            for item,t,pred in zip(questions,group,answers,strict=True):
                original = t["final_answer"]
                clean, review = select_answer(item["question"],original)
                predictions.append(dict(question_id=item["question_id"],question=item["question"],gold=item["gold_answer"],
                                        original=original, format_only=clean, selective=pred, review_requested=int(review),
                                        tool_calls=t["num_tool_calls"]))
            calls += n_calls
        table(out/f"{split}_policy.csv",predictions)
        for name in ["original","format_only","selective"]:
            correct = [exact_match(r[name],r["gold"]) for r in predictions]
            base = [exact_match(r["original"],r["gold"]) for r in predictions]
            gained = sum(b and not a for a,b in zip(base,correct))
            lost = sum(a and not b for a,b in zip(base,correct))
            discord = gained + lost
            p = min(1.,2*sum(comb(discord,k) for k in range(min(gained,lost)+1))/2**discord)
            scores.append(dict(split=split,method=name,n=len(base),correct=sum(correct),em=sum(correct)/len(base),
                               f1=sum(f1_score(r[name],r["gold"]) for r in predictions)/len(base),gained=gained,
                               lost=lost,paired_exact_p=p,extra_generations=calls if name=="selective" else 0))
    table(out/"policy_comparison.csv",scores)
    print(scores,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--hotpot",type=Path,default=Path("data/hotpot_dev_distractor_v1.json"))
    parser.add_argument("--course",type=Path,default=Path("experiments/course"))
    parser.add_argument("--out",type=Path,default=Path("experiments/reader"))
    run(parser.parse_args())

