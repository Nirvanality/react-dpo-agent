"""Measure one extra question-based search and evidence verification on both paired splits."""
import argparse
from math import comb
from pathlib import Path

from scripts.summarize_study import table
from src.backend import build_backend
from src.course_study import digest
from src.coverage_reader import coverage_batch
from src.data.load_hotpotqa import load_hotpotqa
from src.utils import exact_match, f1_score, read_json, read_jsonl


def run(args):
    out,course = args.out,args.course
    protocol = read_json(course/"protocol.json")
    if protocol["data_sha256"] != digest(args.hotpot):
        raise ValueError("Dataset changed")
    cfg = protocol["config"]
    cfg["model"]["name"] = str(args.model.resolve())
    backend = build_backend(cfg, str(course/"adapters"/"beta_0.1"))
    data = {row["question_id"]:row for row in load_hotpotqa(args.hotpot)}
    fixed = read_json(out/"protocol.json")
    metrics = []
    for split,file in [("diagnostic",course/"beta_0.1.jsonl"),("fresh",out/"fresh_react.jsonl")]:
        traces = read_jsonl(file)
        if [t["question_id"] for t in traces] != fixed[split]:
            raise ValueError("Unexpected trace IDs")
        predictions = []
        for start in range(0,len(traces),fixed["batch"]):
            group = traces[start:start+fixed["batch"]]
            answers,titles = coverage_batch(backend,[data[t["question_id"]] for t in group],group)
            for t,a,extra in zip(group,answers,titles,strict=True):
                gold = t["gold_answer"]
                predictions.append(dict(question_id=t["question_id"],question=t["question"],gold=gold,
                                        original=t["final_answer"],prediction=a,extra_titles=" | ".join(extra),
                                        extra_search=int(bool(extra)),base_em=int(exact_match(t["final_answer"],gold)),
                                        em=int(exact_match(a,gold)),f1=f1_score(a,gold)))
        table(out/f"{split}_coverage.csv",predictions)
        gained=sum(r["em"]>r["base_em"] for r in predictions)
        lost=sum(r["em"]<r["base_em"] for r in predictions)
        n=len(predictions)
        flips=gained+lost
        metrics.append(dict(split=split,n=n,correct=sum(r["em"] for r in predictions),
                            f1=sum(r["f1"] for r in predictions)/n,gained=gained,lost=lost,
                            paired_exact_p=min(1.,2*sum(comb(flips,k) for k in range(min(gained,lost)+1))/2**flips),
                            extra_searches=sum(r["extra_search"] for r in predictions),extra_generations=n))
    table(out/"coverage_comparison.csv",metrics)
    print(metrics,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--course",type=Path,default=Path("experiments/course"))
    parser.add_argument("--out",type=Path,default=Path("experiments/reader"))
    parser.add_argument("--hotpot",type=Path,default=Path("data/hotpot_dev_distractor_v1.json"))
    run(parser.parse_args())

