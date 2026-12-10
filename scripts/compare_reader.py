"""Paired comparison of the existing DPO agent and two evidence-reader settings."""
import argparse
from math import comb
from pathlib import Path
from filelock import FileLock

from scripts.summarize_study import table
from src.agent import ReActAgent
from src.backend import build_backend
from src.course_study import collect, digest
from src.data.load_hotpotqa import load_hotpotqa
from src.evidence_reader import read_batch
from src.utils import exact_match, f1_score, read_json, read_jsonl, write_json


def run(args):
    course, out = args.course, args.out
    protocol = read_json(course/"protocol.json")
    if digest(args.hotpot) != protocol["data_sha256"]:
        raise ValueError("Dataset differs from the course protocol")
    adapter = course/"adapters"/"beta_0.1"
    cfg = protocol["config"]
    cfg["model"]["name"] = str(args.model.resolve())
    rows = load_hotpotqa(args.hotpot, shuffle=True, seed=731)
    by_id = {i["question_id"]:i for i in rows}
    excluded = set(protocol["train"] + protocol["test"] + protocol["excluded_pilot"])
    fresh = [i for i in rows if i["question_id"] not in excluded][:args.count]
    old = [by_id[k] for k in protocol["test"]]
    if len(fresh) != args.count or len({i["question_id"] for i in fresh}) != args.count:
        raise ValueError("Insufficient unique holdout questions")
    prior = course/"beta_0.1.jsonl"
    source = Path(__file__).resolve().parents[1]
    manifest = dict(primary="expanded", comparator="react", secondary="snippets", seed=731,
                    fresh=[i["question_id"] for i in fresh], diagnostic=protocol["test"], batch=protocol["batch"],
                    course_protocol_sha256=digest(course/"protocol.json"), old_trace_sha256=digest(prior),
                    adapter_sha256=digest(adapter/"adapter_model.safetensors"),
                    code={str(f.relative_to(source)):digest(f) for f in [Path(__file__).resolve(), *sorted((source/"src").rglob("*.py"))]})
    if (out/"protocol.json").exists() and read_json(out/"protocol.json") != manifest:
        raise ValueError("Choose a new output directory for a changed protocol")
    write_json(out/"protocol.json", manifest)
    model = build_backend(cfg, str(adapter))
    batch = protocol["batch"]
    metrics = []
    for split, items in [("diagnostic",old), ("fresh",fresh)]:
        traces = (read_jsonl(prior) if split=="diagnostic" else
                  collect(ReActAgent(model,cfg), items,batch,0.,out/"fresh_react.jsonl",42))
        data = [dict(question_id=i["question_id"], question=i["question"], gold=i["gold_answer"],
                     react=t["final_answer"], tool_calls=t["num_tool_calls"]) for i,t in zip(items,traces,strict=True)]
        generations = {"react":0}
        for name in ["snippets", "expanded"]:
            generations[name] = 0
            for start in range(0,len(items),batch):
                answers,n = read_batch(model,items[start:start+batch],traces[start:start+batch],name=="expanded")
                generations[name] += n
                for r,answer in zip(data[start:start+batch],answers,strict=True):
                    r[name] = answer
        table(out/f"{split}_predictions.csv",data)
        for name in ["react","snippets","expanded"]:
            before = [exact_match(r["react"],r["gold"]) for r in data]
            after = [exact_match(r[name],r["gold"]) for r in data]
            won = sum(b and not a for a,b in zip(before,after))
            lost = sum(a and not b for a,b in zip(before,after))
            n = len(data)
            p = min(1.,2*sum(comb(won+lost,k) for k in range(min(won,lost)+1))/2**(won+lost))
            metrics.append(dict(split=split,method=name,n=n,correct=sum(after),em=sum(after)/n,
                                f1=sum(f1_score(r[name],r["gold"]) for r in data)/n,gained=won,lost=lost,
                                paired_exact_p=p,tool_calls=sum(r["tool_calls"] for r in data),
                                extra_generations=generations[name]))
        table(out/"comparison.csv",metrics)
        print(split,metrics[-3:],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course",type=Path,default=Path("experiments/course"))
    parser.add_argument("--out",type=Path,default=Path("experiments/reader"))
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--hotpot",type=Path,default=Path("data/hotpot_dev_distractor_v1.json"))
    parser.add_argument("--count",type=int,default=64)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    args.out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(args.out/".reader.lock"),timeout=0):
        run(args)

