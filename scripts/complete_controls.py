"""Fill the unaligned-model cells in the reader experiment using matching inference settings."""
import argparse
from pathlib import Path

from filelock import FileLock
from scripts.summarize_study import table
from src.agent import ReActAgent
from src.answer_policy import answer_batch, select_answer
from src.backend import build_backend
from src.course_study import collect, digest
from src.coverage_reader import coverage_batch
from src.data.load_hotpotqa import load_hotpotqa
from src.evidence_reader import read_batch
from src.utils import read_json,read_jsonl,write_json


def run(args):
    out=args.out
    course=Path("experiments/course")
    reader=Path("experiments/reader")
    cfg=read_json(course/"protocol.json")
    split=read_json(reader/"protocol.json")
    if digest(args.data)!=cfg["data_sha256"]:
        raise ValueError("Wrong data")
    items={r["question_id"]:r for r in load_hotpotqa(args.data)}
    params=cfg["config"]
    params["model"]["name"]=str(args.model.resolve())
    model=build_backend(params)
    for name,ids in [("fresh",split["fresh"]),("diagnostic",cfg["test"])]:
        fixed=[items[k] for k in ids]
        batch=split["batch"]
        traces=(collect(ReActAgent(model,params),fixed,batch,0.,out/"fresh_base.jsonl",42)
                if name=="fresh" else read_jsonl(course/"baseline.jsonl"))
        if [t["question_id"] for t in traces]!=ids:
            raise ValueError("Trace ID mismatch")
        rows=[]
        for start in range(0,len(ids),batch):
            group=fixed[start:start+batch]
            tr=traces[start:start+batch]
            selective,_=answer_batch(model,group,tr)
            coverage,_=coverage_batch(model,group,tr)
            snippets,_=read_batch(model,group,tr,False)
            expanded,_=read_batch(model,group,tr,True)
            for i,t,s,c,sn,ex in zip(group,tr,selective,coverage,snippets,expanded,strict=True):
                raw=t["final_answer"]
                rows.append(dict(question_id=i["question_id"],gold=i["gold_answer"],question=i["question"],react=raw,
                                 format_only=select_answer(i["question"],raw)[0],selective=s,coverage=c,snippets=sn,expanded=ex))
        table(out/f"{name}_base.csv",rows)
        print("completed",name,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--data",type=Path,default=Path("data/hotpot_dev_distractor_v1.json"))
    p.add_argument("--out",type=Path,default=Path("experiments/controls"))
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with FileLock(str(args.out/".lock"),timeout=0):
        run(args)

