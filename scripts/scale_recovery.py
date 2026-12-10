"""Exploratory answer recovery only when the strict ReAct trajectory ends without an answer."""
import argparse
from filelock import FileLock

from scripts.scale_study import ARMS,DATA,PRIOR,ROOT,batches,checked,load_model,make_item
from src.evidence_reader import reader_messages
from src.utils import read_json,read_jsonl,write_json


def run(arm):
    p=read_json(ROOT/"protocol.json")
    spec=dict(trigger="no nonblank final answer and executor returned evidence",input="successful observed snippets/calculations only; no reopening",
              generation="same policy backend, one answer call, greedy, at most 64 new tokens",tool_calls_added=0,
              scope="exploratory after observing prior60 strict 14B no_action count; raw metrics retained")
    manifest=ROOT/"recovery_protocol.json"
    if manifest.exists() and read_json(manifest)!=spec:raise ValueError("Recovery protocol changed")
    write_json(manifest,spec)
    model=load_model(arm)
    raw={r["_id"]:r for r in read_json(DATA)}
    for split in ("prior60","new60"):
        path=ROOT/f"react_{arm}_{split}.jsonl"
        if arm.startswith("7") and split=="prior60":
            path=PRIOR/("react_base.jsonl" if arm=="7base" else "react_trained.jsonl")
        ids=p[split]
        originals=checked(path,ids,"question_id")
        if len(originals)!=len(ids):raise ValueError(f"Incomplete {path}")
        by_id={r["question_id"]:r for r in originals}
        def go(group):
            prompts=[]; rows=[]
            for k in group:
                tr=by_id[k]
                answer=tr["final_answer"]
                rows.append(dict(id=k,original=answer,answer=answer,extra_generation=0,
                                 num_tool_calls=tr["num_tool_calls"],strict_failure=tr["failure_type"]))
                if not (answer or "").strip():
                    item=make_item(raw[k])
                    prompt=reader_messages(item["question"],tr["conversation"],item["context_paragraphs"],expand=False)
                    if prompt:prompts.append((len(rows)-1,prompt))
            if prompts:
                replies=model.generate_batch([s for _,s in prompts],temperature=0.,max_new_tokens=64)
                for (i,_),s in zip(prompts,replies,strict=True):
                    rows[i].update(answer=s.strip() or rows[i]["original"],extra_generation=1)
            return rows
        batches(ROOT/f"recover_{arm}_{split}.jsonl",ids,"id",go)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=ARMS)
    args=parser.parse_args()
    with FileLock(str(PRIOR/"gpu.lock")):run(args.arm)
