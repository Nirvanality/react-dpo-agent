"""Independent 64-question follow-up on evidence completion and evidence-first answering."""
import argparse
import gc
import random
import re
from contextlib import nullcontext
from pathlib import Path

import torch
from filelock import FileLock

from scripts.summarize_controls import paired,score
from scripts.summarize_study import table
from src.backend import build_backend
from src.course_study import digest
from src.evidence_completion import complete,verify_batch
from src.passage_policy import document,read_prompt,select_batch,support_titles
from src.utils import read_json,read_jsonl,write_json,write_jsonl


def run(args):
    out=args.out
    prev=read_json(args.study/"protocol.json")
    if digest(args.data)!=prev["data_sha256"]:
        raise ValueError("Dataset changed")
    rows=read_json(args.data)
    used=set(prev["excluded"]+prev["train"]+prev["test"])
    key=lambda r:" ".join(r["question"].lower().split())
    seen={key(r) for r in rows if r["_id"] in used}
    random.Random(12620).shuffle(rows)
    test=[]
    for row in rows:
        q=key(row)
        if row["_id"] in used or q in seen or re.search(r"\b(?:a|answer)\s*:\s*\S",q):
            continue
        test.append(row)
        seen.add(q)
        if len(test)==64:
            break
    ids=[r["_id"] for r in test]
    if len(set(ids))!=64:
        raise ValueError("Insufficient new questions")
    cfg=prev["config"]
    cfg["model"]["name"]=str(args.model.resolve())
    plan=dict(seed=12620,test=ids,parent=digest(args.study/"protocol.json"),
              primary=["dpo completed+evidence-first vs dpo raw documents+direct answer",
                       "dpo completed+evidence-first vs base completed+evidence-first"],
              code={p.name:digest(p) for p in [Path(__file__),Path("src/evidence_completion.py"),Path("src/passage_policy.py")]})
    if (out/"protocol.json").exists() and read_json(out/"protocol.json")!=plan:
        raise ValueError("Changed protocol; use a new directory")
    write_json(out/"protocol.json",plan)
    if args.prepare:
        return
    flags={}
    tables=[]
    for name in ("base","dpo"):
        path=out/f"{name}.jsonl"
        saved=read_jsonl(path) if path.exists() else []
        if [r["id"] for r in saved]!=ids[:len(saved)] or len(saved)<64 and len(saved)%6:
            raise ValueError("Mismatched output prefix")
        if len(saved)<64:
            adapter=str(args.study/"adapters"/name) if name=="dpo" else None
            backend=build_backend(cfg,adapter)
            for start in range(len(saved),64,6):
                group=test[start:start+6]
                items=[document(r) for r in group]
                traces=select_batch(backend,items)
                raw=[t["opened"] for t in traces]
                enriched=[complete(x,orig) for x,orig in zip(items,raw,strict=True)]
                with (backend.model.disable_adapter() if adapter else nullcontext()):
                    def direct(chosen):
                        prompts=[read_prompt(x,docs) for x,docs in zip(items,chosen,strict=True)]
                        return [s.strip() for s in backend.generate_batch(prompts,temperature=0.,max_new_tokens=64)]
                    predictions={"raw":direct(raw),"completed":direct(enriched)}
                    predictions["verified"],notes=verify_batch(backend,items,enriched)
                    if name=="base":
                        full=[list(range(len(x["docs"]))) for x in items]
                        predictions["all_direct"]=direct(full)
                        predictions["all_verified"],all_notes=verify_batch(backend,items,full)
                for i,(r,x,tr) in enumerate(zip(group,items,traces,strict=True)):
                    saved.append(dict(id=x["id"],question=x["question"],gold=r["answer"],support=sorted(support_titles(r)),
                                      opened=[x["docs"][j][0] for j in raw[i]],completed=[x["docs"][j][0] for j in enriched[i]],
                                      titles=[t for t,_ in x["docs"]],trace=tr,verification=notes[i],
                                      all_verification=all_notes[i] if name=="base" else None,
                                      answer={k:v[i] for k,v in predictions.items()}))
                tmp=path.with_suffix(".tmp")
                write_jsonl(tmp,saved)
                tmp.replace(path)
                print(name,len(saved),"/ 64",flush=True)
            del backend
            gc.collect()
            torch.cuda.empty_cache()
        for mode in saved[0]["answer"]:
            k=name+"_"+mode
            flags[k],result=score(saved,[r["answer"][mode] for r in saved])
            field="titles" if mode.startswith("all_") else ("opened" if mode=="raw" else "completed")
            evidence=[set(r[field]) for r in saved]
            full=[set(r["support"])<=docs for r,docs in zip(saved,evidence)]
            tables.append(dict(method=k,**result,all_support=sum(full),correct_with_all_support=sum(a and b for a,b in zip(flags[k],full)),
                               mean_passages=sum(map(len,evidence))/len(saved)))
    tests=[]
    for a,b in [("dpo_raw","dpo_verified"),("base_verified","dpo_verified"),("base_all_direct","base_all_verified"),
                ("dpo_completed","dpo_verified"),("dpo_raw","dpo_completed"),("base_all_verified","dpo_verified")]:
        tests.append(dict(control=a,candidate=b,**paired(flags[a],flags[b]),holm_p=""))
    lo,hi=sorted(range(2),key=lambda i:tests[i]["p"])
    tests[lo]["holm_p"]=min(1.,2*tests[lo]["p"])
    tests[hi]["holm_p"]=max(tests[lo]["holm_p"],tests[hi]["p"])
    table(out/"comparison.csv",tables)
    table(out/"paired_tests.csv",tests)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--study",type=Path,default=Path("experiments/passage_policy"))
    p.add_argument("--data",type=Path,default=Path("data/hotpot_dev_distractor_v1.json"))
    p.add_argument("--out",type=Path,default=Path("experiments/evidence_confirm"))
    p.add_argument("--prepare",action="store_true")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    with FileLock(str(a.out/".study.lock"),timeout=0):
        run(a)

