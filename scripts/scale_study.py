"""Matched Qwen2.5 scale controls. Run from the project root on the LAN GPU."""
import argparse
import random
import re
import time
from pathlib import Path

import torch
from filelock import FileLock
from transformers import set_seed

from scripts.optional_study import rollout
from scripts.refine_evidence import DATA, OPT, STUDY, OUT as PRIOR, save
from scripts.refine_signatures import grade
from src.agent import ReActAgent
from src.backend import build_backend
from src.course_study import digest, rollout_batch
from src.evidence_completion import verify_batch
from src.passage_policy import document, ranking, support_titles
from src.process_reward import ProcessReward
from src.utils import read_json, read_jsonl, write_json

ROOT = Path("experiments/scale")
COURSE = Path("experiments/course")
M14 = Path("models/Qwen2.5-14B-Instruct")
M7 = Path("../model")
AD14 = ROOT/"react_adapter"
BATCH = 6
SOURCES = ("sel7dpo_prm","sel7base_prm","sel14raw","sel14prm","bm25","all")
CALIBRATION = ("empty","oracle")
ARMS = ("7base","7dpo","14base","14dpo")


def prepare():
    prev=read_json(PRIOR/"protocol.json")
    data=read_json(DATA)
    excluded=set(prev["fresh"]+prev["development"]+prev["old"]+prev["excluded"]+prev["train"])
    norm=lambda r:" ".join(r["question"].casefold().split())
    seen={norm(r) for r in data if r["_id"] in excluded}
    random.Random(415692).shuffle(data)
    new=[]
    for r in data:
        q=norm(r)
        if r["_id"] in excluded or q in seen or re.search(r"\b(?:a|answer)\s*:\s*\S",q):
            continue
        new.append(r["_id"])
        seen.add(q)
        if len(new)==60:
            break
    assert len(set(new))==60 and not set(new)&excluded
    p=dict(prior60=prev["fresh"],new60=new,latency6=prev["development"][:6],excluded=sorted(excluded),
           data=digest(DATA),pairs=digest(PRIOR/"mixed_preferences.jsonl"),prm=digest(OPT/"passage_prm.json"),bonus=prev["bonus"],
           rev14=read_json(ROOT/"model_manifest.json")["sha"],batch=BATCH,seed=415692,
           react=list(ARMS),sources=list(SOURCES),readers=["7","14"],
           primary=["new60 7base vs 14base original ReAct EM","new60 14base vs 14dpo original ReAct EM",
                    "new60 fixed 7DPO+PRM evidence: 7B vs 14B reader EM"],
           inference="Original course ReAct; passage evidence-first reader, greedy, 1400 chars per document; raw and PRM selectors 4 decisions; all/BM25 static controls",
           diagnostics="12 original synthetic arithmetic, 72 fixed MSAgent tasks, batch-one latency on six development questions; transfer existing predictions where identical",
           adjustment="exact paired McNemar and Holm across three new60 primary contrasts; other contrasts exploratory")
    if p["data"]!=prev["sha256"] or p["prm"]!=prev["prm"]:
        raise ValueError("Input fingerprint mismatch")
    path=ROOT/"protocol.json"
    if path.exists():
        if read_json(path)!=p:raise ValueError("Protocol changed")
    else:
        write_json(path,p)
    return p


def config(size):
    if size=="14":
        from scripts.download_scale_model import check_model
        check_model()
    cfg=read_json(COURSE/"protocol.json")["config"]
    cfg["model"]["name"]=str((M7 if size=="7" else M14).resolve())
    return cfg


def load_model(arm):
    size=arm.split("base")[0].split("dpo")[0]
    adapter=None
    if arm.endswith("dpo"):
        adapter=PRIOR/"react_adapter" if size=="7" else AD14
        marker=read_json(adapter/"complete.json")
        if digest(adapter/"adapter_model.safetensors")!=marker["weights"]:
            raise ValueError("Adapter integrity failure")
    return build_backend(config(size),str(adapter) if adapter else None)


def checked(path, ids, key):
    rows=read_jsonl(path) if path.exists() else []
    if len(rows)>len(ids) or [r[key] for r in rows]!=ids[:len(rows)]:
        raise ValueError(f"Incorrect cached order {path}")
    return rows


def measured(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    value=fn()
    torch.cuda.synchronize()
    return value,dict(seconds=time.perf_counter()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def batches(path,ids,key,fn,batch=BATCH):
    rows=checked(path,ids,key)
    while len(rows)<len(ids):
        pos=len(rows)
        group=ids[pos:pos+batch]
        try:
            values,perf=measured(lambda:fn(group))
        except torch.cuda.OutOfMemoryError:
            if batch==1:raise
            batch=max(1,batch//2)
            torch.cuda.empty_cache()
            print(path.stem,"retrying with batch",batch,flush=True)
            continue
        if [v[key] for v in values]!=group:raise ValueError("Bad batch alignment")
        for v in values:
            v["timing"]={**perf,"batch_size":len(values),"start":pos}
        rows.extend(values)
        save(path,rows)
        print(path.stem,len(rows),"/",len(ids),flush=True)
    return rows


def make_item(row):
    return dict(question_id=row["_id"],question=row["question"],gold_answer=row["answer"],
                context_paragraphs=[(t," ".join(s.strip() for s in ss)) for t,ss in row["context"]])


def react(arm,p):
    mdl=load_model(arm)
    agent=ReActAgent(mdl,config("14" if arm.startswith("14") else "7"))
    raw={r["_id"]:r for r in read_json(DATA)}
    run=lambda ids:rollout_batch(agent,[make_item(raw[k]) for k in ids],0.)
    # Warm the kernels before the time-only batch-one probe.
    mdl.generate_batch([[dict(role="user",content="Reply OK.")]],temperature=0.,max_new_tokens=2)
    batches(ROOT/f"latency_{arm}.jsonl",p["latency6"],"question_id",run,1)
    for split in ["prior60","new60"]:
        if not (split=="prior60" and arm.startswith("7")):
            batches(ROOT/f"react_{arm}_{split}.jsonl",p[split],"question_id",run)
    if arm.startswith("14"):
        diag=read_jsonl(PRIOR/"arithmetic_base.jsonl")
        inputs={r["question_id"]:dict(question_id=r["question_id"],question=r["question"],gold_answer=r["gold_answer"],
                context_paragraphs=[("Arithmetic","Addition, subtraction, multiplication and division are arithmetic operations.")]) for r in diag}
        batches(ROOT/f"arith_{arm}.jsonl",list(inputs),"question_id",lambda g:rollout_batch(agent,[inputs[k] for k in g],0.))
    if arm!="7base":
        tasks=read_jsonl(PRIOR/"msagent_tasks.jsonl")
        byid={r["id"]:r for r in tasks}
        def score(g):
            t=[byid[k] for k in g]
            replies=mdl.generate_batch([r["prompt"] for r in t],temperature=0.,max_new_tokens=160)
            return [dict(id=r["id"],kind=r["kind"],variant=r["variant"],reply=s,**grade(r,s)) for r,s in zip(t,replies,strict=True)]
        batches(ROOT/f"schema_{arm}.jsonl",list(byid),"id",score)


def selectors(name,p):
    prm=ProcessReward(read_json(OPT/"passage_prm.json"))
    raw={r["_id"]:r for r in read_json(DATA)}
    size="14" if name=="14" else "7"
    adapter=str(STUDY/"adapters/dpo") if name=="7dpo" else None
    model=build_backend(config(size),adapter)
    for split in (["prior60","new60"] if size=="14" else ["new60"]):
        def go(group):
            items=[document(raw[k]) for k in group]
            cache={}
            modes={"sel14raw":"raw","sel14prm":"prm"} if size=="14" else {f"sel{name}_prm":"prm"}
            result={label:rollout(model,prm,items,mode,p["bonus"],cache) for label,mode in modes.items()}
            return [dict(id=k,titles=[d[0] for d in it["docs"]],traces={label:val[j] for label,val in result.items()})
                    for j,(k,it) in enumerate(zip(group,items,strict=True))]
        batches(ROOT/f"selectors_{name}_{split}.jsonl",p[split],"id",go)


def evidence_sets(split,p,raw):
    ids=p[split]
    def complete(path):
        a=checked(path,ids,"id")
        if len(a)!=len(ids):raise ValueError(f"Missing selectors: {path}")
        return a
    with_titles={}
    for sel in ("7base","7dpo","14"):
        if split=="prior60" and sel!="14":
            records=complete(PRIOR/("base_fresh.jsonl" if sel=="7base" else "dpo_fresh.jsonl"))
            for r in records:
                with_titles.setdefault(r["id"],{})[f"sel{sel}_prm"]=(r["titles"],r["trace"]["opened"])
        else:
            for r in complete(ROOT/f"selectors_{sel}_{split}.jsonl"):
                for label,trace in r["traces"].items():
                    with_titles.setdefault(r["id"],{})[label]=(r["titles"],trace["opened"])
    out={}
    for k in ids:
        item=document(raw[k])
        titles=[d[0] for d in item["docs"]]
        if not all(t==titles for t,_ in with_titles[k].values()):raise ValueError("Passage order mismatch")
        sets={key:v for key,(_,v) in with_titles[k].items()}
        sets.update(static_evidence(raw[k],item))
        out[k]=sets
    return out


def static_evidence(row,item):
    support=support_titles(row)
    return dict(bm25=ranking(item)[:3],all=list(range(len(item["docs"]))),empty=[],
                oracle=[i for i,(title,_) in enumerate(item["docs"]) if title in support])


def readers(size,p):
    early=size=="early7"
    size="7" if early else size
    calibration=dict(sources=list(CALIBRATION),splits=["prior60","new60"],readers=["7","14"],
                     note="Exploratory empty-evidence and oracle-document diagnostics, same reader prompt; oracle uses labels only for this diagnostic.")
    manifest=ROOT/"reader_addendum.json"
    if manifest.exists() and read_json(manifest)!=calibration:raise ValueError("Calibration protocol mismatch")
    write_json(manifest,calibration)
    raw={r["_id"]:r for r in read_json(DATA)}
    model=build_backend(config(size))
    for split in ["prior60","new60"]:
        evidence=({k:static_evidence(raw[k],document(raw[k])) for k in p[split]}
                  if early else evidence_sets(split,p,raw))
        cache={}
        if size=="7" and split=="prior60":
            for f in ["dpo_fresh","base_fresh"]:
                for r in read_jsonl(PRIOR/(f+".jsonl")):
                    key=(r["id"],tuple(r["trace"]["opened"]))
                    cache[key]=dict(answer=r["answer"],notes=r["verification"],origin="prior_7B")
        static_path=ROOT/f"prefill_7_{split}.jsonl"
        if not early and size=="7" and static_path.exists():
            for r in checked(static_path,p[split],"id"):
                for label,pred in r["modes"].items():
                    if pred["opened"]!=evidence[r["id"]][label]:raise ValueError("Static evidence changed")
                    cache[(r["id"],tuple(pred["opened"]))]=dict(answer=pred["answer"],notes=pred["notes"],origin="prefill_7B")
        path=static_path if early else ROOT/f"read_{size}_{split}.jsonl"
        def read(group):
            unique={}
            for k in group:
                item=document(raw[k])
                for opened in evidence[k].values():
                    token=(k,tuple(opened))
                    if token not in cache:unique[token]=(item,opened)
            keys=list(unique)
            for pos in range(0,len(keys),BATCH):
                part=keys[pos:pos+BATCH]
                items,opened=zip(*(unique[t] for t in part))
                preds,notes=verify_batch(model,items,opened)
                cache.update((t,dict(answer=a,notes=n,origin="generated")) for t,a,n in zip(part,preds,notes,strict=True))
            return [dict(id=k,gold=raw[k]["answer"],modes={s:dict(opened=o,**cache[k,tuple(o)]) for s,o in evidence[k].items()}) for k in group]
        batches(path,p[split],"id",read)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["prepare","react","selectors","readers"])
    parser.add_argument("name",nargs="?")
    a=parser.parse_args()
    ROOT.mkdir(exist_ok=True,parents=True)
    with FileLock(str(ROOT/"protocol.lock")):
        p=prepare()
    if a.stage!="prepare":
        with FileLock(str(PRIOR/"gpu.lock")):
            if a.stage=="react":react(a.name,p)
            if a.stage=="selectors":selectors(a.name,p)
            if a.stage=="readers":readers(a.name,p)
