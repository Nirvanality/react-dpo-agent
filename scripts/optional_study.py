"""Evaluate DPO and online GRPO with and without a learned process reward."""
import argparse
import gc
import random
import re
from pathlib import Path

import torch
from filelock import FileLock

from src.backend import build_backend
from src.course_study import digest
from src.evidence_completion import verify_batch
from src.passage_policy import document,parse,state,support_titles
from src.process_reward import ProcessReward,action_slot,choose,features,fit_network,labelled_states,labels
from src.utils import read_json,read_jsonl,write_json,write_jsonl


def prepare(out,raw,data,study):
    parent=read_json(study/"protocol.json")
    if digest(data)!=parent["data_sha256"]:
        raise ValueError("Wrong HotpotQA file")
    prior=read_json(Path("experiments/evidence_confirm/protocol.json"))
    used=set(parent["excluded"]+parent["train"]+parent["test"]+prior["test"])
    key=lambda r:" ".join(r["question"].casefold().split())
    seen={key(r) for r in raw if r["_id"] in used}
    rows=list(raw)
    random.Random(48403).shuffle(rows)
    ids=[]
    for r in rows:
        text=key(r)
        if r["_id"] in used or text in seen or re.search(r"\b(?:a|answer)\s*:\s*\S",text):
            continue
        ids.append(r["_id"])
        seen.add(text)
        if len(ids)==144:
            break
    if len(set(ids))!=144:
        raise ValueError("Insufficient clean questions")
    manifest=dict(train=parent["train"],development=ids[:24],test=ids[24:],excluded=sorted(used),seed=48403,
                  data_sha256=parent["data_sha256"],budget=4,batch=6,reader="frozen base evidence-first, no document top-up",
                  primary=["DPO+PRM vs DPO: all annotated supporting titles opened","GRPO vs DPO: answer EM"],
                  adjust="Holm for two primary tests",bonuses=[0.,.1,.25,.45,.7,1.01],
                  tuning="development fixed-state macro useful-action rate, DPO proposal, smaller bonus breaks ties",
                  grpo=digest(out/"grpo_adapter"/"adapter_model.safetensors"),dpo=digest(study/"adapters/dpo/adapter_model.safetensors"),
                  source={p.name:digest(p) for p in [Path(__file__),Path("src/process_reward.py"),Path("src/passage_policy.py"),Path("src/evidence_completion.py")]})
    dest=out/"protocol.json"
    if dest.exists() and read_json(dest)!=manifest:
        raise ValueError("Changed evaluation protocol")
    write_json(dest,manifest)
    return manifest


def train_prm(rows,ids,out):
    x,y,w=[],[],[]
    for qid in ids:
        r=rows[qid]
        item=document(r)
        for opened in labelled_states(r):
            target=labels(item,opened,support_titles(r))
            x.extend(features(item,opened))
            y.extend(target)
            w.extend([1/len(target)]*len(target))
    params=fit_network(x,y,w)
    write_json(out/"passage_prm.json",params)
    write_json(out/"prm_training.json",dict(actions=len(y),positive=sum(y),questions=len(ids),states=sum(len(labelled_states(rows[k])) for k in ids)))
    return ProcessReward(params)


def tune(model,prm,rows,protocol,out):
    cached=out/"development.json"
    if cached.exists():
        return read_json(cached)["bonus"]
    examples=[]
    for qid in protocol["development"]:
        row=rows[qid]
        item=document(row)
        for opened in labelled_states(row):
            examples.append((item,opened,labels(item,opened,support_titles(row))))
    hits={v:0 for v in protocol["bonuses"]}
    for pos in range(0,len(examples),6):
        group=examples[pos:pos+6]
        proposals=model.generate_batch([state(item,ids) for item,ids,_ in group],temperature=0.,max_new_tokens=12)
        for (item,opened,y),proposal in zip(group,proposals,strict=True):
            s=prm.scores(item,opened)
            for bonus in hits:
                slot=action_slot(choose(s,opened,proposal,bonus),len(s)-1)
                hits[bonus]+=y[slot]
    bonus=max(hits,key=hits.get)
    write_json(cached,dict(bonus=bonus,states=len(examples),correct=hits))
    return bonus


def rollout(model,prm,items,mode,bonus,cache):
    traces=[dict(opened=[],steps=[],end="budget") for _ in items]
    active=list(range(len(items)))
    for _ in range(4):
        if not active:
            break
        keys=[(items[i]["id"],tuple(traces[i]["opened"])) for i in active]
        if mode!="prm_only":
            missing=[(k,i) for k,i in zip(keys,active) if k not in cache]
            if missing:
                prompts=[state(items[i],traces[i]["opened"]) for _,i in missing]
                replies=model.generate_batch(prompts,temperature=0.,max_new_tokens=12)
                cache.update((k,r.strip()) for (k,_),r in zip(missing,replies,strict=True))
        pending=[]
        for key,i in zip(keys,active):
            item,t=items[i],traces[i]
            opened=t["opened"]
            scores=prm.scores(item,opened)
            orig=cache.get(key,"") if mode!="prm_only" else ""
            if mode in ("prm","prm_only"):
                act=choose(scores,opened,orig,bonus if mode=="prm" else 0.)
            else:
                act=orig
                kind,k=parse(act,len(item["docs"]))
                if mode=="guard" and (kind=="invalid" or k in opened and kind=="open"):
                    # Transparent control for rejecting ill-formed or duplicate moves alone.
                    if len(opened)>=2:
                        act="STOP"
                    else:
                        from src.process_reward import words
                        q=set(words(item["question"]))
                        valid=[j for j in range(len(item["docs"])) if j not in opened]
                        best=max(valid,key=lambda j:len(set(words(item["docs"][j][0]))&q))
                        act=f"OPEN {best+1}"
            slot=action_slot(act,len(scores)-1)
            proposed=action_slot(orig,len(scores)-1)
            t["steps"].append(dict(before=list(opened),proposed=orig,executed=act,
                                   proposal_score=scores[proposed] if proposed is not None else 0.,
                                   process_score=scores[slot] if slot is not None else 0.,scores=scores))
            kind,k=parse(act,len(item["docs"]))
            if kind=="open" and k not in opened:
                opened.append(k)
                pending.append(i)
            else:
                t["end"]="repeated" if kind=="open" else kind
        active=pending
    return traces


def run(args):
    raw=read_json(args.data)
    protocol=prepare(args.out,raw,args.data,args.study)
    rows={r["_id"]:r for r in raw}
    prm=train_prm(rows,protocol["train"],args.out)
    cfg=read_json(args.study/"protocol.json")["config"]
    cfg["model"]["name"]=str(args.model.resolve())
    for method in ("dpo","grpo"):
        path=args.out/f"{method}.jsonl"
        saved=read_jsonl(path) if path.exists() else []
        ids=protocol["test"]
        if [r["id"] for r in saved]!=ids[:len(saved)] or len(saved)%6:
            raise ValueError("Wrong evaluation prefix")
        if len(saved)==len(ids):
            continue
        adapter=args.study/"adapters/dpo" if method=="dpo" else args.out/"grpo_adapter"
        model=build_backend(cfg,str(adapter))
        bonus=tune(model,prm,rows,protocol,args.out) if method=="dpo" else read_json(args.out/"development.json")["bonus"]
        modes=["raw","prm","guard","prm_only"] if method=="dpo" else ["raw","prm"]
        for pos in range(len(saved),len(ids),6):
            group=[rows[k] for k in ids[pos:pos+6]]
            items=[document(r) for r in group]
            cache={}
            runs={m:rollout(model,prm,items,m,bonus,cache) for m in modes}
            # Deduplicate identical reader inputs across policies in the batch.
            reader_inputs={}
            for tr in runs.values():
                for item,t in zip(items,tr):
                    reader_inputs[(item["id"],tuple(t["opened"]))]=(item,t["opened"])
            answers={}
            keys=list(reader_inputs)
            with model.model.disable_adapter():
                for start in range(0,len(keys),6):
                    part=keys[start:start+6]
                    xs,docs=zip(*(reader_inputs[k] for k in part))
                    preds,notes=verify_batch(model,xs,docs)
                    answers.update((k,(p,n)) for k,p,n in zip(part,preds,notes,strict=True))
            for j,(item,r) in enumerate(zip(items,group)):
                rec=dict(id=item["id"],question=item["question"],gold=r["answer"],support=sorted(support_titles(r)),
                         titles=[d[0] for d in item["docs"]],modes={})
                for m in modes:
                    t=runs[m][j]
                    pred,note=answers[(item["id"],tuple(t["opened"]))]
                    rec["modes"][m]=dict(**t,answer=pred,verification=note)
                saved.append(rec)
            tmp=path.with_suffix(".tmp")
            write_jsonl(tmp,saved)
            tmp.replace(path)
            print(method,len(saved),"/",len(ids),flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--study",type=Path,default=Path("experiments/passage_policy"))
    p.add_argument("--data",type=Path,default=Path("data/hotpot_dev_distractor_v1.json"))
    p.add_argument("--out",type=Path,default=Path("experiments/optional"))
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    with FileLock(str(a.out/".evaluation.lock"),timeout=0):
        run(a)

