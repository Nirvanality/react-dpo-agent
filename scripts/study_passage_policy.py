"""Frozen-split comparison of retrieval policies with the same unaligned answer reader."""
import argparse
import copy
import gc
import json
import random
import re
from contextlib import nullcontext
from pathlib import Path

import torch
from filelock import FileLock
from transformers import set_seed
from trl import DPOTrainer

from src.backend import build_backend
from src.course_study import digest
from src.passage_policy import document,ranking,read_prompt,select_batch,support_titles,teacher_states
from src.train_dpo import train
from src.utils import read_json,read_jsonl,write_json,write_jsonl

SEED=12619
N_TRAIN=64
N_TEST=96
METHODS=("base","sft","dpo")


class ChosenOnlyTrainer(DPOTrainer):
    """Teacher-forced cross entropy on chosen tokens only, same tokenizer, seed and optimizer."""
    def get_batch_loss_metrics(self, model, batch, train_eval="train"):
        ids=torch.cat([batch["prompt_input_ids"],batch["chosen_input_ids"]],dim=1)
        mask=torch.cat([batch["prompt_attention_mask"],batch["chosen_attention_mask"]],dim=1)
        labels=ids.clone()
        labels[:,:batch["prompt_input_ids"].shape[1]]=-100
        labels[~mask.bool()]=-100
        loss=model(input_ids=ids,attention_mask=mask,labels=labels).loss
        return loss,{"chosen_nll":loss.detach().float().item()}


def prepare(args,rows):
    course=read_json(args.course/"protocol.json")
    earlier=read_json(args.reader/"protocol.json")
    if digest(args.data)!=course["data_sha256"]:
        raise ValueError("Hotpot input changed")
    used=set(course["train"]+course["test"]+course["excluded_pilot"]+earlier["fresh"])
    key=lambda r:" ".join(r["question"].lower().split())
    seen={key(r) for r in rows if r["_id"] in used}
    candidates=list(rows)
    random.Random(SEED).shuffle(candidates)
    clean=[]
    for row in candidates:
        q=key(row)
        if q in seen or row["_id"] in used or re.search(r"\b(?:a|answer)\s*:\s*\S",q):
            continue
        seen.add(q)
        clean.append(row)
    test=clean[:N_TEST]
    training=[]
    pairs=[]
    for row in clean[N_TEST:]:
        states=teacher_states(row)
        if len(states)==3:
            training.append(row)
            pairs.extend(states)
        if len(training)==N_TRAIN:
            break
    assert len(training)==N_TRAIN and len(test)==N_TEST
    cfg=copy.deepcopy(course["config"])
    cfg["model"]["name"]=str(args.model.resolve())
    cfg["paths"]["preferences_file"]=str((args.out/"preferences.jsonl").resolve())
    cfg["dpo"].update(lora_r=16,lora_alpha=32,learning_rate=1e-5,num_train_epochs=1,gradient_accumulation_steps=2,
                      per_device_train_batch_size=1,max_prompt_length=1536,max_length=1792,logging_steps=8,save_steps=1000)
    files=[Path(__file__),Path("src/passage_policy.py"),Path("src/train_dpo.py"),Path("src/backend.py"),Path("src/retriever.py")]
    info=dict(seed=SEED,train=[r["_id"] for r in training],test=[r["_id"] for r in test],excluded=sorted(used),
              data_sha256=course["data_sha256"],config=cfg,batch=6,beta=0.1,max_decisions=4,
              primary="DPO vs base, paired answer EM and all supporting titles retrieved (Holm, 2 comparisons)",
              secondary="SFT, static BM25 top 3, all candidate passages, action probes and legacy DPO with coverage",
              code={str(f.name):digest(f) for f in files})
    manifest=args.out/"protocol.json"
    if manifest.exists() and read_json(manifest)!=info:
        raise ValueError("Protocol differs; select a fresh output directory")
    write_json(manifest,info)
    write_jsonl(args.out/"preferences.jsonl",pairs)
    return info


def fit(args,protocol,method):
    dest=args.out/"adapters"/method
    mark=dest/"complete.json"
    identity=dict(objective=method,pairs=digest(args.out/"preferences.jsonl"),protocol=digest(args.out/"protocol.json"))
    if mark.exists():
        if read_json(mark)!=identity or not (dest/"adapter_model.safetensors").exists():
            raise ValueError("Adapter identity mismatch")
        return
    set_seed(42)
    train(copy.deepcopy(protocol["config"]),"configs/config.yaml",protocol["beta"],dest,
          trainer_class=ChosenOnlyTrainer if method=="sft" else None)
    write_json(mark,identity)


def evaluate(args,p,rows,method):
    path=args.out/f"{method}.jsonl"
    previous=read_jsonl(path) if path.exists() else []
    if [x["id"] for x in previous]!=p["test"][:len(previous)] or len(previous)%p["batch"]:
        raise ValueError("Incomplete or wrong evaluation prefix")
    if len(previous)==len(rows):
        return
    adapter=None if method=="base" else str(args.out/"adapters"/method)
    backend=build_backend(p["config"],adapter)
    for start in range(len(previous),len(rows),p["batch"]):
        group=rows[start:start+p["batch"]]
        items=[document(r) for r in group]
        traces=select_batch(backend,items,p["max_decisions"])
        # Probes get exactly the same teacher-supplied states, independently of model rollouts.
        probes=[teacher_states(r) for r in group]
        flat=[s["prompt"] for states in probes for s in states]
        choices=[]
        for pos in range(0,len(flat),p["batch"]):
            choices.extend(backend.generate_batch(flat[pos:pos+p["batch"]],temperature=0.,max_new_tokens=12))
        iterator=iter(choices)
        # Freeze the reader, including for DPO and SFT. Only the selector uses the adapter.
        with (backend.model.disable_adapter() if adapter else nullcontext()):
            plans={"agent":[t["opened"] for t in traces]}
            if method=="base":
                plans["bm25"]=[ranking(x)[:3] for x in items]
                plans["all"]=[list(range(len(x["docs"]))) for x in items]
            answers={name:backend.generate_batch([read_prompt(x,ids) for x,ids in zip(items,indices,strict=True)],
                                                  temperature=0.,max_new_tokens=64) for name,indices in plans.items()}
        for j,(r,x,t,states) in enumerate(zip(group,items,traces,probes,strict=True)):
            ps=[dict(stage=s["stage"],action=next(iterator).strip(),target=s["chosen"][0]["content"]) for s in states]
            evidence={name:[x["docs"][i][0] for i in ids[j]] for name,ids in plans.items()}
            previous.append(dict(id=x["id"],question=x["question"],gold=r["answer"],support=sorted(support_titles(r)),
                                 titles=[title for title,_ in x["docs"]],evidence=evidence,trace=t,probes=ps,
                                 answers={key:v[j].strip() for key,v in answers.items()}))
        tmp=path.with_suffix(".tmp")
        write_jsonl(tmp,previous)
        tmp.replace(path)
        print(method,len(previous),"/",len(rows),flush=True)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--model",required=True,type=Path)
    a.add_argument("--out",type=Path,default=Path("experiments/passage_policy"))
    a.add_argument("--course",type=Path,default=Path("experiments/course"))
    a.add_argument("--reader",type=Path,default=Path("experiments/reader"))
    a.add_argument("--data",type=Path,default=Path("data/hotpot_dev_distractor_v1.json"))
    a.add_argument("--stage",choices=["prepare","run"],default="run")
    args=a.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(args.out/".study.lock"),timeout=0):
        rows=read_json(args.data)
        p=prepare(args,rows)
        if args.stage=="prepare":
            return
        by_id={r["_id"]:r for r in rows}
        test=[by_id[k] for k in p["test"]]
        for method in METHODS:
            if method!="base":
                fit(args,p,method)
                gc.collect()
                torch.cuda.empty_cache()
            evaluate(args,p,test,method)
            gc.collect()
            torch.cuda.empty_cache()


if __name__=="__main__":
    main()

