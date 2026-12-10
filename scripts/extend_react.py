"""Complete the configured beta sweep and evaluate legacy agents on the new fixed test split."""
import argparse
import copy
import gc
from pathlib import Path

import torch
from filelock import FileLock
from transformers import set_seed

from scripts.summarize_study import table
from src.agent import ReActAgent
from src.backend import build_backend
from src.course_study import collect,digest
from src.coverage_reader import coverage_batch
from src.data.load_hotpotqa import load_hotpotqa
from src.train_dpo import train
from src.utils import read_json,read_jsonl,write_json


def run(args):
    course=Path("experiments/course")
    out=args.out
    cfg=read_json(course/"protocol.json")
    confirm=read_json(args.policy/"protocol.json")
    if digest(args.data)!=cfg["data_sha256"] or confirm["data_sha256"]!=cfg["data_sha256"]:
        raise ValueError("Data fingerprint mismatch")
    data={i["question_id"]:i for i in load_hotpotqa(args.data)}
    original=[data[k] for k in cfg["test"]]
    clean=[data[k] for k in confirm["test"]]
    params=cfg["config"]
    params["model"]["name"]=str(args.model.resolve())
    params["paths"]["preferences_file"]=str((course/"decisions.jsonl").resolve())
    batch=cfg["batch"]
    for beta in params["ablation"]["betas"]:
        if beta in cfg["betas"]:
            continue
        dest=out/"adapters"/f"beta_{beta}"
        marker=dest/"complete.json"
        identity=dict(beta=beta,seed=params["seed"],preferences=digest(course/"decisions.jsonl"))
        if not marker.exists():
            set_seed(params["seed"])
            train(copy.deepcopy(params),"configs/config.yaml",beta,dest)
            write_json(marker,identity)
        if read_json(marker)!=identity or not (dest/"adapter_model.safetensors").exists():
            raise ValueError("Sweep adapter mismatch")
        backend=build_backend(params,str(dest))
        collect(ReActAgent(backend,params),original,batch,0.,out/f"beta_{beta}.jsonl",42)
        del backend
        gc.collect()
        torch.cuda.empty_cache()
    for name,adapter in [("base",None),("dpo",str(course/"adapters"/"beta_0.1"))]:
        model=build_backend(params,adapter)
        traces=collect(ReActAgent(model,params),clean,batch,0.,out/f"clean_{name}.jsonl",42)
        rows=[]
        for start in range(0,len(clean),batch):
            group=clean[start:start+batch]
            tr=traces[start:start+batch]
            answers,titles=coverage_batch(model,group,tr)
            for i,t,a,docs in zip(group,tr,answers,titles,strict=True):
                rows.append(dict(id=i["question_id"],question=i["question"],gold=i["gold_answer"],
                                 react=t["final_answer"],coverage=a,additional_search=int(bool(docs))))
        table(out/f"clean_{name}.csv",rows)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--model",type=Path,required=True)
    a.add_argument("--out",type=Path,default=Path("experiments/controls"))
    a.add_argument("--policy",type=Path,default=Path("experiments/passage_policy"))
    a.add_argument("--data",type=Path,default=Path("data/hotpot_dev_distractor_v1.json"))
    args=a.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(args.out/".extension.lock"),timeout=0):
        run(args)

