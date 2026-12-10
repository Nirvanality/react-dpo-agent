"""Answer a fresh Hotpot-style question with PRM-scored DPO/GRPO retrieval."""
import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

from scripts.optional_study import rollout
from src.backend import build_backend
from src.evidence_completion import verify_batch
from src.passage_policy import document
from src.process_reward import ProcessReward
from src.utils import read_json


def main(args):
    payload=read_json(args.input)
    ctx=[(t,[p] if isinstance(p,str) else p) for t,p in payload["context"]]
    item=document(dict(_id=payload.get("_id",hashlib.sha256(payload["question"].encode()).hexdigest()),
                       question=payload["question"],context=ctx))
    cfg=read_json(args.study/"protocol.json")["config"]
    cfg["model"]["name"]=str(args.model.resolve())
    adapter={"dpo":args.study/"adapters/dpo","grpo":args.out/"grpo_adapter","prm_only":None}[args.policy]
    backend=build_backend(cfg,str(adapter) if adapter else None)
    prm=ProcessReward(read_json(args.out/"passage_prm.json"))
    bonus=read_json(args.out/"development.json")["bonus"]
    trace,=rollout(backend,prm,[item],"prm_only" if not adapter else args.mode,bonus,{})
    with (backend.model.disable_adapter() if adapter else nullcontext()):
        answer,notes=verify_batch(backend,[item],[trace["opened"]])
    print(json.dumps(dict(answer=answer[0],reader_output=notes[0],trace=trace,
                          candidate_titles=[t for t,p in item["docs"]]),ensure_ascii=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--policy",choices=["dpo","grpo","prm_only"],default="grpo")
    p.add_argument("--mode",choices=["raw","prm","guard"],default="prm")
    p.add_argument("--study",type=Path,default=Path("experiments/passage_policy"))
    p.add_argument("--out",type=Path,default=Path("experiments/optional"))
    main(p.parse_args())

