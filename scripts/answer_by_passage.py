"""Answer a JSON question/context pair with the evidence policies from the controlled study."""
import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

from src.backend import build_backend
from src.evidence_completion import complete, verify_batch
from src.passage_policy import document,ranking,read_prompt,select_batch
from src.utils import read_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--policy",choices=["base","sft","dpo","bm25","all"],required=True)
    p.add_argument("--study",type=Path,default=Path("experiments/passage_policy"))
    p.add_argument("--verify",action="store_true",help="Top up short evidence sets, then generate evidence and an answer")
    args=p.parse_args()
    payload=read_json(args.input)
    question=payload["question"]
    context=[(t,[s] if isinstance(s,str) else s) for t,s in payload["context"]]
    ident=payload.get("_id",hashlib.sha256(question.encode()).hexdigest())
    item=document({"_id":ident,"question":question,"context":context})
    protocol=read_json(args.study/"protocol.json")
    cfg=protocol["config"]
    cfg["model"]["name"]=str(args.model.resolve())
    adapter=str(args.study/"adapters"/args.policy) if args.policy in ["sft","dpo"] else None
    model=build_backend(cfg,adapter)
    if args.policy in ("base","sft","dpo"):
        trace,=select_batch(model,[item],protocol["max_decisions"])
        opened=trace["opened"]
    else:
        trace=None
        opened=ranking(item)[:3] if args.policy=="bm25" else list(range(len(item["docs"])))
    with (model.model.disable_adapter() if adapter else nullcontext()):
        if args.verify:
            opened=complete(item,opened)
            answers,_=verify_batch(model,[item],[opened])
            answer=answers[0]
        else:
            answer=model.generate_batch([read_prompt(item,opened)],temperature=0.,max_new_tokens=64)[0].strip()
    print(json.dumps(dict(answer=answer,evidence_titles=[item["docs"][i][0] for i in opened],trace=trace),ensure_ascii=False))


if __name__=="__main__":
    main()

