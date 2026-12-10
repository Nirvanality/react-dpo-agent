"""Offline tool selection, argument repair and call validation from MSAgent-Bench."""
import argparse
import json
import random
from pathlib import Path

from filelock import FileLock

from scripts.audit_msagent import CALL, FENCE, schemas
from scripts.refine_evidence import OUT, save
from scripts.refine_react import COURSE
from src.backend import build_backend
from src.course_study import digest
from src.data.load_msagent import iter_msagent
from src.utils import read_json, read_jsonl, write_json, write_jsonl

DATA = Path("data/msagent_bench_dev.jsonl")
BETAS = ["0.01","0.1","0.3","0.5","1.0"]


def dump(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True)


def prepare():
    if digest(DATA)!=read_json(COURSE/"msagent_audit.json")["sha256"]:
        raise ValueError("MSAgent dataset changed")
    pool = []
    routes = {}
    for r in iter_msagent(DATA):
        msgs=r["messages"]
        decl,_=schemas("\n".join(m["content"] for m in msgs if m["role"]=="system"))
        decl={name:[sigs[0]] for name,sigs in decl.items() if sigs and all(s==sigs[0] for s in sigs)}
        for name,sigs in decl.items():
            if len(sigs)==1 and name.startswith("modelscope_text-"):
                routes[name]=sigs[0]
        for i,m in enumerate(msgs):
            if i==0 or msgs[i-1]["role"]!="user" or m["role"]!="assistant":
                continue
            blocks=CALL.findall(m["content"])
            if len(blocks)!=1:
                continue
            try:
                call=json.loads(FENCE.sub("",blocks[0]))
                name,params=call["api_name"],call["parameters"]
            except (ValueError,KeyError,TypeError):
                continue
            sig=decl.get(name,[])
            q=msgs[i-1]["content"]
            if (len(sig)==1 and name.startswith("modelscope_text-") and isinstance(params,dict) and sig[0][0]
                    and sig[0][0]<=params.keys()<=sig[0][1] and all(isinstance(v,str) and v in q for v in params.values())
                    and len(q)<420 and len(dump(params))<190):
                pool.append(dict(dialogue=r["id"],question=q,call=dict(api_name=name,parameters=params)))
                break
    rng=random.Random(982401)
    rng.shuffle(pool)
    selected=[]
    seen=set()
    # Round robin over eligible routes to avoid one dominant tool.
    while len(selected)<24:
        size=len(selected)
        for route in sorted(routes):
            row=next((r for r in pool if r["call"]["api_name"]==route and r["question"] not in seen),None)
            if row and len(selected)<24:
                selected.append(row)
                seen.add(row["question"])
        if size==len(selected):
            raise ValueError("Insufficient distinct dialogues")
    tasks=[]
    for i,r in enumerate(selected):
        gold=r["call"]; name=gold["api_name"]
        decoys=rng.sample(sorted(set(routes)-{name}),2)
        names=[name,*decoys]
        rng.shuffle(names)
        available={k:dict(required=sorted(routes[k][0]),allowed=sorted(routes[k][1])) for k in names}
        header="可用工具及必填和允许字段："+dump(available)+"\n用户原话："+r["question"]
        key=sorted(routes[name][0])[0]
        incomplete=dict(api_name=name,parameters={k:v for k,v in gold["parameters"].items() if k!=key})
        mode=i%6
        proposal=json.loads(dump(gold))
        flaw="valid"
        if mode==0:
            proposal["api_name"]=name+"_v2"
            flaw="unknown_tool"
        if mode==1:
            proposal=incomplete
            flaw="missing_argument"
        if mode==2:
            proposal["parameters"]["extra_field"]="default"
            flaw="extra_argument"
        for kind,extra in [
            ("choose","选择工具并按用户原话填参数。仅输出 JSON 对象，含 api_name 和 parameters。"),
            ("repair","草案为 "+dump(incomplete)+"。根据用户原话补全必填值。仅输出修复后的完整 JSON 调用。"),
            ("validate","草案为 "+dump(proposal)+"。仅判断所给草案的名称与字段是否合法，合法输出 ACCEPT，否则输出 REJECT。")]:
            tasks.append(dict(id=f"{r['dialogue']}/{kind}",dialogue=r["dialogue"],kind=kind,available=available,
                              prompt=[dict(role="user",content=header+"\n"+extra)],
                              target=gold if kind!="validate" else ("ACCEPT" if flaw=="valid" else "REJECT"),
                              variant=flaw if kind=="validate" else kind))
    write_jsonl(OUT/"msagent_tasks.jsonl",tasks)
    return tasks


def grade(task, reply):
    if task["kind"]=="validate":
        return dict(correct=reply.strip().upper()==task["target"],unknown=False,bad_args=False,malformed=False)
    try:
        call=json.loads(FENCE.sub("",reply).strip())
        name,args=call["api_name"],call["parameters"]
        if not isinstance(name,str) or not isinstance(args,dict):
            raise ValueError()
    except (ValueError,TypeError,KeyError):
        return dict(correct=False,unknown=False,bad_args=False,malformed=True)
    spec=task["available"].get(name)
    bad=bool(spec and not set(spec["required"])<=set(args)<=set(spec["allowed"]))
    return dict(correct=name==task["target"]["api_name"] and args==task["target"]["parameters"],
                unknown=spec is None,bad_args=bad,malformed=False)


def run(which):
    tasks=read_jsonl(OUT/"msagent_tasks.jsonl")
    cfg=read_json(COURSE/"protocol.json")["config"]
    cfg["model"]["name"]=str(Path("../model").resolve())
    adapter=None
    if which!="base":
        adapter=next(a for a in [COURSE/"adapters"/f"beta_{which}",Path("experiments/controls/adapters")/f"beta_{which}"]
                     if (a/"adapter_model.safetensors").exists())
    path=OUT/f"schema_{which}.jsonl"
    saved=read_jsonl(path) if path.exists() else []
    if [r["id"] for r in saved]!=[r["id"] for r in tasks[:len(saved)]]:
        raise ValueError("Schema task mismatch")
    model=build_backend(cfg,str(adapter) if adapter else None)
    for pos in range(len(saved),len(tasks),6):
        batch=tasks[pos:pos+6]
        replies=model.generate_batch([r["prompt"] for r in batch],temperature=0.,max_new_tokens=160)
        saved.extend(dict(id=r["id"],kind=r["kind"],variant=r["variant"],reply=s,**grade(r,s))
                     for r,s in zip(batch,replies,strict=True))
        save(path,saved)
    write_json(OUT/f"schema_{which}_identity.json",dict(tasks=digest(OUT/"msagent_tasks.jsonl"),
               adapter=digest(adapter/"adapter_model.safetensors") if adapter else None))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["prepare","base",*BETAS])
    stage=parser.parse_args().stage
    if stage=="prepare":
        prepare()
    else:
        with FileLock(str(OUT/"gpu.lock")):
            run(stage)
