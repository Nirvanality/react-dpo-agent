"""Train an after-action reward scorer for original search/calculator/final ReAct transcripts."""
import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np

from src.parser import parse_action,parse_final_answer
from src.passage_policy import support_titles
from src.process_reward import ProcessReward,fit_network,words
from src.utils import exact_match,read_json,read_jsonl,write_json,write_jsonl


def trajectory_steps(trace):
    """No answer key or supporting facts required. Only executor observations are consumed."""
    history=[]
    evidence=""
    seen=set()
    conv=trace["conversation"]
    for i,m in enumerate(conv):
        if m["role"]!="assistant":
            continue
        act=parse_action(m["content"])
        final=parse_final_answer(m["content"])
        kind=act.tool if act.ok else ("final" if final is not None else "invalid")
        arg=act.args if act.ok else final or ""
        obs=conv[i+1]["content"] if i+1<len(conv) and conv[i+1]["role"]=="user" else ""
        body=obs.removeprefix("Observation: ")
        titles=set(re.findall(r"(?:^|\n\n)\[([^\n]+?)\] ",body)) if kind=="search" else set()
        new=titles-seen
        repeated=(kind,arg) in history
        q=set(words(trace["question"]))
        vec=[int(kind==v) for v in ("search","calculator","final","invalid")]
        vec.extend([len(history)/8,len(seen)/10,len(titles)/3,len(new)/3,repeated,len(arg.split())/12,
                    len(q & set(words(arg)))/max(1,len(q)), bool(arg) and arg.casefold() in evidence.casefold(),
                    bool(obs),body.startswith("Error:"),len(obs)/1500,
                    float(arg.strip().lower() in ("yes","no")),max((len(q&set(words(t)))/max(1,len(words(t))) for t in new),default=0.)])
        yield dict(turn=len(history)+1,kind=kind,argument=arg,new_titles=sorted(new),repeated=repeated,
                   executed_ok=bool(obs) and not body.startswith("Error:"),features=vec)
        history.append((kind,arg))
        seen.update(titles)
        evidence+="\n"+body


def target(s,row):
    if s["kind"]=="search":
        return int(not s["repeated"] and bool(set(s["new_titles"]) & support_titles(row)))
    if s["kind"]=="calculator":
        return int(s["executed_ok"] and not s["repeated"])
    return int(s["kind"]=="final" and exact_match(s["argument"],row["answer"]))


def score_trace(model,trace):
    result=[]
    for s in trajectory_steps(trace):
        v=s.pop("features")
        s["process_score"]=float(model.predict([v])[0])
        result.append(s)
    return dict(id=trace.get("question_id"),question=trace["question"],steps=result)


def diagnostics(y,scores):
    y=np.asarray(y,dtype=int)
    p=np.asarray(scores,dtype=float)
    pos,neg=p[y==1],p[y==0]
    if len(pos) and len(neg):
        neg=np.sort(neg)
        auc=float(((np.searchsorted(neg,pos,side="left")+np.searchsorted(neg,pos,side="right"))*.5).mean()/len(neg))
    else:
        auc=None
    return dict(n=len(y),positive=int(y.sum()),auc=auc,brier=float(((p-y)**2).mean()))


def main(args):
    if args.score:
        model=ProcessReward(read_json(args.out/"react_prm.json"))
        write_jsonl(args.dest,[score_trace(model,t) for t in read_jsonl(args.score)])
        return
    rows={r["_id"]:r for r in read_json(args.data)}
    training=read_jsonl("experiments/course/training_trajectories.jsonl")
    x,y=[],[]
    for t in training:
        for s in trajectory_steps(t):
            x.append(s["features"])
            y.append(target(s,rows[t["question_id"]]))
    params=fit_network(x,y,[1.]*len(x))
    write_json(args.out/"react_prm.json",params)
    model=ProcessReward(params)
    tested=read_jsonl("experiments/controls/clean_dpo.jsonl")
    assert not {t["question_id"] for t in tested}&{t["question_id"] for t in training}
    outputs=[]
    for t in tested:
        entry=score_trace(model,t)
        for s in entry["steps"]:
            s["label"]=target(s,rows[t["question_id"]])
        outputs.append(entry)
    write_jsonl(args.out/"react_steps.jsonl",outputs)
    flat=[s for r in outputs for s in r["steps"]]
    report={}
    for k in ["all",*sorted({s["kind"] for s in flat})]:
        steps=[s for s in flat if k=="all" or s["kind"]==k]
        report[k]=diagnostics([s["label"] for s in steps],[s["process_score"] for s in steps])
    write_json(args.out/"react_prm_metrics.json",dict(train_steps=len(x),train_positive=sum(y),test_questions=len(tested),metrics=report))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",type=Path,default=Path("experiments/optional"))
    a.add_argument("--data",type=Path,default=Path("data/hotpot_dev_distractor_v1.json"))
    a.add_argument("--score",type=Path,help="Score a new original-format trajectory JSONL without labels")
    a.add_argument("--dest",type=Path)
    args=a.parse_args()
    if args.score and not args.dest:
        a.error("--score requires --dest")
    args.out.mkdir(parents=True,exist_ok=True)
    main(args)

