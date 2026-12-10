"""Audit the optional experiments from per-action records, without loading a language model."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.react_process_reward import diagnostics
from scripts.summarize_controls import paired,score
from scripts.summarize_study import table
from src.passage_policy import document,parse,support_titles
from src.process_reward import ProcessReward,labelled_states,labels
from src.utils import exact_match,read_json,read_jsonl,write_json


def action_diagnostics(out,raw):
    model=ProcessReward(read_json(out/"passage_prm.json"))
    protocol=read_json(out/"protocol.json")
    positive=[]
    estimates=[]
    correct=[]
    for qid in protocol["test"]:
        row=raw[qid]
        item=document(row)
        for op in labelled_states(row):
            truth=labels(item,op,support_titles(row))
            scores=model.scores(item,op)
            positive.extend(truth)
            estimates.extend(scores)
            correct.append(truth[int(np.argmax(scores))])
    return dict(states=len(correct),top1=sum(correct),**diagnostics(positive,estimates))


def summarize(out):
    protocol=read_json(out/"protocol.json")
    ids=protocol["test"]
    if len(set(ids))!=len(ids) or set(ids)&set(protocol["development"]+protocol["excluded"]):
        raise ValueError("Evaluation split overlap")
    results={}
    flags={}
    evidence={}
    summary=[]
    examples=[]
    for backend in ("dpo","grpo"):
        rows=read_jsonl(out/f"{backend}.jsonl")
        if [r["id"] for r in rows]!=ids:
            raise ValueError("Incomplete or misordered predictions")
        for mode in rows[0]["modes"]:
            name=f"{backend}_{mode}" if mode!="prm_only" else mode
            pred=[r["modes"][mode] for r in rows]
            results[name]=pred
            flags[name],metric=score(rows,[p["answer"] for p in pred])
            full=[]
            step_labels=[]
            step_scores=[]
            changed=0
            for r,p in zip(rows,pred,strict=True):
                gold=set(r["support"])
                seen=[]
                for s in p["steps"]:
                    if seen!=s["before"]:
                        raise ValueError("Score attached to wrong pre-action state")
                    kind,k=parse(s["executed"],len(r["titles"]))
                    target=(kind=="stop" and gold<={r["titles"][j] for j in seen}) or (kind=="open" and k not in seen and r["titles"][k] in gold)
                    expected=s["scores"][k] if kind=="open" else (s["scores"][-1] if kind=="stop" else 0.)
                    if abs(expected-s["process_score"])>1e-7:
                        raise ValueError("Recorded score mismatch")
                    step_labels.append(int(target))
                    step_scores.append(s["process_score"])
                    if mode!="prm_only" and parse(s["proposed"],len(r["titles"]))!=(kind,k):
                        changed+=1
                    if kind=="open" and k not in seen:
                        seen.append(k)
                if seen!=p["opened"] or len(p["steps"])>protocol["budget"]:
                    raise ValueError("Execution trace or budget mismatch")
                full.append(gold<={r["titles"][j] for j in seen})
            evidence[name]=full
            diag=diagnostics(step_labels,step_scores)
            summary.append(dict(method=name,**metric,all_support=sum(full),grounded_correct=sum(a and b for a,b in zip(flags[name],full)),
                                mean_opened=sum(len(t["opened"]) for t in pred)/len(rows),
                                repeated=sum(t["end"]=="repeated" for t in pred),invalid=sum(t["end"]=="invalid" for t in pred),
                                overrides=changed,scored_steps=len(step_scores),step_auc=diag["auc"],step_brier=diag["brier"]))
    tests=[]
    def add(metric,a,b):
        values=flags if metric=="EM" else evidence
        tests.append(dict(metric=metric,control=a,candidate=b,**paired(values[a],values[b]),holm_p=""))
    add("all_support","dpo_raw","dpo_prm")
    add("EM","dpo_raw","grpo_raw")
    order=sorted(range(2),key=lambda i:tests[i]["p"])
    low=min(1.,2*tests[order[0]]["p"])
    tests[order[0]]["holm_p"]=low
    tests[order[1]]["holm_p"]=max(low,tests[order[1]]["p"])
    for a,b in [("dpo_raw","dpo_prm"),("grpo_raw","grpo_prm"),("dpo_guard","dpo_prm"),("dpo_prm","grpo_prm"),
                ("prm_only","dpo_prm"),("dpo_raw","grpo_raw")]:
        for metric in ("EM","all_support"):
            if not any((row["metric"],row["control"],row["candidate"])==(metric,a,b) for row in tests):
                add(metric,a,b)
    for a,b in [("dpo_raw","grpo_raw"),("dpo_raw","dpo_prm"),("grpo_raw","grpo_prm")]:
        for direction in (1,-1):
            valid=[i for i,(x,y) in enumerate(zip(flags[a],flags[b])) if int(y)-int(x)==direction]
            if not valid:
                continue
            i=valid[0]
            r=rows[i]
            def brief(name):
                tr=results[name][i]
                return dict(answer=tr["answer"],end=tr["end"],titles=[r["titles"][k] for k in tr["opened"]],
                            steps=[dict(proposed=s["proposed"],action=s["executed"],score=s["process_score"]) for s in tr["steps"]])
            examples.append(dict(control=a,candidate=b,direction=direction,id=r["id"],question=r["question"],
                                 gold=r["gold"],support=r["support"],before=brief(a),after=brief(b)))
    table(out/"comparison.csv",summary)
    table(out/"paired_tests.csv",tests)
    write_json(out/"cases.json",examples)
    table(out/"predictions.csv",[dict(id=r["id"],question=r["question"],gold=r["gold"],**{k:v[j]["answer"] for k,v in results.items()}) for j,r in enumerate(rows)])
    groups=read_jsonl(out/"online_groups.jsonl")
    updates=read_jsonl(out/"optimization.jsonl")
    if len(groups)!=192 or len(updates)!=96 or not all(len(g["actions"])==len(g["rewards"])==6 for g in groups):
        raise ValueError("Incomplete GRPO training records")
    write_json(out/"grpo_training_summary.json",dict(groups=len(groups),samples=sum(len(g["actions"]) for g in groups),
               updates=len(updates),nonconstant_groups=sum(len(set(g["rewards"]))>1 for g in groups),
               stage={k:dict(groups=len(s),informative=sum(len(set(r["rewards"]))>1 for r in s),
                           mean_sample_reward=float(np.mean([r["rewards"] for r in s])))
                      for k in ("start","bridge","finish") if (s:=[r for r in groups if r["stage"]==k])}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("experiments/optional"))
    p.add_argument("--data",type=Path,help="Also recompute PRM fixed-state diagnostics from the dataset")
    a=p.parse_args()
    summarize(a.out)
    if a.data:
        write_json(a.out/"passage_prm_metrics.json",action_diagnostics(a.out,{r["_id"]:r for r in read_json(a.data)}))

