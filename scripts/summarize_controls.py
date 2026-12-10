"""Re-score prior and new baseline grids, paired tests and decision diagnostics, CPU only."""
import argparse
import csv
from math import comb
from pathlib import Path

from scripts.summarize_study import table
from src.passage_policy import parse
from src.utils import exact_match,f1_score,read_json,read_jsonl,write_json


def csvrows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def aligned(rows, ids, key):
    if [r[key] for r in rows]!=ids:
        raise ValueError(f"IDs do not match ordered protocol for {key}")
    return rows


def paired(before,after):
    if len(before)!=len(after) or not before:
        raise ValueError("Paired scores require equal nonempty groups")
    win=sum(b and not a for a,b in zip(before,after))
    lose=sum(a and not b for a,b in zip(before,after))
    n=win+lose
    return dict(n=len(before),before=sum(before),after=sum(after),gained=win,lost=lose,
                delta=(win-lose)/len(before),
                p=min(1.,2*sum(comb(n,k) for k in range(min(win,lose)+1))/2**n))


def score(rows,preds):
    if len(rows)!=len(preds):
        raise ValueError("Missing predictions")
    em=[exact_match(r["gold"],a) for r,a in zip(rows,preds)]
    return em,dict(correct=sum(em),n=len(em),em=sum(em)/len(em),
                   f1=sum(f1_score(a,r["gold"]) for r,a in zip(rows,preds))/len(rows))


def grid(root):
    out=root/"controls"
    course=root/"course"
    protocol=read_json(course/"protocol.json")
    prior=read_json(root/"reader"/"protocol.json")
    summary=[]
    for split,ids in [("diagnostic",protocol["test"]),("fresh",prior["fresh"])]:
        base=aligned(csvrows(out/f"{split}_base.csv"),ids,"question_id")
        parts=[aligned(csvrows(root/"reader"/f"{split}_{suffix}.csv"),ids,"question_id")
               for suffix in ["predictions","policy","coverage"]]
        for r,a,b,c in zip(base,*parts,strict=True):
            if len({x["gold"] for x in [r,a,b,c]})!=1:
                raise ValueError("Inconsistent gold answers")
        for name,dfile,dcol in [("react",0,"react"),("format_only",1,"format_only"),("selective",1,"selective"),
                                ("snippets",0,"snippets"),("expanded",0,"expanded"),("coverage",2,"prediction")]:
            a,sa=score(base,[r[name] for r in base])
            b,sb=score(base,[r[dcol] for r in parts[dfile]])
            summary.append(dict(split=split,method=name,base_f1=sa["f1"],dpo_f1=sb["f1"],**paired(a,b)))
    table(out/"controlled_grid.csv",summary)
    sweep=[]
    for key in ["baseline"]+[f"beta_{b}" for b in protocol["config"]["ablation"]["betas"]]:
        path=course/f"{key}.jsonl"
        rows=aligned(read_jsonl(path if path.exists() else out/path.name),protocol["test"],"question_id")
        gold=[{"gold":r["gold_answer"]} for r in rows]
        _,metrics=score(gold,[r["final_answer"] for r in rows])
        sweep.append(dict(model=key,**metrics,avg_calls=sum(r["num_tool_calls"] for r in rows)/len(rows),
                          unknown=sum(r["hallucination_events"]>0 for r in rows),
                          parameter_error=sum(r["param_error_events"]>0 for r in rows),
                          loop=sum(r["loop_events"]>0 for r in rows)))
    table(out/"beta_sweep.csv",sweep)


def confirmation(root):
    out=root/"passage_policy"
    protocol=read_json(out/"protocol.json")
    ids=protocol["test"]
    if len(set(ids))!=len(ids) or set(ids)&set(protocol["train"]+protocol["excluded"]):
        raise ValueError("Question overlap")
    groups={name:aligned(read_jsonl(out/f"{name}.jsonl"),ids,"id") for name in ["base","sft","dpo"]}
    metrics=[]
    probes=[]
    probe_flags={}
    answer_flags={}
    support_flags={}
    answers={}
    reference=groups["base"]
    for model,rows in groups.items():
        for a,b in zip(rows,reference):
            if any(a[k]!=b[k] for k in ["titles","gold","question","support"]):
                raise ValueError("Different examples across policies")
        for mode in rows[0]["answers"]:
            name=f"title_{model}" if mode=="agent" else mode
            answers[name]=[r["answers"][mode] for r in rows]
            answer_flags[name],stats=score(reference,answers[name])
            opened=[set(r["evidence"][mode]) for r in rows]
            full=[set(r["support"])<=docs for r,docs in zip(rows,opened)]
            support_flags[name]=full
            metrics.append(dict(method=name,**stats,all_support=sum(full),correct_with_all_support=sum(a and b for a,b in zip(answer_flags[name],full)),mean_passages=sum(map(len,opened))/len(rows),
                                stop=sum(r["trace"]["end"]=="stop" for r in rows) if mode=="agent" else "",
                                repeated=sum(r["trace"]["end"]=="repeated" for r in rows) if mode=="agent" else "",
                                invalid=sum(r["trace"]["end"]=="invalid" for r in rows) if mode=="agent" else ""))
        for stage in ("start","bridge","finish"):
            flags=[]
            for row in rows:
                for p in row["probes"]:
                    if p["stage"]!=stage:
                        continue
                    choice,k=parse(p["action"],len(row["titles"]))
                    target=parse(p["target"],len(row["titles"]))
                    flags.append((choice=="open" and row["titles"][k] in row["support"]) if stage=="start" else (choice,k)==target)
            probe_flags[model,stage]=flags
            probes.append(dict(method=model,stage=stage,correct=sum(flags),n=len(flags),rate=sum(flags)/len(flags)))
    for name in ("base","dpo"):
        rows=aligned(csvrows(root/"controls"/f"clean_{name}.csv"),ids,"id")
        if any(r["gold"]!=ref["gold"] for r,ref in zip(rows,reference)):
            raise ValueError("Legacy task mismatch")
        for mode in ("react","coverage"):
            key=f"legacy_{name}_{mode}"
            answers[key]=[r[mode] for r in rows]
            answer_flags[key],stats=score(reference,answers[key])
            metrics.append(dict(method=key,**stats,all_support="",correct_with_all_support="",mean_passages="",stop="",repeated="",invalid=""))
    tests=[dict(control="title_base",candidate="title_dpo",metric="EM",**paired(answer_flags["title_base"],answer_flags["title_dpo"])),
           dict(control="title_base",candidate="title_dpo",metric="all_support",**paired(support_flags["title_base"],support_flags["title_dpo"]))]
    order=sorted(range(2),key=lambda k:tests[k]["p"])
    low=min(1.,2*tests[order[0]]["p"])
    tests[order[0]]["holm_p"]=low
    tests[order[1]]["holm_p"]=max(low,tests[order[1]]["p"])
    for a,b in [("title_sft","title_dpo"),("bm25","title_dpo"),("all","title_dpo"),
                ("legacy_base_react","legacy_dpo_react"),("legacy_base_coverage","legacy_dpo_coverage"),
                ("legacy_dpo_react","title_dpo"),("legacy_dpo_coverage","title_dpo"),("title_base","title_sft"),("legacy_base_react","all"),("bm25","all")]:
        tests.append(dict(control=a,candidate=b,metric="EM",**paired(answer_flags[a],answer_flags[b]),holm_p=""))
    tests.append(dict(control="title_sft",candidate="title_dpo",metric="all_support",**paired(support_flags["title_sft"],support_flags["title_dpo"]),holm_p=""))
    for stage in ("start","bridge","finish"):
        for a,b in [("base","sft"),("base","dpo"),("sft","dpo")]:
            tests.append(dict(control=a,candidate=b,metric="probe_"+stage,**paired(probe_flags[a,stage],probe_flags[b,stage]),holm_p=""))
    table(out/"comparison.csv",metrics)
    table(out/"action_probes.csv",probes)
    table(out/"paired_tests.csv",tests)
    table(out/"predictions.csv",[dict(id=k,question=r["question"],gold=r["gold"],**{m:v[j] for m,v in answers.items()})
                                for j,(k,r) in enumerate(zip(ids,reference))])


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root",type=Path,default=Path("experiments"))
    args=a.parse_args()
    grid(args.root)
    confirmation(args.root)

