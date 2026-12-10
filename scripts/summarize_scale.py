"""Score paired size, policy, reader and seed comparisons from saved traces."""
import math
import re
from collections import Counter
from statistics import median

from scripts.scale_study import ARMS,CALIBRATION,DATA,PRIOR,ROOT,SOURCES,checked
from scripts.summarize_controls import paired
from scripts.summarize_study import table
from src.parser import parse_action
from src.passage_policy import document,support_titles
from src.utils import exact_match,f1_score,read_json,read_jsonl,write_json,write_jsonl

ALL_ARMS=(*ARMS,"7seed")
SPLITS=("prior60","new60")


def complete(path,ids,key="id"):
    rows=checked(path,ids,key)
    if len(rows)!=len(ids):raise ValueError(f"Missing rows in {path}")
    return rows


def qa_flags(ids,pred,raw):
    flags=[exact_match(a,raw[k]["answer"]) for k,a in zip(ids,pred,strict=True)]
    return flags,dict(n=len(ids),correct=sum(flags),em=sum(flags)/len(ids),
                      f1=sum(f1_score(a,raw[k]["answer"]) for k,a in zip(ids,pred,strict=True))/len(ids))


def holm(pvalues):
    adjusted=[None]*len(pvalues)
    ceiling=0.
    for i,k in enumerate(sorted(range(len(pvalues)),key=lambda j:pvalues[j])):
        ceiling=max(ceiling,(len(pvalues)-i)*pvalues[k])
        adjusted[k]=min(1.,ceiling)
    return adjusted


def diag(arm):
    p=read_json(ROOT/"protocol.json")
    name="base" if arm=="7base" else "trained"
    arith=PRIOR/f"arithmetic_{name}.jsonl" if arm.startswith("7") else ROOT/f"arith_{arm}.jsonl"
    a=complete(arith,[f"probe-arithmetic-{i:02d}" for i in range(12)],"question_id")
    strict=sum(exact_match(r["final_answer"],r["gold_answer"]) for r in a)
    numeric=0
    for r in a:
        vals=re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?",r["final_answer"] or "")
        numeric+=len(vals)==1 and float(vals[0])==float(r["gold_answer"])
    tasks=read_jsonl(PRIOR/"msagent_tasks.jsonl")
    path=PRIOR/"schema_base.jsonl" if arm=="7base" else ROOT/f"schema_{arm}.jsonl"
    s=complete(path,[t["id"] for t in tasks])
    verdicts=[]
    for r,t in zip(s,tasks,strict=True):
        if t["kind"]=="validate":
            m=re.match(r"^\s*(ACCEPT|REJECT)\b",r["reply"],re.I)
            verdicts.append((m[1].upper() if m else "",t["target"]))
    bench=complete(ROOT/f"latency_{arm}.jsonl",p["latency6"],"question_id")
    seconds=[r["timing"]["seconds"] for r in bench]
    uses=sum(any(parse_action(m["content"]).tool=="calculator" for m in r["conversation"] if m["role"]=="assistant") for r in a)
    return (dict(arm=arm,strict_arithmetic_12=strict,single_number_12=numeric,calculator_12=uses,
                 schema_strict_72=sum(r["correct"] for r in s),
                 **{f"{k}_24":sum(r["correct"] for r in s if r["kind"]==k) for k in ["choose","repair","validate"]},
                 leading_verdict_24=sum(x==y for x,y in verdicts),false_accept_12=sum(x=="ACCEPT" and y=="REJECT" for x,y in verdicts)),
            dict(arm=arm,n=len(bench),median_seconds=median(seconds),mean_seconds=sum(seconds)/len(seconds),
                 mean_calls=sum(r["num_tool_calls"] for r in bench)/len(bench),
                 peak_allocated_mib=max(r["timing"]["peak_allocated_mib"] for r in bench),
                 peak_reserved_mib=max(r["timing"]["peak_reserved_mib"] for r in bench)))


def run():
    p=read_json(ROOT/"protocol.json")
    raw={r["_id"]:r for r in read_json(DATA)}
    assert len(set(p["new60"]))==60 and not set(p["new60"])&set(p["excluded"])
    qs=lambda group:{" ".join(raw[k]["question"].casefold().split()) for k in group}
    assert not qs(p["new60"])&qs(p["excluded"])
    flags={}
    outcomes={}
    raw_react=[]
    reader=[]
    records=[]
    recoveries=[]
    for split in SPLITS:
        ids=p[split]
        for arm in ALL_ARMS:
            if split=="prior60" and arm in ("7base","7dpo"):
                path=PRIOR/("react_base.jsonl" if arm=="7base" else "react_trained.jsonl")
            else:
                path=ROOT/f"react_{arm}_{split}.jsonl"
            data=complete(path,ids,"question_id")
            preds=[r["final_answer"] for r in data]
            f,metric=qa_flags(ids,preds,raw)
            assert all(r["success"]==x and r["gold_answer"]==raw[k]["answer"] for r,x,k in zip(data,f,ids,strict=True))
            flags[split,arm]=f
            outcomes[split,arm]=preds
            raw_react.append(dict(split=split,arm=arm,**metric,
                              mean_calls=sum(r["num_tool_calls"] for r in data)/len(data),
                              repeated=sum(r["loop_events"]>0 for r in data),parameter=sum(r["param_error_events"]>0 for r in data),
                              hallucination=sum(r["hallucination_events"]>0 for r in data),
                              clean_correct=sum(r["success"] and not r["failure_type"] for r in data)))
            records.extend(dict(split=split,id=k,arm=arm,answer=a,gold=raw[k]["answer"],correct=x) for k,a,x in zip(ids,preds,f))
            if arm in ARMS:
                rr=complete(ROOT/f"recover_{arm}_{split}.jsonl",ids)
                assert [x["original"] for x in rr]==preds
                recovered=[x["answer"] for x in rr]
                changed,rm=qa_flags(ids,recovered,raw)
                assert all(not a or b for a,b in zip(f,changed))
                more=sum(x["extra_generation"] for x in rr)
                recoveries.append(dict(split=split,arm=arm,**rm,strict_correct=sum(f),gained=sum(changed)-sum(f),
                                       terminal_no_action=sum(x["failure_type"]=="no_action" for x in data),
                                       extra_generations=more,extra_tool_calls=0))
                records.extend(dict(split=split,id=k,arm=arm+"/recovery",answer=a,gold=raw[k]["answer"],correct=x)
                               for k,a,x in zip(ids,recovered,changed))
        first={}
        for size in ("7","14"):
            rows=complete(ROOT/f"read_{size}_{split}.jsonl",ids)
            for source in (*SOURCES,*CALIBRATION):
                method=f"{source}/reader{size}"
                preds=[r["modes"][source]["answer"] for r in rows]
                opened=[r["modes"][source]["opened"] for r in rows]
                if size=="7":
                    first[source]=opened
                else:
                    assert first[source]==opened
                f,metric=qa_flags(ids,preds,raw)
                hit=[]
                for k,op in zip(ids,opened,strict=True):
                    docs=document(raw[k])["docs"]
                    assert len(op)==len(set(op)) and all(0<=i<len(docs) for i in op)
                    hit.append(support_titles(raw[k])<={docs[i][0] for i in op})
                flags[split,method]=f
                outcomes[split,method]=preds
                reader.append(dict(split=split,selector=source,reader=size,**metric,all_support=sum(hit),
                                   grounded_correct=sum(x and h for x,h in zip(f,hit)),mean_opened=sum(map(len,opened))/len(ids)))
                records.extend(dict(split=split,id=k,arm=method,answer=a,gold=raw[k]["answer"],correct=x)
                               for k,a,x in zip(ids,preds,f))
    comparisons=[]
    by_type=[]
    for split in SPLITS:
        ids=p[split]
        for typ in sorted({raw[k]["type"] for k in ids}):
            indices=[i for i,k in enumerate(ids) if raw[k]["type"]==typ]
            for arm in ALL_ARMS:
                hits=sum(flags[split,arm][i] for i in indices)
                by_type.append(dict(split=split,question_type=typ,arm=arm,n=len(indices),correct=hits,em=hits/len(indices)))
    examples={}
    for split in SPLITS:
        for before,after in [("7base","14base"),("14base","14dpo"),("7base","7dpo"),("7base","7seed"),
                             ("7dpo","7seed"),("7dpo","14base"),("7dpo","14dpo"),
                             *((f"{s}/reader7",f"{s}/reader14") for s in (*SOURCES,*CALIBRATION)),
                             *((f"sel14raw/reader{x}",f"sel14prm/reader{x}") for x in ("7","14"))]:
            a,b=flags[split,before],flags[split,after]
            stats=paired(a,b)
            primary=split=="new60" and (before,after) in [
                ("7base","14base"),("14base","14dpo"),("sel7dpo_prm/reader7","sel7dpo_prm/reader14")]
            comparisons.append(dict(split=split,before_arm=before,after_arm=after,**stats,primary=primary,holm_p=""))
            if primary:
                case={}
                for i,(x,y) in enumerate(zip(a,b)):
                    if x==y:continue
                    label="gained" if y else "lost"
                    if label not in case:
                        k=p[split][i]
                        case[label]=dict(id=k,question=raw[k]["question"],gold=raw[k]["answer"],
                                         before=outcomes[split,before][i],after=outcomes[split,after][i])
                examples[before+" -> "+after]=case
    prim=[r for r in comparisons if r["primary"]]
    assert len(prim)==3
    for r,v in zip(prim,holm([r["p"] for r in prim]),strict=True):
        r["holm_p"]=v
    diagnostics,timing=zip(*(diag(a) for a in ARMS))
    table(ROOT/"react.csv",raw_react)
    table(ROOT/"readers.csv",reader)
    table(ROOT/"paired.csv",comparisons)
    table(ROOT/"diagnostics.csv",list(diagnostics))
    table(ROOT/"latency.csv",list(timing))
    table(ROOT/"by_question_type.csv",by_type)
    table(ROOT/"recovery.csv",recoveries)
    write_json(ROOT/"cases.json",examples)
    write_jsonl(ROOT/"predictions.jsonl",records)
    assert len(records)==(len(ALL_ARMS)+len(ARMS)+2*(len(SOURCES)+len(CALIBRATION)))*120


if __name__=="__main__":
    run()
