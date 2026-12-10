"""Rebuild all paired contrasts, schema diagnostics and HotpotQA sentence-level scores."""
import ast
from collections import Counter
import contextlib
import io
import json
import re
from pathlib import Path
import runpy
import sys
import urllib.request
from unittest.mock import patch

from scripts.audit_refinement import facts, run as audit
from scripts.refine_evidence import DATA, OPT, OUT, protocol
from scripts.refine_signatures import BETAS, grade
from scripts.summarize_controls import paired
from scripts.summarize_study import table
from src.course_study import digest
from src.parser import parse_action
from src.utils import exact_match, f1_score, read_json, read_jsonl, write_json

OFFICIAL = "https://raw.githubusercontent.com/hotpotqa/hotpot/fa3a36370899e1d85822de61e58c85ea19993154/hotpot_evaluate_v1.py"
SHA = "d35fc91a6db21d791dbdda11daf3856e9359f5701d54e3eefba20d88fecc02c0"


def verified(path, ids, key="id"):
    rows=read_jsonl(path)
    if [r[key] for r in rows]!=ids:
        raise ValueError(f"Incomplete or different question order in {path}")
    return rows


def official_scores(rows, raw, split):
    script=OUT/"hotpot_evaluate_v1.py"
    if not script.exists():
        script.write_bytes(urllib.request.urlopen(OFFICIAL,timeout=20).read())
    if digest(script)!=SHA:
        raise ValueError("Official evaluator fingerprint mismatch")
    pred=dict(answer={r["id"]:r["sentence"]["answer"] for r in rows},sp={r["id"]:r["sentence"]["facts"] for r in rows})
    gold=[dict(_id=r["id"],answer=r["gold"],supporting_facts=facts(raw[r["id"]])) for r in rows]
    write_json(OUT/f"official_{split}_pred.json",pred)
    write_json(OUT/f"official_{split}_gold.json",gold)
    # The evaluator uses only json.load. Substitute the standard-library parser when ujson is absent.
    with patch.dict(sys.modules,{"ujson":json}):
        evaluate=runpy.run_path(str(script))["eval"]
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream):
            evaluate(OUT/f"official_{split}_pred.json",OUT/f"official_{split}_gold.json")
    return ast.literal_eval(stream.getvalue().strip())


def run():
    inputs=read_json(DATA)
    p=protocol(inputs)
    raw={r["_id"]:r for r in inputs}
    audit()
    all_scores,comparisons,official=[],[],{}
    states={}
    coverage={}
    trajectories={}
    behavior=[]
    for split in ["old","development","fresh"]:
        ids=p[split]
        for policy in (["dpo"] if split=="development" else ["base","dpo"]):
            if split=="old" and policy=="dpo":
                rows=[dict(**{k:r[k] for k in ["id","gold","titles","support"]},trace=r["modes"]["prm"],
                           answer=r["modes"]["prm"]["answer"],sentence=None)
                      for r in verified(OPT/"dpo.jsonl",ids)]
            else:
                rows=verified(OUT/f"{policy}_{split}.jsonl",ids)
            covered=[set(r["support"])<={r["titles"][i] for i in r["trace"]["opened"]} for r in rows]
            trajectories[split,policy]=rows
            coverage[split,policy]=covered
            for version in (["original","sentence"] if rows[0]["sentence"] else ["original"]):
                ans=[r["answer"] if version=="original" else r["sentence"]["answer"] for r in rows]
                em=[exact_match(a,r["gold"]) for a,r in zip(ans,rows,strict=True)]
                states[split,policy,version]=em
                all_scores.append(dict(split=split,policy=policy,reader=version,n=len(rows),correct=sum(em),
                                  f1=sum(f1_score(a,r["gold"]) for a,r in zip(ans,rows))/len(rows),
                                  all_support=sum(covered),grounded_correct=sum(a and b for a,b in zip(em,covered)),
                                  mean_opened=sum(len(r["trace"]["opened"]) for r in rows)/len(rows)))
                if version=="sentence":
                    official[split]=official_scores(rows,raw,split)
                    lost=[r for r in rows if exact_match(r["gold"],r["answer"]) and not exact_match(r["gold"],r["sentence"]["answer"])]
                    write_json(OUT/f"reader_losses_{split}.json",[
                        dict(id=r["id"],question=r["question"],gold=r["gold"],original=r["answer"],sentence=r["sentence"]["answer"],
                             omitted_facts=sorted(set(facts(raw[r["id"]]))-set(map(tuple,r["sentence"]["facts"]))))
                        for r in lost])
        if split!="development":
            identical=0
            identical_answers=0
            for a,b in zip(trajectories[split,"base"],trajectories[split,"dpo"],strict=True):
                assert a["titles"]==b["titles"] and a["gold"]==b["gold"]
                if a["trace"]["opened"]==b["trace"]["opened"]:
                    identical+=1
                    identical_answers+=a["answer"]==b["answer"]
            behavior.append(dict(split=split,n=len(ids),same_ordered_passages=identical,
                                 same_raw_answer_with_same_passages=identical_answers))
            comparisons.append(dict(split=split,metric="policy_EM",**paired(states[split,"base","original"],states[split,"dpo","original"])))
            comparisons.append(dict(split=split,metric="policy_support",**paired(coverage[split,"base"],coverage[split,"dpo"])))
        if split!="old":
            comparisons.append(dict(split=split,metric="reader_EM",**paired(states[split,"dpo","original"],states[split,"dpo","sentence"])))
    react={}
    transcripts={}
    react_scores=[]
    for name in ["base","original","trained"]:
        rows=verified(OUT/f"react_{name}.jsonl",p["fresh"],"question_id")
        transcripts[name]=rows
        scores=[exact_match(r["final_answer"],r["gold_answer"]) for r in rows]
        react[name]=scores
        react_scores.append(dict(name=name,n=len(rows),correct=sum(scores),f1=sum(f1_score(r["final_answer"],r["gold_answer"]) for r in rows)/len(rows),
                            calls=sum(r["num_tool_calls"] for r in rows)/len(rows),loop=sum(r["loop_events"]>0 for r in rows),
                            unknown=sum(r["hallucination_events"]>0 for r in rows),parameter=sum(r["param_error_events"]>0 for r in rows),
                            clean_success=sum(r["success"] and not r["failure_type"] for r in rows)))
    for ref in ["base","original"]:
        comparisons.append(dict(split="fresh",metric=f"react_{ref}_to_trained_EM",**paired(react[ref],react["trained"])))
    examples={}
    for i,(a,b) in enumerate(zip(react["base"],react["trained"],strict=True)):
        if a!=b:
            direction="gained" if b else "lost"
            if direction not in examples:
                examples[direction]={m:transcripts[m][i] for m in ["base","original","trained"]}
    write_json(OUT/"react_cases.json",examples)
    arithmetic=[]
    for name in ["base","original","trained"]:
        rows=verified(OUT/f"arithmetic_{name}.jsonl",[f"probe-arithmetic-{i:02d}" for i in range(12)],"question_id")
        uses=lambda r:any(parse_action(m["content"]).tool=="calculator" for m in r["conversation"] if m["role"]=="assistant")
        def right_number(r):
            nums=re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?",r["final_answer"] or "")
            return len(nums)==1 and float(nums[0])==float(r["gold_answer"])
        arithmetic.append(dict(name=name,n=len(rows),correct=sum(exact_match(r["final_answer"],r["gold_answer"]) for r in rows),
                               single_correct_number=sum(right_number(r) for r in rows),
                               used_calculator=sum(uses(r) for r in rows),parameter_error=sum(r["param_error_events"]>0 for r in rows)))
    tasks=read_jsonl(OUT/"msagent_tasks.jsonl")
    schema=[]
    for m in ["base",*BETAS]:
        rows=verified(OUT/f"schema_{m}.jsonl",[r["id"] for r in tasks])
        for task,r in zip(tasks,rows,strict=True):
            result=grade(task,r["reply"])
            assert all(r[k]==v for k,v in result.items())
        decisions=[]
        for task,r in zip(tasks,rows,strict=True):
            if task["kind"]=="validate":
                first=re.match(r"^\s*(ACCEPT|REJECT)\b",r["reply"],re.I)
                decisions.append((first[1].upper() if first else None,task["target"]))
        leading=sum(a==b for a,b in decisions)
        calls=sum(r["correct"] for r in rows if r["kind"]!="validate")
        schema.append(dict(model=m,n=len(rows),correct=sum(r["correct"] for r in rows),
                           **{kind:sum(r["correct"] for r in rows if r["kind"]==kind) for kind in ["choose","repair","validate"]},
                           leading_validate_correct=leading,leading_total_correct=leading+calls,
                           false_accept=sum(a=="ACCEPT" and b=="REJECT" for a,b in decisions),
                           false_reject=sum(a=="REJECT" and b=="ACCEPT" for a,b in decisions),
                           no_leading_verdict=sum(a is None for a,b in decisions),
                           malformed=sum(r["malformed"] for r in rows),unknown=sum(r["unknown"] for r in rows),bad_args=sum(r["bad_args"] for r in rows)))
    mixed=read_jsonl(OUT/"mixed_preferences.jsonl")
    capture=read_jsonl(OUT/"sampled_states.jsonl")
    counts=Counter(r["kind"] for r in mixed)
    decisions=sum(parse_action(r["chosen"][0]["content"]).tool != parse_action(r["rejected"][0]["content"]).tool for r in mixed)
    assert all(r["chosen"]!=r["rejected"] for r in mixed)
    assert not {r["question_id"] for r in mixed}.intersection(p["fresh"])
    write_json(OUT/"training_counts.json",dict(pairs=len(mixed),categories=dict(counts),questions=len({r["question_id"] for r in mixed}),
               tool_or_stop_differs=decisions,other_executable_differences=len(mixed)-decisions,
               sampled_states=len(capture),completions=sum(len(r["outputs"]) for r in capture),new_sampled_pairs=counts["sampled_counterfactual"]))
    table(OUT/"policy_reader.csv",all_scores)
    table(OUT/"paired.csv",comparisons)
    table(OUT/"react.csv",react_scores)
    table(OUT/"arithmetic.csv",arithmetic)
    table(OUT/"passage_agreement.csv",behavior)
    table(OUT/"beta_schema.csv",schema)
    write_json(OUT/"official_scores.json",official)


if __name__=="__main__":
    run()
