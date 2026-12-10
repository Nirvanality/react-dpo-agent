"""Sample and execute alternative assistant actions at shared training states."""
import json
import random
import re

from filelock import FileLock
from transformers import set_seed

from scripts.refine_evidence import DATA, OUT, save
from scripts.refine_react import COURSE, execute
from src.backend import build_backend
from src.parser import assistant_turn, parse_action, parse_final_answer
from src.passage_policy import support_titles
from src.retriever import HotpotRetriever
from src.tools import build_tools
from src.utils import exact_match, read_json, read_jsonl, write_jsonl
from pathlib import Path


def canonical(reply):
    text = assistant_turn(reply)
    call = parse_action(text)
    if call.ok:
        return f"Action: {call.tool}[{call.args}]"
    final = parse_final_answer(text)
    return "Final Answer: " + final if final else ""


def run():
    cfg = read_json(COURSE / "protocol.json")["config"]
    cfg["model"]["name"] = str(Path("../model").resolve())
    model = build_backend(cfg)
    raw = {r["_id"]:r for r in read_json(DATA)}
    existing = read_jsonl(OUT/"branches.jsonl")
    buckets = {}
    for b in existing:
        if b["question_id"] in raw:
            state = json.dumps(b["prompt"], ensure_ascii=False)
            buckets.setdefault((b["question_id"],state),[]).append(b)
    keys = sorted(buckets)
    random.Random(982401).shuffle(keys)
    keys = keys[:72]
    sampled = []
    path = OUT/"sampled_states.jsonl"
    if path.exists():
        sampled = read_jsonl(path)
    if [(r["id"],json.dumps(r["prompt"],ensure_ascii=False)) for r in sampled] != keys[:len(sampled)]:
        raise ValueError("Wrong sampling cache")
    for pos in range(len(sampled),len(keys),3):
        batch = keys[pos:pos+3]
        prompts = [buckets[k][0]["prompt"] for k in batch]
        set_seed(982401+pos)
        replies = model.generate_batch([p for p in prompts for _ in range(2)],temperature=.85,max_new_tokens=112,
                                       stop_at_observation=True)
        for i,((qid, key),prompt) in enumerate(zip(batch,prompts,strict=True)):
            row = raw[qid]
            docs = [(t," ".join(s.strip() for s in ss)) for t,ss in row["context"]]
            tools = build_tools(HotpotRetriever(docs,cfg["agent"]["top_k_retrieval"],cfg["agent"]["max_retrieval_chars"]))
            previous = {canonical(m["content"]) for m in prompt if m["role"]=="assistant"}
            titles = lambda s: set(re.findall(r"(?m)^\[([^\]]+)\]",s.replace("Observation: ","",1)))
            seen = set().union(*(titles(m["content"]) for m in prompt if m["role"]=="user"))
            gold = support_titles(row)
            def utility(o):
                if not o["ok"] or o["action"] in previous:
                    return -2
                if o["terminal"]:
                    return 3 if exact_match(o["text"],row["answer"]) and gold<=seen else -1
                if parse_action(o["action"]).tool=="search":
                    return 2 if (titles(o["text"]) & gold) - seen else 0
                return 0
            actions = {}
            for b in buckets[(qid,key)]:
                for side in ["positive","negative"]:
                    o=b[side]
                    actions[o["action"]]=dict(**o,source="constructed",utility=utility(o))
            proposals = replies[2*i:2*i+2]
            for reply in proposals:
                act=canonical(reply)
                if act:
                    o=execute(tools,act)
                    actions[act]=dict(**o,source="sampled",utility=utility(o))
            possible=[(a,b) for a in actions.values() for b in actions.values()
                      if a["utility"]>b["utility"] and a["utility"]>0 and
                      "sampled" in {a["source"],b["source"]}]
            possible.sort(key=lambda pair:(sum(v["source"]=="sampled" for v in pair),pair[0]["utility"]-pair[1]["utility"]),reverse=True)
            sampled.append(dict(id=qid,prompt=prompt,outputs=proposals,branches=list(actions.values()),
                                pair=[v["action"] for v in possible[0]] if possible else []))
        save(path,sampled)
    prefs=read_jsonl(OUT/"preferences.jsonl")
    def signature(prompt,a,b):
        return json.dumps([prompt,a,b],ensure_ascii=False)
    seen={signature(r["prompt"],r["chosen"][0]["content"],r["rejected"][0]["content"]) for r in prefs}
    for s in sampled:
        if s["pair"]:
            a,b=s["pair"]
            key=signature(s["prompt"],a,b)
            if key not in seen:
                prefs.append(dict(question_id=s["id"],kind="sampled_counterfactual",prompt=s["prompt"],
                                  chosen=[dict(role="assistant",content=a)],rejected=[dict(role="assistant",content=b)]))
                seen.add(key)
    random.Random(982401).shuffle(prefs)
    write_jsonl(OUT/"mixed_preferences.jsonl",prefs)


if __name__=="__main__":
    with FileLock(str(OUT/"gpu.lock")):
        run()
