"""Paired policy and reader experiments with frozen inputs and disjoint splits."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import random
import re

from filelock import FileLock

from scripts.optional_study import rollout
from src.backend import build_backend
from src.course_study import digest
from src.evidence_completion import verify_batch
from src.passage_policy import document, support_titles
from src.process_reward import ProcessReward
from src.utils import read_json, read_jsonl, write_json, write_jsonl

OUT = Path("experiments/refinement")
OPT = Path("experiments/optional")
STUDY = Path("experiments/passage_policy")
DATA = Path("data/hotpot_dev_distractor_v1.json")
ADAPTER = STUDY / "adapters/dpo"
BATCH = 6


def save(path, rows):
    tmp = path.with_suffix(".tmp")
    write_jsonl(tmp, rows)
    tmp.replace(path)


def protocol(raw):
    last = read_json(OPT / "protocol.json")
    excluded = set(last["excluded"] + last["train"] + last["development"] + last["test"])
    key = lambda row: " ".join(row["question"].casefold().split())
    seen = {key(r) for r in raw if r["_id"] in excluded}
    rows = list(raw)
    random.Random(982401).shuffle(rows)
    fresh = []
    for row in rows:
        q = key(row)
        if row["_id"] in excluded or q in seen or re.search(r"\b(?:a|answer)\s*:\s*\S", q):
            continue
        seen.add(q)
        fresh.append(row["_id"])
        if len(fresh) == 60:
            break
    assert len(set(fresh)) == 60 and not set(fresh) & excluded
    p = dict(fresh=fresh, development=last["development"], old=last["test"],
             train=last["train"], excluded=sorted(excluded), seed=982401,
             sha256=digest(DATA), prm=digest(OPT / "passage_prm.json"),
             dpo=digest(ADAPTER / "adapter_model.safetensors"),
             bonus=read_json(OPT / "development.json")["bonus"], budget=4, batch=BATCH,
             primary="fresh base+PRM vs DPO+PRM answer EM; paired exact McNemar",
             reader="same DPO+PRM opened text, fixed 1400 characters, choose sentence IDs then extract answer; compare on development and fresh",
             react="original base vs trained branch-action DPO on same 60 fresh questions, exploratory",
             diagnostics="original five beta adapters plus base, single-step signature tasks")
    assert p["sha256"] == last["data_sha256"] and p["dpo"] == last["dpo"]
    path = OUT / "protocol.json"
    with FileLock(str(OUT / "protocol.lock")):
        if path.exists():
            if p != read_json(path):
                raise ValueError("Protocol changed")
        else:
            write_json(path, p)
    return p


def sentences(row, item, opened):
    paragraphs = dict(row["context"])
    visible = {}
    for j in opened:
        title = item["docs"][j][0]
        offset = 0
        for k, s in enumerate(paragraphs[title]):
            s = s.strip()
            remaining = 1400 - offset
            if remaining <= 0:
                break
            if s[:remaining]:
                visible[f"{j+1}.{k+1}"] = (title, k, s[:remaining], len(s) <= remaining)
            offset += len(s) + 1
    return visible


def sentence_reader(model, group, items, traces):
    visible = [sentences(r, i, t["opened"]) for r, i, t in zip(group, items, traces, strict=True)]
    prompts = []
    for row, lookup in zip(group, visible):
        evidence = "\n".join(f"{k} [{v[0]}] {v[2]}" for k, v in lookup.items())
        prompts.append([dict(role="system", content="Select the minimal evidence sentences needed to answer the question, including the bridge fact and the answer fact. Output only their numeric IDs separated by commas, e.g. 3.2, 7.1."),
                        dict(role="user", content=f"Question: {row['question']}\n{evidence}")])
    selections = model.generate_batch(prompts, temperature=0., max_new_tokens=40)
    inputs, cited = [], []
    for row, lookup, selection in zip(group, visible, selections, strict=True):
        ids = list(dict.fromkeys(k for k in re.findall(r"(?<!\d)\d+\.\d+(?!\d)", selection) if k in lookup))
        cited.append(ids)
        evidence = "\n".join(f"[{lookup[k][0]}] {lookup[k][2]}" for k in ids)
        inputs.append([dict(role="system", content="Answer from the selected evidence. Output only the shortest specific name, value with units, phrase, or yes/no answering the question."),
                       dict(role="user", content=f"Question: {row['question']}\nEvidence:\n{evidence}")])
    answers = model.generate_batch(inputs, temperature=0., max_new_tokens=48)
    return [dict(answer=a.strip(), selection=s, facts=[[v[k][0],v[k][1]] for k in ids])
            for a,s,v,ids in zip(answers,selections,visible,cited,strict=True)]


def run(method):
    raw = read_json(DATA)
    p = protocol(raw)
    rows = {r["_id"]:r for r in raw}
    config = read_json(STUDY / "protocol.json")["config"]
    config["model"]["name"] = str(Path("../model").resolve())
    prm = ProcessReward(read_json(OPT / "passage_prm.json"))
    model = build_backend(config, str(ADAPTER) if method == "dpo" else None)
    for split in (["old","fresh"] if method == "base" else ["development","fresh"]):
        path = OUT / f"{method}_{split}.jsonl"
        saved = read_jsonl(path) if path.exists() else []
        ids = p[split]
        if [r["id"] for r in saved] != ids[:len(saved)] or len(saved) % BATCH:
            raise ValueError(f"Wrong prefix for {path}")
        for pos in range(len(saved), len(ids), BATCH):
            group = [rows[k] for k in ids[pos:pos+BATCH]]
            items = [document(r) for r in group]
            traces = rollout(model, prm, items, "prm", p["bonus"], {})
            with model.model.disable_adapter() if method == "dpo" else nullcontext():
                answers, notes = verify_batch(model, items, [t["opened"] for t in traces])
                alternate = sentence_reader(model, group, items, traces) if method == "dpo" else [None]*len(group)
            for r,i,t,a,n,alt in zip(group,items,traces,answers,notes,alternate,strict=True):
                saved.append(dict(id=i["id"], question=i["question"], gold=r["answer"], support=sorted(support_titles(r)),
                                  titles=[d[0] for d in i["docs"]], trace=t, answer=a, verification=n, sentence=alt))
            save(path, saved)
            print(method, split, len(saved), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["base","dpo"])
    method = parser.parse_args().method
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / "gpu.lock")):
        run(method)
