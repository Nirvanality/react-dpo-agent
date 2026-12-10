"""Re-execute counterfactual tool decisions from identical ReAct states, train and evaluate."""
import argparse
from pathlib import Path
import random
import re

from filelock import FileLock
from transformers import set_seed

from scripts.refine_evidence import DATA, OUT, protocol
from src.agent import ReActAgent
from src.backend import build_backend
from src.course_study import collect, digest
from src.data.load_hotpotqa import load_hotpotqa
from src.parser import parse_action
from src.passage_policy import support_titles
from src.prompts import build_messages
from src.retriever import HotpotRetriever
from src.tools import build_tools
from src.train_dpo import train
from src.utils import exact_match, normalize_answer, read_json, read_jsonl, write_json, write_jsonl

COURSE = Path("experiments/course")
NEW = OUT / "react_adapter"


def execute(tools, action):
    if action.startswith("Final Answer: "):
        return dict(action=action, ok=True, text=action[14:], terminal=True)
    parsed = parse_action(action)
    tool = tools.get(parsed.tool)
    if tool is None:
        return dict(action=action, ok=False, text="unknown tool", terminal=False)
    result = tool.run(parsed.args or "")
    return dict(action=action, ok=result.ok, text=result.text if result.ok else result.error, terminal=False)


def after(prompt, outcome):
    return prompt + [dict(role="assistant", content=outcome["action"]),
                     dict(role="user", content="Observation: " + outcome["text"])]


def make_pairs(raw, p, cfg):
    branches = []
    def pair(qid, kind, prompt, good, bad):
        if good["action"] != bad["action"]:
            branches.append(dict(question_id=qid, kind=kind, prompt=prompt, positive=good, negative=bad))

    for row in raw:
        qid = row["_id"]
        if qid not in p["train"]:
            continue
        question = row["question"]
        docs = [(t," ".join(s.strip() for s in ss)) for t,ss in row["context"]]
        retriever = HotpotRetriever(docs, cfg["top_k_retrieval"], cfg["max_retrieval_chars"])
        tools = build_tools(retriever)
        prompt = build_messages(question, cfg["few_shot"])
        support = support_titles(row)
        hit = lambda x: support & set(re.findall(r"(?m)^\[([^\]]+)\]", x["text"]))
        first = execute(tools, f"Action: search[{question.strip()}]")
        if not hit(first):
            continue
        # Training-only oracle chooses among title queries visible in the question/first observation.
        pair(qid, "search_vs_unknown", prompt, first, execute(tools,f"Action: lookup[{question.strip()}]"))
        shared = after(prompt,first)
        seen = hit(first)
        obs = first["text"]
        attempts = []
        for title in sorted(support - seen):
            if title.casefold() in (question + " " + obs).casefold():
                candidate = execute(tools, f"Action: search[{title}]")
                if hit(candidate) - seen:
                    attempts.append(candidate)
        if attempts:
            nxt = attempts[0]
            pair(qid, "new_evidence_vs_repeat", shared, nxt, execute(tools,first["action"]))
            pair(qid, "new_evidence_vs_early_stop", shared, nxt, execute(tools,"Final Answer: unknown"))
            shared = after(shared,nxt)
            seen |= hit(nxt)
            obs += "\n" + nxt["text"]
        ans = normalize_answer(row["answer"])
        if seen == support and ans not in ("","yes","no") and f" {ans} " in f" {normalize_answer(obs)} ":
            good = execute(tools,"Final Answer: "+row["answer"])
            pair(qid, "grounded_stop_vs_repeat", shared, good, execute(tools, first["action"]))

    # Distinct supplemental arithmetic tasks with exact executable targets; separate provenance.
    for n in range(24):
        a,b = 17+3*n, 8+n
        expr, bad_expr, task = [
            (f"{a}*{b}", f"{a}x{b}", f"A shelf holds {a} boxes of {b} clips each. Calculate the total number of clips."),
            (f"{a}-{b}", f"{a} minus {b}", f"A container had {a} litres and {b} litres were removed. Calculate the remaining litres."),
            (f"({a}+{b})*2", f"two*({a}+{b})", f"A rectangle measures {a} by {b} metres. Calculate its perimeter."),
        ][n%3]
        tools = build_tools(HotpotRetriever([]))
        prompt = build_messages(task,cfg["few_shot"])
        valid = execute(tools, f"Action: calculator[{expr}]")
        bad = execute(tools, f"Action: calculator[{bad_expr}]")
        assert valid["ok"] and not bad["ok"]
        qid = f"synthetic-arithmetic-{n:02d}"
        pair(qid,"valid_vs_invalid_calculator",prompt,valid,bad)
        pair(qid,"calculator_vs_search",prompt,valid,execute(tools,f"Action: search[{expr}]"))
        pair(qid,"stop_after_calculation",after(prompt,valid),execute(tools,"Final Answer: "+valid["text"]),
             execute(tools,valid["action"]))
    if not branches:
        raise ValueError("No executable pairs")
    random.Random(982401).shuffle(branches)
    write_jsonl(OUT / "branches.jsonl",branches)
    write_jsonl(OUT / "preferences.jsonl",[
        dict(question_id=r["question_id"], kind=r["kind"], prompt=r["prompt"],
             chosen=[dict(role="assistant",content=r["positive"]["action"])],
             rejected=[dict(role="assistant",content=r["negative"]["action"])]) for r in branches])
    return branches


def run(stage):
    raw = read_json(DATA)
    p = protocol(raw)
    config = read_json(COURSE / "protocol.json")["config"]
    config["model"]["name"] = str(Path("../model").resolve())
    pref = OUT / "mixed_preferences.jsonl"
    if stage == "prepare":
        make_pairs(raw,p,config["agent"])
        return
    if stage == "train":
        identity = dict(prefs=digest(pref), beta=.1, seed=982401, rank=16, lr=1e-5, epochs=1,
                        accumulation=2, max_prompt=2304, max_length=2400)
        marker = NEW / "complete.json"
        if marker.exists():
            if read_json(marker)["settings"] != identity or read_json(marker)["weights"] != digest(NEW/"adapter_model.safetensors"):
                raise ValueError("Checkpoint mismatch")
        else:
            set_seed(identity["seed"])
            config["paths"]["preferences_file"] = str(pref.resolve())
            config["dpo"].update(lora_r=16,lora_alpha=32,learning_rate=1e-5,
                                 gradient_accumulation_steps=2,max_prompt_length=2304,max_length=2400,
                                 num_train_epochs=1,logging_steps=5)
            train(config, "configs/config.yaml", .1, NEW)
            write_json(marker,dict(settings=identity,weights=digest(NEW/"adapter_model.safetensors")))
        checkpoints=list(NEW.glob("checkpoint-*/trainer_state.json"))
        if checkpoints:
            from trl import DPOConfig
            state=read_json(max(checkpoints,key=lambda c:int(c.parent.name.split("-")[-1])))
            defaults=DPOConfig.__dataclass_fields__
            write_json(OUT/"training_curve.json",dict(global_step=state["global_step"],epoch=state["epoch"],
                       trainer_seed=defaults["seed"].default,data_seed=defaults["data_seed"].default,
                       input_shuffle_seed=identity["seed"],history=state["log_history"]))
        return
    adapters = {"base":None, "original":COURSE/"adapters/beta_0.1", "trained":NEW}
    by_id = {it["question_id"]:it for it in load_hotpotqa(DATA)}
    model = build_backend(config,str(adapters[stage]) if adapters[stage] else None)
    collect(ReActAgent(model,config),[by_id[k] for k in p["fresh"]],6,0.,OUT/f"react_{stage}.jsonl",42)
    # An auxiliary arithmetic check uses different wordings, numbers and distractor passages.
    diagnostic = []
    for i in range(12):
        a, b = 74+7*i, 5+i
        question, answer = [
            (f"{a*b} notebooks are shared equally among {b} groups. How many does each group receive?", a),
            (f"A shop sells {a} tickets on Friday and twice as many on Saturday. How many tickets did it sell in total?", 3*a),
            (f"A {a} km journey has two completed legs of {b} km each. How many km remain?", a-2*b)
        ][i%3]
        diagnostic.append(dict(question_id=f"probe-arithmetic-{i:02d}",question=question,gold_answer=str(answer),
                               context_paragraphs=[("Arithmetic","Addition, subtraction, multiplication and division are arithmetic operations.")]))
    collect(ReActAgent(model,config),diagnostic,6,0.,OUT/f"arithmetic_{stage}.jsonl",42)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["prepare","train","base","original","trained"])
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True,parents=True)
    with FileLock(str(OUT / ("prepare.lock" if stage=="prepare" else "gpu.lock"))):
        run(stage)
