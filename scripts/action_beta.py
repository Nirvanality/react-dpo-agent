"""Matched beta ablation for the 292-pair ReAct policy. Run from the repository root."""
import argparse
import random
import re
from pathlib import Path

from filelock import FileLock
from transformers import set_seed

from scripts.refine_evidence import DATA
from scripts.scale_study import COURSE, PRIOR, ROOT as SCALE, batches, config, make_item
from src.agent import ReActAgent
from src.backend import build_backend
from src.course_study import digest, rollout_batch
from src.train_dpo import train
from src.utils import read_json, read_jsonl, write_json

OUT = Path("experiments/action_beta")
PREFS = PRIOR / "mixed_preferences.jsonl"
REFERENCE = PRIOR / "react_adapter"
ARMS = ("base", "0.01", "0.1", "0.5")
SEED = 982401


def prepare():
    previous = read_json(SCALE / "protocol.json")
    corpus = read_json(DATA)
    pairs = read_jsonl(PREFS)
    base = read_json(REFERENCE / "complete.json")
    if len(pairs) != 292 or digest(PREFS) != base["settings"]["prefs"] or digest(DATA) != previous["data"]:
        raise ValueError("Training or evaluation corpus differs from the reference")
    if base["weights"] != digest(REFERENCE / "adapter_model.safetensors"):
        raise ValueError("Reference adapter checksum mismatch")
    excluded = set(previous["excluded"] + previous["prior60"] + previous["new60"] + previous["latency6"])
    excluded.update(r["question_id"] for r in pairs)
    norm = lambda row: " ".join(row["question"].casefold().split())
    seen = {norm(r) for r in corpus if r["_id"] in excluded}
    random.Random(810267).shuffle(corpus)
    ids = []
    for row in corpus:
        question = norm(row)
        if row["_id"] in excluded or question in seen or re.search(r"\b(?:a|answer)\s*:\s*\S", question):
            continue
        seen.add(question)
        ids.append(row["_id"])
        if len(ids) == 120:
            break
    if len(set(ids)) != 120 or set(ids) & excluded:
        raise ValueError("Incomplete or overlapping holdout")
    protocol = dict(ids=ids, excluded=sorted(excluded), split_seed=810267, data_sha256=previous["data"],
                    reference=base, arms=list(ARMS), batch=6, temperature=0., training_pairs=292,
                    updates=146, trainer_seed=42, training_config=read_json(COURSE/"protocol.json")["config"]["dpo"],
                    primary="Exact paired McNemar on EM for beta 0.01 and 0.5 vs 0.1; Holm for two tests",
                    secondary="Per-trajectory unknown tool, repeated call, parameter error, mean tool calls and F1",
                    sources={s:digest(Path(s)) for s in ["src/agent.py","src/train_dpo.py","src/parser.py",
                                                         "src/backend.py","scripts/action_beta.py"]})
    manifest = OUT / "protocol.json"
    if manifest.exists() and read_json(manifest) != protocol:
        raise ValueError("Output directory belongs to another protocol")
    if not manifest.exists():
        write_json(manifest, protocol)
    return protocol


def adapter(arm):
    return REFERENCE if arm == "0.1" else OUT / "adapters" / arm


def train_arm(arm, protocol):
    beta = float(arm)
    target = adapter(arm)
    marker = target / "complete.json"
    settings = dict(protocol["reference"]["settings"], beta=beta)
    if marker.exists():
        saved = read_json(marker)
        if saved["settings"] != settings or saved["weights"] != digest(target / "adapter_model.safetensors"):
            raise ValueError("Adapter checksum or settings mismatch")
        return
    if arm == "0.1":
        raise ValueError("Missing original adapter")
    cfg = config("7")
    cfg["paths"]["preferences_file"] = str(PREFS.resolve())
    cfg["dpo"].update(lora_r=settings["rank"], lora_alpha=32, learning_rate=settings["lr"],
                      gradient_accumulation_steps=settings["accumulation"], per_device_train_batch_size=1,
                      max_prompt_length=settings["max_prompt"], max_length=settings["max_length"],
                      num_train_epochs=settings["epochs"], logging_steps=5)
    set_seed(settings["seed"])
    train(cfg, "configs/config.yaml", beta, target)
    state = read_json(target / "checkpoint-146" / "trainer_state.json")
    if state["global_step"] != protocol["updates"] or state["epoch"] != 1:
        raise ValueError("Incomplete training")
    write_json(OUT / f"training_{arm}.json", dict(step=146, history=state["log_history"]))
    write_json(marker, dict(settings=settings, weights=digest(target / "adapter_model.safetensors")))


def evaluate(arm, protocol):
    cfg = config("7")
    weight = None
    if arm != "base":
        target = adapter(arm)
        saved = read_json(target / "complete.json")
        if saved["weights"] != digest(target / "adapter_model.safetensors") or saved["settings"] != dict(
                protocol["reference"]["settings"], beta=float(arm)):
            raise ValueError("Unverified adapter")
        weight = str(target)
    raw = {r["_id"]:r for r in read_json(DATA)}
    agent = ReActAgent(build_backend(cfg, weight), cfg)
    def run(ids):
        return rollout_batch(agent, [make_item(raw[k]) for k in ids], 0.)
    batches(OUT / f"react_{arm}.jsonl", protocol["ids"], "question_id", run, protocol["batch"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "train", "evaluate"])
    parser.add_argument("arm", nargs="?", choices=ARMS)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    with FileLock(str(OUT / "protocol.lock")):
        protocol = prepare()
    if args.stage != "prepare":
        if args.arm is None or (args.stage == "train" and args.arm == "base"):
            parser.error("Select a valid arm for this stage")
        with FileLock(str(PRIOR / "gpu.lock")):
            if args.stage == "train":
                train_arm(args.arm, protocol)
            else:
                evaluate(args.arm, protocol)
