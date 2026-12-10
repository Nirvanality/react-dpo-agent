"""Train same-question DPO adapters and compare them on a shared, disjoint HotpotQA split."""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path

import torch
from transformers import set_seed
from filelock import FileLock

from .agent import ReActAgent
from .backend import build_backend
from .build_preferences import build_dpo_pairs
from .data.load_hotpotqa import load_hotpotqa
from .failure_analysis import compute_stats
from .parser import assistant_turn, parse_action
from .prompts import build_messages
from .train_dpo import train
from .utils import load_config, read_jsonl, setup_logging, write_json, write_jsonl


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rollout_batch(agent, group, temperature):
    sessions = [agent.interact(**item) for item in group]
    active = [(i, s, next(s)) for i, s in enumerate(sessions)]
    finished = {}
    while active:
        replies = agent.backend.generate_batch([m for _, _, m in active], temperature=temperature,
                                              stop_at_observation=agent.agent_cfg.get("strict_tool_turn", True))
        pending = []
        for (i, session, _), reply in zip(active, replies, strict=True):
            try:
                pending.append((i, session, session.send(reply)))
            except StopIteration as result:
                finished[i] = result.value.to_dict()
        active = pending
    return [finished[i] for i in range(len(group))]



def collect(agent, items, size, temp, path, seed):
    # Fixed groups and per-group seeds make completed batches reusable after interruption.
    saved = read_jsonl(path) if path.exists() else []
    ids = [r["question_id"] for r in items]
    if [r["question_id"] for r in saved] != ids[:len(saved)]:
        raise ValueError(f"Trajectory order differs from expected split: {path}")
    if len(saved) < len(items) and len(saved) % size:
        raise ValueError(f"Incomplete batch: {path}")
    for start in range(len(saved), len(items), size):
        set_seed(seed + start)
        group = items[start:start + size]
        saved.extend(rollout_batch(agent, group, temp))
        tmp = path.with_suffix(".tmp")
        write_jsonl(tmp, saved)
        tmp.replace(path)
        print(f"{path.stem} {len(saved)}/{len(items)}", flush=True)
    return saved


def decision_pair(pair):
    # Condition on the shared transcript. Tool observations are inputs, never targets.
    prompt = list(pair["prompt"])
    for a, b in zip(pair["chosen"], pair["rejected"]):
        if a["role"] == b["role"] == "assistant":
            raw_a, raw_b = a["content"], b["content"]
            a = dict(a, content=assistant_turn(raw_a))
            b = dict(b, content=assistant_turn(raw_b))
            # Discard a projection if the executor had acted on text after a fabricated observation.
            if not a["content"] or not b["content"] or parse_action(a["content"]) != parse_action(raw_a) or parse_action(b["content"]) != parse_action(raw_b):
                return None
        if a == b:
            prompt.append(a)
            continue
        if a["role"] == b["role"] == "assistant":
            return dict(prompt=prompt, chosen=[a], rejected=[b],
                        question_id=pair["question_id"], rejected_type=pair["rejected_type"])
        break
    return None


def study(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    cfg["model"]["name"] = str(args.model.resolve())
    cfg["agent"]["strict_tool_turn"] = True
    cfg["inference"].update(backend="transformers", temperature=0., max_new_tokens=256)
    cfg["dpo"].update(num_train_epochs=1, gradient_accumulation_steps=1, logging_steps=1)
    cfg["paths"]["preferences_file"] = str(out / "decisions.jsonl")
    items = load_hotpotqa(args.hotpot, shuffle=True, seed=cfg["seed"])
    # Positions 5 and 6 were inspected during the original pilot. Exclude both.
    eligible = items[:5] + items[7:]
    training = eligible[:args.collect]
    holdout = eligible[args.collect:args.collect + args.test]
    ids = lambda rows: [r["question_id"] for r in rows]
    if len(holdout) != args.test or len(set(ids(training + holdout))) != args.collect + args.test:
        raise ValueError("Insufficient distinct HotpotQA examples")
    manifest = dict(train=ids(training), test=ids(holdout), excluded_pilot=ids(items[5:7]),
                    data_sha256=digest(args.hotpot), config=cfg, batch=args.batch, betas=args.betas,
                    pilot_sha256=digest(args.pilot) if args.pilot else None,
                    capture_sha256=digest(args.collection_dir/"training_trajectories.jsonl") if args.collection_dir else None,
                    eval_turns="runtime_observations_only", collection_turns="upstream_raw",
                    code={str(p.relative_to(Path(__file__).parent)):digest(p) for p in sorted(Path(__file__).parent.rglob("*.py"))})
    config_file = out / "protocol.json"
    if config_file.exists() and json.loads(config_file.read_text()) != manifest:
        raise ValueError("Protocol changed. Select a new output directory.")
    write_json(config_file, manifest)
    model = build_backend(cfg)
    capture_cfg = copy.deepcopy(cfg)
    capture_cfg["agent"]["strict_tool_turn"] = False
    base = ReActAgent(model, capture_cfg)
    pilot = read_jsonl(args.pilot) if args.pilot else []
    pilot = [r for r in pilot if r["question_id"] in set(ids(training))]
    for r in pilot:
        item = next(t for t in training if t["question_id"] == r["question_id"])
        if r["conversation"][:2] != build_messages(item["question"], cfg["agent"]["few_shot"]) or r["gold_answer"] != item["gold_answer"]:
            raise ValueError("Pilot transcript does not match the training prompt or answer")
    prior = {r["question_id"] for r in pilot}
    if args.collection_dir:
        source = json.loads((args.collection_dir/"protocol.json").read_text())
        if source["train"] != ids(training) or source["test"] != ids(holdout) or source["data_sha256"] != manifest["data_sha256"]:
            raise ValueError("Cached trajectories belong to a different experiment split")
        pool = read_jsonl(args.collection_dir/"training_trajectories.jsonl")
        if set(ids(pool)) != set(ids(training)):
            raise ValueError("Cached training coverage differs")
        for row in pool:
            item = next(t for t in training if t["question_id"] == row["question_id"])
            if row["gold_answer"] != item["gold_answer"] or row["conversation"][:2] != build_messages(item["question"], cfg["agent"]["few_shot"]):
                raise ValueError("Cached prompt or gold answer differs")
        write_json(out/"capture_protocol.json", source)
    else:
        pool = pilot + collect(base, [t for t in training if t["question_id"] not in prior],
                               args.batch, 0., out/"collection.jsonl", 42)
        for attempt, temp in enumerate([0.7, 0.9], 1):
            paired = {p["question_id"] for p in build_dpo_pairs(pool, len(training))}
            todo = [t for t in training if t["question_id"] not in paired]
            pool += collect(base, todo, args.batch, temp, out/f"resample_{attempt}.jsonl", 42 + attempt*1000)
    pairs = build_dpo_pairs(pool, len(training))
    if not pairs:
        raise RuntimeError("No within-question preferences available.")
    write_jsonl(out/"training_trajectories.jsonl", pool)
    write_jsonl(out/"preferences.jsonl", pairs)
    decisions = [d for p in pairs if (d := decision_pair(p)) is not None]
    if not decisions:
        raise ValueError("No distinct executable preference targets")
    write_jsonl(out/"decisions.jsonl", decisions)
    print(f"paired {len(pairs)} / {len(training)} questions", flush=True)
    cfg["agent"]["strict_tool_turn"] = True
    collect(ReActAgent(model, cfg), holdout, args.batch, 0., out/"baseline.jsonl", 42)
    del base, model
    gc.collect()
    torch.cuda.empty_cache()
    for beta in args.betas:
        dest = out/"adapters"/f"beta_{beta}"
        marker = dest / "complete.json"
        identity = dict(beta=beta, decisions_sha256=digest(out/"decisions.jsonl"))
        if marker.exists():
            if json.loads(marker.read_text()) != identity or not (dest/"adapter_model.safetensors").is_file():
                raise ValueError(f"Checkpoint or training inputs differ for {dest}")
        else:
            set_seed(cfg["seed"])
            train(copy.deepcopy(cfg), str(args.config), beta, dest)
            write_json(marker, identity)
        gc.collect()
        torch.cuda.empty_cache()
        agent = ReActAgent(build_backend(cfg, str(dest)), cfg)
        results = collect(agent, holdout, args.batch, 0., out/f"beta_{beta}.jsonl", 42)
        print(f"beta={beta} {compute_stats(results)['success_rate']:.4f}", flush=True)
        del agent
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--hotpot", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--collection-dir", type=Path, help="Reuse a verified collection with its protocol.json")
    parser.add_argument("--collect", type=int, default=32)
    parser.add_argument("--test", type=int, default=24)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--betas", type=float, nargs="+", default=[0.01, 0.1, 0.5])
    setup_logging()
    args = parser.parse_args()
    if min(args.batch, args.collect, args.test) < 1 or any(b <= 0 for b in args.betas) or len(set(args.betas)) != len(args.betas):
        parser.error("Use positive sizes and distinct positive beta values.")
    if args.pilot and args.collection_dir:
        parser.error("Choose either pilot trajectories or a complete cached collection.")
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.out/".study.lock"), timeout=0):
        study(args)

