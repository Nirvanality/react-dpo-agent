"""Audit recorded ModelScope API calls against each dialogue's plugin declarations."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from src.data.load_msagent import iter_msagent

CALL = re.compile(r"<\|startofthink\|>(.*?)<\|endofthink\|>", re.S)
FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.I)
DECL = re.compile(r'\{\s*"plugin_name"\s*:')


def schemas(text):
    by_name = defaultdict(list)
    undecodable = 0
    for match in DECL.finditer(text):
        try:
            spec, _ = json.JSONDecoder().raw_decode(text, match.start())
            for route in spec["plugin_schema_for_model"]["paths"]:
                params = route.get("parameters", [])
                required = {p["name"] for p in params if str(p.get("required")).lower() == "true"}
                by_name[route["name"]].append((required, {p["name"] for p in params}))
        except (KeyError, TypeError, ValueError):
            undecodable += 1
    return by_name, undecodable


def audit(path):
    counts = Counter()
    tools = Counter()
    ids = set()
    for row in iter_msagent(path):
        if row["id"] in ids:
            raise ValueError(f"Duplicate dialogue id {row['id']}")
        ids.add(row["id"])
        declared, failures = schemas("\n".join(m["content"] for m in row["messages"] if m["role"] == "system"))
        counts["declaration_parse_errors"] += failures
        for m in row["messages"]:
            if m["role"] != "assistant":
                continue
            counts["assistant_turns"] += 1
            for block in CALL.findall(m["content"]):
                counts["call_blocks"] += 1
                try:
                    call = json.loads(FENCE.sub("", block))
                except ValueError:
                    counts["invalid_json"] += 1
                    continue
                if not isinstance(call, dict) or not isinstance(call.get("api_name"), str) or not isinstance(call.get("parameters"), dict):
                    counts["invalid_fields"] += 1
                    continue
                name = call["api_name"]
                tools[name] += 1
                keys = set(call["parameters"])
                if name not in declared:
                    counts["unmatched_declaration"] += 1
                elif not any(required <= keys <= allowed for required, allowed in declared[name]):
                    counts["key_mismatch"] += 1
                else:
                    counts["matched_name_and_keys"] += 1
    return dict(dataset="iic/MSAgent-Bench", split="dev", sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                dialogues=len(ids), counts=dict(counts), tool_calls=dict(tools.most_common()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit(args.data), ensure_ascii=False, indent=2), encoding="utf-8")

