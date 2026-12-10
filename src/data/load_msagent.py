"""Normalize MSAgent-Bench JSONL while retaining the original conversation content."""
import json
from itertools import islice
from pathlib import Path


def iter_msagent(path):
    aliases = {"human": "user", "gpt": "assistant"}
    with Path(path).open(encoding="utf-8-sig") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            messages = []
            for turn in row["conversations"]:
                role = turn.get("from", turn.get("role"))
                role = aliases.get(role, role)
                content = turn.get("value", turn.get("content"))
                if role not in {"system", "user", "assistant", "tool"} or not isinstance(content, str):
                    raise ValueError(f"Invalid message in {path}, line {line_no}")
                messages.append({"role": role, "content": content})
            yield {"id": row["id"], "messages": messages}


def load_msagent(path, num=-1):
    rows = iter_msagent(path)
    return list(rows if num < 0 else islice(rows, num))

