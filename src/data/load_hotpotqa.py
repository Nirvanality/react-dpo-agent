"""Load HotpotQA distractor JSON into ReActAgent inputs."""
import json
import random
from pathlib import Path


def load_hotpotqa(path, num=-1, shuffle=False, seed=42):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if shuffle:
        random.Random(seed).shuffle(rows)
    if num >= 0:
        rows = rows[:num]
    return [
        {
            "question_id": row["_id"],
            "question": row["question"],
            "gold_answer": row["answer"],
            "context_paragraphs": [(title, " ".join(s.strip() for s in sentences)) for title, sentences in row["context"]],
        }
        for row in rows
    ]
