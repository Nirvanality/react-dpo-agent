"""Keep concise ReAct answers and ask the reader to resolve missing or wordy answers."""
import re

from .evidence_reader import read_batch

POLAR = re.compile(r"^(?:is|are|was|were|do|does|did|has|have|had|can|could|will|would|should)\b", re.I)
DIRECT = re.compile(r"^(yes|no)(?=$|[,.!:;\s])", re.I)
MAX_ANSWER_WORDS = 12


def select_answer(question, original):
    """Return (answer, needs_reader), using only the question and the raw prediction."""
    text = (original or "").strip()
    direct = DIRECT.match(text)
    if POLAR.match(question.strip()) and direct:
        return direct.group(1).lower(), False
    return original, not text or len(text.split()) > MAX_ANSWER_WORDS


def answer_batch(backend, items, trajectories):
    chosen = []
    indices = []
    for i, (item, trace) in enumerate(zip(items, trajectories, strict=True)):
        if item["question_id"] != trace["question_id"]:
            raise ValueError("Mismatched question IDs")
        answer, review = select_answer(item["question"], trace["final_answer"])
        chosen.append(answer)
        if review:
            indices.append(i)
    revised, calls = read_batch(backend, [items[i] for i in indices], [trajectories[i] for i in indices])
    for i, answer in zip(indices, revised, strict=True):
        chosen[i] = answer
    return chosen, calls

