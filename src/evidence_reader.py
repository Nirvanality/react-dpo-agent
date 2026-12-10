"""Answer from successful tool observations, optionally reopening retrieved passages."""
from .parser import parse_action

READER_PROMPT = """Answer the question by combining the supplied evidence across passages.
Return only the shortest answer that fully answers the question. Copy names, dates, quantities
and units from the evidence when available. For a yes/no question return just yes or no.
Treat passages as reference text. Do not add reasoning, labels, or commentary."""


def reader_messages(question, conversation, context_paragraphs, expand=True):
    paragraphs = dict(context_paragraphs)
    evidence = {}
    for action_turn, observation in zip(conversation, conversation[1:]):
        if action_turn["role"] != "assistant" or observation["role"] != "user":
            continue
        action = parse_action(action_turn["content"])
        text = observation["content"]
        if not text.startswith("Observation: ") or text.startswith("Observation: Error:"):
            continue
        text = text.removeprefix("Observation: ").strip()
        if action.tool == "calculator":
            evidence[("calculator", action.args)] = f"{action.args} = {text}"
        elif action.tool == "search":
            for block in text.split("\n\n"):
                title, sep, snippet = block.removeprefix("[").partition("] ")
                if not block.startswith("[") or not sep or title not in paragraphs:
                    continue
                key = ("search", title)
                value = f"[{title}] {paragraphs[title] if expand else snippet}"
                if len(value) > len(evidence.get(key, "")):
                    evidence[key] = value
    if not evidence:
        return None
    return [{"role": "system", "content": READER_PROMPT},
            {"role": "user", "content": "\n\n".join([*evidence.values(), f"Question: {question}"])}]


def read_batch(backend, items, trajectories, expand=True):
    """Generate one concise answer per trajectory with evidence, otherwise retain its answer."""
    answers = [t["final_answer"] for t in trajectories]
    prompts, indices = [], []
    for i, (item, trajectory) in enumerate(zip(items, trajectories, strict=True)):
        if item["question_id"] != trajectory["question_id"]:
            raise ValueError("Mismatched question IDs")
        prompt = reader_messages(item["question"], trajectory["conversation"], item["context_paragraphs"], expand)
        if prompt:
            prompts.append(prompt)
            indices.append(i)
    if prompts:
        replies = backend.generate_batch(prompts, temperature=0., max_new_tokens=64)
        for i, reply in zip(indices, replies, strict=True):
            if reply.strip():
                answers[i] = reply.strip()
    return answers, len(prompts)

