"""Verify a ReAct draft against retrieved evidence plus one supplementary BM25 search."""
from .evidence_reader import READER_PROMPT, reader_messages
from .retriever import BM25


def coverage_batch(backend, items, traces):
    prompts = []
    supplements = []
    for item,trace in zip(items,traces,strict=True):
        if item["question_id"] != trace["question_id"]:
            raise ValueError("Mismatched question IDs")
        question = item["question"]
        docs = item["context_paragraphs"]
        observed = reader_messages(question,trace["conversation"],docs)
        text = observed[1]["content"].rsplit("\n\nQuestion: ",1)[0] if observed else ""
        seen = {title for title,_ in docs if any(line.startswith(f"[{title}] ") for line in text.splitlines())}
        unseen = [(title,para) for title,para in docs if title not in seen]
        ranking = BM25([f"{t} {t} {p}" for t,p in unseen]).score(question)
        chosen = sorted(range(len(unseen)),key=ranking.__getitem__,reverse=True)[:3]
        supplements.append([unseen[i][0] for i in chosen])
        passages = "\n\n".join(f"[{unseen[i][0]}] {unseen[i][1]}" for i in chosen)
        draft = trace["final_answer"] or "(none)"
        prompts.append([{"role":"system","content":READER_PROMPT},
                        {"role":"user","content":f"{text}\n\n{passages}\n\nQuestion: {question}\nUnverified draft: {draft}\nCheck the draft against the passages, correct it if needed, and give the answer alone."}])
    replies = backend.generate_batch(prompts,temperature=0.,max_new_tokens=64)
    return [reply.strip() or t["final_answer"] for reply,t in zip(replies,traces,strict=True)], supplements

