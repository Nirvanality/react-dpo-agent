"""Multi-hop passage selection. The selector sees only titles, question and opened text."""
import hashlib
import re

from .retriever import BM25

SELECT = """Choose the next action for a multi-hop question. OPEN a numbered passage whose evidence you still need. When the opened passages jointly support the answer, STOP. Use only a single line, exactly OPEN <number> or STOP. Do not repeat a passage."""
ANSWER = """Use the passages to answer the question. Return just the short answer span, including units or full names if asked. For yes/no questions answer just yes or no. Omit explanations."""


def document(row):
    docs = [(t, " ".join(s.strip() for s in sentences)) for t,sentences in row["context"]]
    # Break any correlation between presentation order and annotated document position.
    docs.sort(key=lambda d:hashlib.sha256((row["_id"]+"\0"+d[0]).encode()).digest())
    return {"id":row["_id"],"question":row["question"],"docs":docs}


def ranking(item):
    docs = item["docs"]
    scores = BM25([f"{t} {t} {p}" for t,p in docs]).score(item["question"])
    return sorted(range(len(docs)), key=scores.__getitem__, reverse=True)


def evidence(item, opened):
    return "\n\n".join(f"[{item['docs'][i][0]}] {item['docs'][i][1][:1400]}" for i in opened)


def state(item, opened):
    titles = "\n".join(f"{i+1}. {t}" for i,(t,_) in enumerate(item["docs"]))
    seen = ", ".join(str(i+1) for i in opened) or "none"
    return [{"role":"system","content":SELECT},
            {"role":"user","content":f"Question: {item['question']}\nPassage titles:\n{titles}\nOpened IDs: {seen}\nEvidence:\n{evidence(item,opened)}\nNext action:"}]


def read_prompt(item, opened):
    return [{"role":"system","content":ANSWER},
            {"role":"user","content":f"Passages:\n{evidence(item,opened)}\n\nQuestion: {item['question']}\nShort answer:"}]


def parse(reply, n):
    line = reply.strip()
    if line.upper() == "STOP":
        return "stop", None
    match = re.fullmatch(r"OPEN\s+(\d+)",line,re.I)
    if match and 1 <= int(match[1]) <= n:
        return "open", int(match[1])-1
    return "invalid", None


def select_batch(backend, items, limit=4):
    traces=[dict(opened=[],actions=[],end="budget") for _ in items]
    active=list(range(len(items)))
    for _ in range(limit):
        if not active:
            break
        prompts=[state(items[i],traces[i]["opened"]) for i in active]
        replies=backend.generate_batch(prompts,temperature=0.,max_new_tokens=12)
        pending=[]
        for i,reply in zip(active,replies,strict=True):
            t=traces[i]
            kind,idx=parse(reply,len(items[i]["docs"]))
            t["actions"].append(reply.strip())
            if kind=="open" and idx not in t["opened"]:
                t["opened"].append(idx)
                pending.append(i)
            else:
                t["end"]="repeated" if kind=="open" else kind
        active=pending
    return traces


def support_titles(row):
    facts=row["supporting_facts"]
    return set(facts["title"] if isinstance(facts,dict) else (t for t,_ in facts))


def teacher_states(row):
    """Produce three distinct, executable choices at fixed pre-action states (training/probing only)."""
    item=document(row)
    gold=support_titles(row)
    order=ranking(item)
    support=[i for i in order if item["docs"][i][0] in gold]
    other=[i for i in order if item["docs"][i][0] not in gold]
    if len(support)!=2 or not other:
        return []
    a,b=support
    choices=[("start",[],f"OPEN {a+1}",f"OPEN {other[0]+1}"),
             ("bridge",[a],f"OPEN {b+1}","STOP"),
             ("finish",[a,b],"STOP",f"OPEN {other[0]+1}")]
    return [dict(question_id=item["id"],stage=stage,prompt=state(item,opened),
                 chosen=[{"role":"assistant","content":positive}],
                 rejected=[{"role":"assistant","content":negative}])
            for stage,opened,positive,negative in choices]

