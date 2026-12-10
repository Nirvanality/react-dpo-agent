"""Complete short evidence sets and read them using a brief evidence statement before the answer."""
import re

from .passage_policy import evidence,ranking

VERIFY = """Answer the multi-hop question from the supplied Wikipedia passages. First write Evidence: followed by one short factual clause for each useful passage. Then write Answer: on a new line with just the entity, value, or phrase requested. For a yes/no question give just yes or no on the Answer line. Preserve names, units, and specificity supported by the text."""


def complete(item,opened):
    picked=list(opened)
    ranked=ranking(item)
    while len(picked)<min(2,len(ranked)):
        context=evidence(item,picked).casefold()
        remaining=[i for i in ranked if i not in picked]
        # A title mentioned in retrieved evidence can identify the second hop.
        linked=[i for i in remaining if re.search(r"(?<!\w)"+re.escape(item["docs"][i][0].casefold())+r"(?!\w)",context)]
        picked.append((linked or remaining)[0])
    return picked


def verify_batch(model,items,indices):
    prompts=[[{"role":"system","content":VERIFY},
              {"role":"user","content":f"Question: {x['question']}\n\nPassages:\n{evidence(x,ids)}\n\nQuestion: {x['question']}"}]
             for x,ids in zip(items,indices,strict=True)]
    replies=model.generate_batch(prompts,temperature=0.,max_new_tokens=144)
    answers=[]
    for reply in replies:
        lines=re.findall(r"(?im)^\s*(?:\*{0,2})(?:final\s+)?answer\s*:(?:\*{0,2})\s*([^\n]+)",reply)
        answers.append(lines[-1].strip() if lines else reply.strip())
    return answers,replies

