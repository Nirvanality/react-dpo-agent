"""Audit every prior strict-EM failure with complete titles against the reader-visible evidence."""
from collections import Counter

from scripts.refine_evidence import DATA, OPT, OUT, sentences
from src.passage_policy import document
from src.utils import exact_match, read_json, read_jsonl, write_json, write_jsonl

# Single-reviewer retrospective annotations; no label or EM changes.
NOTES = """
5a89cc99 reasoning|选了展览年份，没有取 Modernism 的时代范围。
5ac41544 wording|Essie Davis 是参考全名中给出的常用名，回答指向同一人。
5a75da6d specificity|引用含 1st World Outgames，最终答案漏了届次。
5abc25b6 reasoning|每支乐队各举了一张专辑，未完成原班成员时期专辑数比较。
5ac45b23 reasoning|把两次奥斯卡提名错归为艾美奖提名。
5a7a9655 wording|两种答案指向同一演员。生成的论据不能单独证明出演数量。
5ab21231 reasoning|论据已说明是博物馆，最终却复述了建筑名称。
5ac13d5c wording|Shirley Temple 与 Shirley Temple Black 在支撑材料中指向同一人。
5addcfd6 wording|回答公司名称，参考串额外包含 contract with。
5a80fb97 ambiguous|题干问传记书名，参考给作者，模型给出了文中书名。
5a7716ee wording|证据写出全名与昵称，答案采用常用姓名。
5a8e3e9b wording|问题已指定 county，答案省略 County。
5a89fc66 ambiguous|资料列出两家园区，模型生成两个 Answer 行，解析器保留末行。
5a8ed306 wording|材料明确说明 Atlético Madrid 是俱乐部常用名。
5a79caad wording|Matt Kemp 与 Matthew Ryan Kemp 在此处指向同一球员。
5a825da0 wording|题干问风格，回答为 Art Deco，参考还给出建筑类别。
5ab5cd0d incomplete|生成证据正确写出内华达州，最终答案仅为 The。
5a86204d wording|答案给出 Exeter College 并附加 Oxford 地点限定。
5a7b89a3 wording|数字相同，答案省略了问题中已指定的 copies。
5ab4ec27 wording|答案少了公司后缀 Inc.。
5abe5458 wording|中间名采用首字母，指向同一位总统。
5ae2a9c6 specificity|答案用品牌短名，未给出参考要求的控股公司全名。
5ab3a83d reasoning|证据区分了播客与网站，但最终回答选了播客。
5a84f519 wording|答案在大使职位后附加了驻在国。
5ab29426 reasoning|把交易方向颠倒，和支撑句中的目的球队矛盾。
5a714058 wording|论据给出 Polk County，回答省略 County。
5ae4581e wording|答案加上 District，选择的是题目中的同一地点。
5ae72e5d specificity|给出两个职业位置，缺少足以判定该赛事具体位置的区分。
5ae7ef62 wording|答案为市郊名，参考串还含州名。
5a7c02c4 ambiguous|模型给出职业生涯起点；参考用歌剧首演剧院，支撑句没有直接证明她在那里扮演该角色。
5a8bf6cf wording|问题已给出剧名，回答季序号，参考还含剧名和 season。
5ae15e12 wording|答案是完整案名，参考仅保留了第一方名称；生成的两案票数解释另有问题。
5ac55ea5 wording|答案省略作曲家中间名。
5a765182 ambiguous|模型比较五所本科学院与六所学校；参考比较口径欠明确，跨层级计数会改变结论。
"""


def facts(row):
    f=row["supporting_facts"]
    return list(zip(f["title"],f["sent_id"],strict=True)) if isinstance(f,dict) else [tuple(v) for v in f]


def run():
    notes={s.split(maxsplit=1)[0]:s.split(maxsplit=1)[1].split("|",1) for s in NOTES.strip().splitlines()}
    raw={r["_id"]:r for r in read_json(DATA)}
    audit=[]
    for r in read_jsonl(OPT/"dpo.jsonl"):
        t=r["modes"]["prm"]
        if exact_match(r["gold"],t["answer"]) or not set(r["support"])<={r["titles"][k] for k in t["opened"]}:
            continue
        source=raw[r["id"]]
        visible=sentences(source,document(source),t["opened"])
        spans={(a,b):(s,whole) for a,b,s,whole in visible.values()}
        support=[dict(title=a,index=b,raw=dict(source["context"])[a][b],visible=spans.get((a,b),("",False))[0],
                      complete=spans.get((a,b),("",False))[1]) for a,b in facts(source)]
        label,note=notes[r["id"][:8]]
        audit.append(dict(id=r["id"],question=r["question"],gold=r["gold"],answer=t["answer"],verification=t["verification"],
                          support=support,all_sentences_visible=all(s["complete"] for s in support),label=label,review=note))
    assert len(audit)==len(notes)==34
    write_jsonl(OUT/"error_audit.jsonl",audit)
    write_json(OUT/"error_audit_summary.json",dict(n=len(audit),labels=dict(Counter(r["label"] for r in audit)),
               all_sentences_visible=sum(r["all_sentences_visible"] for r in audit),
               review="single retrospective reviewer; wording is not a new accuracy metric"))
    return audit


if __name__=="__main__":
    run()
