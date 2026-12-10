"""Answer a new question with ReAct and an optional evidence review."""
import argparse
import json
from pathlib import Path

from src.agent import ReActAgent
from src.answer_policy import answer_batch
from src.backend import build_backend
from src.course_study import rollout_batch
from src.coverage_reader import coverage_batch
from src.utils import read_json


def answer(payload, course, model, mode):
    cfg = read_json(course/"protocol.json")["config"]
    cfg["model"]["name"] = str(model.resolve())
    backend = build_backend(cfg, str(course/"adapters"/"beta_0.1"))
    item = dict(question_id="input", question=payload["question"], gold_answer="",
                context_paragraphs=[(title, text if isinstance(text,str) else " ".join(text))
                                    for title,text in payload["context"]])
    traces = rollout_batch(ReActAgent(backend,cfg), [item], 0.)
    original = traces[0]["final_answer"]
    titles = []
    if mode == "coverage":
        answers, extra = coverage_batch(backend, [item], traces)
        titles = extra[0]
        calls = 1
    else:
        answers, calls = answer_batch(backend, [item], traces)
    return dict(answer=answers[0], react_answer=original,
                react_tool_calls=traces[0]["num_tool_calls"], reader_calls=calls,
                extra_searches=int(bool(titles)), extra_titles=titles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path,help="JSON containing question and context (title/text pairs)")
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--mode",choices=["selective","coverage"],required=True)
    parser.add_argument("--course",type=Path,default=Path("experiments/course"))
    args = parser.parse_args()
    print(json.dumps(answer(read_json(args.input),args.course,args.model,args.mode),ensure_ascii=False))

