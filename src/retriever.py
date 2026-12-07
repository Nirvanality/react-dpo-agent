"""针对单题 HotpotQA distractor 段落的极简 BM25 检索器（无第三方依赖）。"""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25:
    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75):
        self.corpus = corpus
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in corpus]
        self.n = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / max(1, self.n)
        self.df: Counter = Counter()
        for d in self.docs:
            for t in set(d):
                self.df[t] += 1
        self.idf = {
            t: math.log((self.n - df + 0.5) / (df + 0.5) + 1.0)
            for t, df in self.df.items()
        }

    def score(self, query: str) -> list[float]:
        q = tokenize(query)
        scores: list[float] = []
        for i, d in enumerate(self.docs):
            tf = Counter(d)
            dl = len(d)
            s = 0.0
            for t in q:
                if t in self.idf:
                    f = tf.get(t, 0)
                    s += self.idf[t] * (f * (self.k1 + 1)) / (
                        f + self.k1 * (1 - self.b + self.b * dl / max(1, self.avgdl))
                    )
            scores.append(s)
        return scores


class HotpotRetriever:
    """对一题的 10 个段落建索引并检索，返回拼接文本。"""

    def __init__(
        self,
        context_paragraphs: list[tuple[str, str]],
        top_k: int = 3,
        max_chars: int = 1500,
    ):
        """
        context_paragraphs: [(title, text), ...]（HotpotQA distractor 每题 10 个）
        """
        self.paragraphs = context_paragraphs
        self.titles = [t for t, _ in context_paragraphs]
        self.texts = [txt for _, txt in context_paragraphs]
        self.top_k = top_k
        self.max_chars = max_chars
        self.bm25 = BM25([f"{t} {txt}" for t, txt in context_paragraphs])

    def search(self, query: str) -> str:
        scores = self.bm25.score(query)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        # 优先有分数的段落；若无命中，退化为得分最高的 1 段，保证 Observation 非空
        ranked = [i for i in ranked if scores[i] > 0][: self.top_k]
        if not ranked:
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:1]

        parts: list[str] = []
        budget = self.max_chars
        for i in ranked:
            if budget <= 0:
                break
            piece = f"[{self.titles[i]}] {self.texts[i][:budget]}"
            parts.append(piece)
            budget -= len(piece)
        return "\n\n".join(parts)
