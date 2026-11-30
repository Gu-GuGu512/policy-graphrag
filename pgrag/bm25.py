import math
from collections import Counter

from .text import tokens


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.doc_tokens = [Counter(tokens(d)) for d in docs]
        self.doc_len = [sum(c.values()) for c in self.doc_tokens]
        self.avg_len = (sum(self.doc_len) / len(docs)) if docs else 0.0
        n = len(docs)
        df: Counter = Counter()
        for counter in self.doc_tokens:
            df.update(counter.keys())
        self.idf = {
            term: math.log(1 + (n - d + 0.5) / (d + 0.5)) for term, d in df.items()
        }

    def score(self, query: str, idx: int) -> float:
        q_terms = tokens(query)
        counter = self.doc_tokens[idx]
        dl = self.doc_len[idx] or 1
        total = 0.0
        for term in q_terms:
            tf = counter.get(term, 0)
            if not tf:
                continue
            idf = self.idf.get(term, 0.0)
            total += idf * tf * (self.k1 + 1) / (
                tf + self.k1 * (1 - self.b + self.b * dl / (self.avg_len or 1))
            )
        return total

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scored = [(i, self.score(query, i)) for i in range(len(self.docs))]
        scored = [item for item in scored if item[1] > 0]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:k]
