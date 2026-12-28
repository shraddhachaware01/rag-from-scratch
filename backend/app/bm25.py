"""BM25 retrieval, from scratch (no ML libraries).

BM25 is the classic keyword-ranking function behind search engines. It
improves on plain TF-IDF in two ways that matter for chunk retrieval:

- term-frequency saturation: the 5th occurrence of a word in a chunk adds
  much less than the 1st (``k1`` controls how fast it saturates), so a
  chunk that repeats one query word cannot outrank a chunk matching
  several different query words;
- document-length normalisation: a match in a short chunk counts more
  than the same match buried in a long chunk (``b`` controls the strength).

Scores are unbounded (roughly, a sum of per-term IDF weights), unlike the
0-1 cosine scores of ``app.embeddings.TfidfIndex``. A refusal threshold
calibrated for TF-IDF therefore means nothing for BM25; the threshold
must be chosen on BM25's own scale, ideally on held-out questions.
"""
import math
from collections import Counter

from .embeddings import tokenize


class BM25Index:
    """Same ``fit(texts)`` / ``search(query, top_k)`` interface as
    ``TfidfIndex``, so it can be swapped into ``RagEngine`` unchanged."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, stem: bool = False) -> None:
        self.stem = stem
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0 and 1")
        self.k1, self.b = k1, b
        self.idf: dict[str, float] = {}
        self.term_freqs: list[Counter] = []
        self.doc_lengths: list[int] = []
        self.avg_length: float = 0.0

    def fit(self, texts: list[str]) -> None:
        docs = [tokenize(t, stem=self.stem) for t in texts]
        n = len(docs)
        df = Counter()
        for doc in docs:
            df.update(set(doc))
        # Robertson IDF with +1 inside the log so it stays positive even
        # for terms appearing in more than half the chunks.
        self.idf = {
            term: math.log(1.0 + (n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }
        self.term_freqs = [Counter(doc) for doc in docs]
        self.doc_lengths = [len(doc) for doc in docs]
        self.avg_length = (sum(self.doc_lengths) / n) if n else 0.0

    def search(self, query: str, top_k: int = 4) -> list[tuple[int, float]]:
        query_terms = set(tokenize(query, stem=self.stem))
        if not query_terms or not self.term_freqs:
            return []
        scores = []
        for i, freqs in enumerate(self.term_freqs):
            length_norm = 1.0 - self.b + self.b * (
                self.doc_lengths[i] / self.avg_length if self.avg_length else 1.0
            )
            score = 0.0
            for term in query_terms:
                freq = freqs.get(term, 0)
                if freq:
                    score += self.idf.get(term, 0.0) * (
                        freq * (self.k1 + 1.0)
                        / (freq + self.k1 * length_norm)
                    )
            if score > 0:
                scores.append((i, score))
        return sorted(scores, key=lambda x: x[1], reverse=True)[:top_k]
