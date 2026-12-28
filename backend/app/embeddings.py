"""TF-IDF embeddings and cosine similarity, from scratch (no ML libraries).

Each chunk becomes a sparse vector over the vocabulary. Rare, informative
words get higher weight (IDF); common words get lower weight.
"""
import math
import re
from collections import Counter

from .stemming import stem as _stem

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was", "were",
    "it", "its", "this", "that", "for", "on", "with", "as", "by", "at", "from",
    "be", "can", "what", "how", "why", "when", "which", "who", "do", "does",
}


def tokenize(text: str, stem: bool = False) -> list[str]:
    tokens = [t for t in re.findall(r"[a-z0-9]+", text.lower())
              if t not in STOPWORDS and len(t) > 1]
    # Stemming is opt-in so default scores stay comparable with earlier
    # measurements; the stemmed variant is benchmarked separately.
    return [_stem(t) for t in tokens] if stem else tokens


class TfidfIndex:
    def __init__(self, stem: bool = False) -> None:
        self.stem = stem
        self.idf: dict[str, float] = {}
        self.vectors: list[dict[str, float]] = []

    def fit(self, texts: list[str]) -> None:
        docs = [tokenize(t, stem=self.stem) for t in texts]
        n = len(docs)
        df = Counter()
        for doc in docs:
            df.update(set(doc))
        self.idf = {term: math.log((n + 1) / (count + 1)) + 1.0 for term, count in df.items()}
        self.vectors = [self._vectorize(doc) for doc in docs]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vec = {term: (count / len(tokens)) * self.idf.get(term, 0.0) for term, count in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {term: v / norm for term, v in vec.items()}

    def search(self, query: str, top_k: int = 4) -> list[tuple[int, float]]:
        q = self._vectorize(tokenize(query, stem=self.stem))
        if not q:
            return []
        scores = []
        for i, vec in enumerate(self.vectors):
            score = sum(weight * vec.get(term, 0.0) for term, weight in q.items())
            if score > 0:
                scores.append((i, score))
        return sorted(scores, key=lambda x: x[1], reverse=True)[:top_k]
