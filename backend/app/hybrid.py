"""Hybrid retrieval via reciprocal rank fusion (RRF), from scratch.

TF-IDF cosine scores (0-1) and BM25 scores (unbounded) live on different
scales, so adding or averaging them directly would let whichever scale is
bigger dominate. RRF sidesteps the scales entirely: it throws the scores
away and keeps only each retriever's *ranking*. A chunk at rank ``r``
(1-based) in one list contributes ``weight / (k + r)``; contributions from
both lists are summed. A chunk both retrievers rank highly therefore beats
a chunk only one of them likes, and no score normalisation is needed.
``k=60`` is the value from the original RRF paper (Cormack et al., 2009);
it damps the difference between adjacent top ranks so agreement between
the lists matters more than one list's exact ordering.

Honest cost, measured in ``evals/compare_retrievers.py``: because RRF keeps
only ranks, it discards *how strong* a match was. A question matching one
stray word still has a rank-1 chunk in both lists, scoring the same
``2 / (k + 1)`` as a question matching many words strongly. An RRF score
therefore cannot drive the refusal threshold the way a cosine or BM25
score can -- refusal needs separate evidence (for example a minimum
matched-term rule, or a threshold on one underlying retriever's score),
calibrated on held-out questions. Hybrid is opt-in; TF-IDF stays default.
"""
from .bm25 import BM25Index
from .embeddings import TfidfIndex

DEFAULT_K = 60


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = DEFAULT_K,
                           weights: list[float] | None = None
                           ) -> list[tuple[int, float]]:
    """Fuse ranked id lists into one ranking by summed ``weight/(k+rank)``.

    ``rankings`` holds chunk ids best-first, one list per retriever.
    Ties break by chunk id so results are deterministic.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")
    if any(w < 0 for w in weights):
        raise ValueError("weights must not be negative")
    scores: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights):
        seen: set[int] = set()
        for rank, chunk_id in enumerate(ranking, start=1):
            if chunk_id in seen:
                continue  # a retriever listing a chunk twice counts once
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridIndex:
    """TF-IDF + BM25 fused with RRF. Same ``fit``/``search`` interface as
    ``TfidfIndex``/``BM25Index``, so it swaps into ``RagEngine`` unchanged.

    ``stem=True`` stems both underlying indexes (the stemming change stays
    a separate, opt-in variable). ``candidate_k`` is how deep each
    retriever's ranking is fused; chunks neither retriever ranks that deep
    cannot appear. Scores are RRF scores (max ``2/(k+1)`` with equal
    weights), *not* match strengths -- see the module docstring before
    using them as a refusal threshold.
    """

    def __init__(self, k: int = DEFAULT_K, stem: bool = False,
                 weights: tuple[float, float] = (1.0, 1.0),
                 candidate_k: int = 50) -> None:
        if k <= 0:
            raise ValueError("k must be positive")
        if len(weights) != 2 or any(w < 0 for w in weights):
            raise ValueError("weights must be two non-negative numbers")
        if candidate_k <= 0:
            raise ValueError("candidate_k must be positive")
        self.k, self.stem = k, stem
        self.weights = list(weights)
        self.candidate_k = candidate_k
        self.tfidf = TfidfIndex(stem=stem)
        self.bm25 = BM25Index(stem=stem)
        self._fitted = False

    def fit(self, texts: list[str]) -> None:
        self.tfidf.fit(texts)
        self.bm25.fit(texts)
        self._fitted = True

    def search(self, query: str, top_k: int = 4) -> list[tuple[int, float]]:
        if not self._fitted or top_k <= 0:
            return []
        depth = max(top_k, self.candidate_k)
        rankings = [
            [chunk_id for chunk_id, _score in self.tfidf.search(query, depth)],
            [chunk_id for chunk_id, _score in self.bm25.search(query, depth)],
        ]
        if not any(rankings):
            return []
        return reciprocal_rank_fusion(rankings, k=self.k,
                                      weights=self.weights)[:top_k]
