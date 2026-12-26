"""Dense-vector retrieval, from scratch (no ML libraries).

Two indexes share the same interface as ``TfidfIndex`` in
``embeddings.py``: ``fit(texts)`` then ``search(query, top_k)`` returning
``(chunk_index, cosine_score)`` pairs, best first.

1. ``HashedDenseIndex`` -- fully offline and deterministic. Each text is
   turned into a fixed-size dense vector by signed feature hashing of
   word unigrams, word bigrams, and character 3-5-grams. IMPORTANT: this
   is NOT a semantic embedding model. It has no training and no notion of
   meaning; two texts score highly only when they share words or
   character fragments (so it gets some spelling/morphology robustness,
   e.g. "chunk" vs "chunks", but it cannot match synonyms the way a
   neural embedding model can). Its purpose here is to exercise the
   dense-vector retrieval path -- fixed dimension, dense cosine search --
   and to be benchmarked honestly against TF-IDF.

2. ``OpenAIEmbeddingIndex`` -- optional real semantic embeddings via the
   OpenAI embeddings API, used only when ``OPENAI_API_KEY`` is set. It is
   implemented with the standard library (``urllib``) so no extra
   dependency is added. This path has NOT been verified against the live
   API (no key was available when it was written); the unit tests cover
   it with an injected fake embedding function. Treat it as untested
   until it is run once with a real key.
"""
import hashlib
import json
import math
import os
import urllib.request
from collections import Counter

from .embeddings import tokenize

# Feature-type weights: exact words matter most, bigrams add phrase
# signal, character n-grams are a weaker spelling/morphology signal.
_WORD_WEIGHT = 1.0
_BIGRAM_WEIGHT = 0.7
_CHAR_WEIGHT = 0.35


def _features(text: str) -> Counter:
    """Weighted feature counts for one text (words, bigrams, char grams)."""
    tokens = tokenize(text)
    counts: Counter = Counter()
    for token in tokens:
        counts[("w", token)] += _WORD_WEIGHT
        padded = f"<{token}>"
        for n in (3, 4, 5):
            for i in range(len(padded) - n + 1):
                counts[("c", padded[i:i + n])] += _CHAR_WEIGHT
    for first, second in zip(tokens, tokens[1:]):
        counts[("b", f"{first} {second}")] += _BIGRAM_WEIGHT
    return counts


def _bucket(feature: tuple[str, str], dim: int) -> tuple[int, float]:
    """Deterministic signed hashing: (bucket index, +1/-1 sign).

    Uses SHA-256 rather than Python's built-in ``hash()`` because the
    latter is randomised per process for strings, which would make
    vectors irreproducible between runs. The sign makes hash collisions
    cancel out on average instead of always inflating similarity.
    """
    digest = hashlib.sha256(f"{feature[0]}:{feature[1]}".encode("utf-8")).digest()
    index = int.from_bytes(digest[:8], "big") % dim
    sign = 1.0 if digest[8] % 2 == 0 else -1.0
    return index, sign


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


def _cosine_search(vectors: list[list[float]], query: list[float],
                   top_k: int) -> list[tuple[int, float]]:
    """Cosine search over L2-normalised dense vectors (dot product)."""
    if not any(query):
        return []
    scores = []
    for i, vector in enumerate(vectors):
        score = sum(q * v for q, v in zip(query, vector))
        if score > 0:
            scores.append((i, score))
    return sorted(scores, key=lambda x: x[1], reverse=True)[:top_k]


class HashedDenseIndex:
    """Offline deterministic dense index (hashed n-grams, NOT semantic)."""

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.vectors: list[list[float]] = []

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for feature, weight in _features(text).items():
            index, sign = _bucket(feature, self.dim)
            # Sublinear term frequency: repeated features count for
            # more, but with diminishing returns.
            vector[index] += sign * weight * (1.0 + math.log1p(weight))
        return _normalize(vector)

    def fit(self, texts: list[str]) -> None:
        self.vectors = [self.embed(text) for text in texts]

    def search(self, query: str, top_k: int = 4) -> list[tuple[int, float]]:
        return _cosine_search(self.vectors, self.embed(query), top_k)


class OpenAIEmbeddingIndex:
    """Dense index backed by the OpenAI embeddings API (optional).

    Requires ``OPENAI_API_KEY`` (model from ``OPENAI_EMBEDDING_MODEL``,
    default ``text-embedding-3-small``). Embeddings are cached by exact
    text so re-fitting after adding one document does not re-embed (or
    re-bill) chunks that are already indexed. ``embed_fn`` can be
    injected for offline tests; when given, no API key is needed.

    Unverified against the live API: written and unit-tested with a fake
    ``embed_fn`` only, because no API key was available.
    """

    API_URL = "https://api.openai.com/v1/embeddings"
    DEFAULT_MODEL = "text-embedding-3-small"

    def __init__(self, api_key: str | None = None, model: str | None = None,
                 embed_fn=None) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.model = model or os.environ.get(
            "OPENAI_EMBEDDING_MODEL", self.DEFAULT_MODEL)
        self._embed_fn = embed_fn
        self._cache: dict[str, list[float]] = {}
        self.vectors: list[list[float]] = []

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        if self._embed_fn is not None:
            return [list(v) for v in self._embed_fn(texts)]
        if not self.api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set; the OpenAI embedding path is "
                "optional and needs a key. Use HashedDenseIndex or "
                "TfidfIndex for the offline path.")
        request = urllib.request.Request(
            self.API_URL,
            data=json.dumps({"model": self.model, "input": texts}).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
        # The API may return items out of order; each carries its index.
        items = sorted(payload["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in items]

    def embed(self, text: str) -> list[float]:
        if text not in self._cache:
            self._cache[text] = _normalize(self._embed_batch([text])[0])
        return self._cache[text]

    def fit(self, texts: list[str]) -> None:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            for text, vector in zip(missing, self._embed_batch(missing)):
                self._cache[text] = _normalize(vector)
        self.vectors = [self._cache[text] for text in texts]

    def search(self, query: str, top_k: int = 4) -> list[tuple[int, float]]:
        return _cosine_search(self.vectors, self.embed(query), top_k)
