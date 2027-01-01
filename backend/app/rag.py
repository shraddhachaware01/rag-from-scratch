"""Retrieval + grounded answering.

The answer is extractive by design for the MVP: it composes the most relevant
sentences from retrieved chunks and cites them. An LLM generator can be
plugged in later behind the same interface, using the retrieved chunks as
context. If retrieval confidence is low, it refuses instead of guessing.
"""
import re
import uuid

from .chunking import Chunk, chunk_text
from .embeddings import TfidfIndex, tokenize

REFUSAL = "I don't know based on the documents provided."


class RagEngine:
    def __init__(self, chunk_size: int = 180, overlap: int = 40, min_score: float = 0.08,
                 index=None, min_matched_terms: int = 2) -> None:
        """``index`` is any retriever with ``fit(texts)``/``search(query, top_k)``
        (TfidfIndex by default; see app.dense for dense alternatives).
        ``min_score`` is the refusal threshold and must be chosen per
        retriever, because score scales differ between retrievers.
        ``min_matched_terms`` is the adopted matched-term refusal rule:
        the top chunk must share at least this many distinct content
        terms with the question. Chosen on the dev set (31 Dec 2026),
        frozen, then judged once on the locked set (1 Jan 2027):
        correct refusals 6/15 -> 11/15, answerable passed 15/15 both
        ways, so it was adopted. See evals/LOCKED_TEST.md. Set to 0 to
        reproduce the old threshold-only behaviour in benchmarks."""
        self.chunk_size, self.overlap, self.min_score = chunk_size, overlap, min_score
        self.min_matched_terms = min_matched_terms
        self.chunks: list[Chunk] = []
        self.documents: dict[str, str] = {}
        self.index = index if index is not None else TfidfIndex()

    def add_document(self, title: str, text: str) -> str:
        doc_id = uuid.uuid4().hex[:8]
        self.documents[doc_id] = title
        self.chunks.extend(chunk_text(doc_id, title, text, self.chunk_size, self.overlap))
        self.index.fit([c.text for c in self.chunks])
        return doc_id

    def ask(self, question: str, top_k: int = 4) -> dict:
        if not self.chunks:
            return {"answer": REFUSAL, "sources": [],
                    "refusal_reason": "No documents have been added yet."}
        hits = [(self.chunks[i], score) for i, score in self.index.search(question, top_k)]
        hits = [(c, s) for c, s in hits if s >= self.min_score]
        if not hits:
            return {"answer": REFUSAL, "sources": [],
                    "refusal_reason": "No chunk matched the question strongly "
                                      "enough (below the score threshold)."}
        matched = sorted(set(tokenize(question)) & set(tokenize(hits[0][0].text)))
        # A one-content-word question ("What is a closure?") can only
        # ever match one term, so it requires that one term, not two.
        required = min(self.min_matched_terms, len(set(tokenize(question))))
        if len(matched) < required:
            return {"answer": REFUSAL, "sources": [],
                    "refusal_reason": "The best chunk matched only "
                                      f"{len(matched)} word(s) from the question "
                                      f"({', '.join(matched) or 'none'}); at least "
                                      f"{required} matching words are "
                                      "required before answering."}
        query_terms = set(tokenize(question))
        sentences = []
        for chunk, _score in hits:
            for sentence in re.split(r"(?<=[.!?])\s+", chunk.text):
                overlap = len(query_terms & set(tokenize(sentence)))
                if overlap:
                    sentences.append((overlap, sentence.strip()))
        sentences.sort(key=lambda x: x[0], reverse=True)
        picked, seen = [], set()
        for _overlap, sentence in sentences:
            if sentence not in seen:
                picked.append(sentence)
                seen.add(sentence)
            if len(picked) == 3:
                break
        answer = " ".join(picked) if picked else hits[0][0].text
        sources = [
            {"title": c.title, "chunk_index": c.index, "score": round(s, 4),
             "text": c.text,
             "matched_terms": sorted(set(tokenize(question)) & set(tokenize(c.text)))}
            for c, s in hits
        ]
        return {"answer": answer, "sources": sources, "refusal_reason": None}
