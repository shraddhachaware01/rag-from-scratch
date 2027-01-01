"""Measure a minimum matched-term refusal rule on the 60-question dev set.

The failure investigation (``evals/failure_analysis.py``) showed that
half of the refusal failures matched exactly one stray term in the top
chunk, yet still cleared the TF-IDF cosine threshold of 0.08: cosine
normalisation throws away *how many* distinct query terms matched.
This script measures the obvious candidate fix as separate evidence:

    answer only if the top chunk's TF-IDF score clears the current
    threshold AND it matches at least N distinct query terms.

"Query terms" are the content terms ``app.embeddings.tokenize``
produces: lowercased alphanumeric tokens with the stopword list removed
and one-character tokens dropped. A term repeated in the question or
the chunk counts once. Note this is a lexical count, not a semantic
one: words missing from the stopword list (``will``, ``most``,
``long``) still count as terms, which is exactly why they show up as
single-term matches below.

The rule is measured for N = 1, 2, 3 against the threshold-only
baseline, on ``evals/questions.json`` only. It is **not adopted**:
nothing here changes ``RagEngine`` or its default behaviour, and
picking N because it wins on this same dev set would be overfitting.
``evals/fresh_questions.json`` is deliberately not read at all, so it
stays available as held-out evidence for a later calibration decision.

Run from the repository root:

    python3 evals/refusal_evidence.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "evals"))

from app.embeddings import tokenize  # noqa: E402
from app.rag import REFUSAL  # noqa: E402
from run_evals import build_engine, score_question  # noqa: E402


def matched_terms(question: str, chunk_text: str) -> set[str]:
    """Distinct content terms shared by the question and one chunk.

    Both sides go through the same ``tokenize`` the retriever uses, so
    stopwords and one-character tokens never count, and repeats on
    either side count once (set intersection).
    """
    return set(tokenize(question)) & set(tokenize(chunk_text))


def matched_term_count(question: str, chunk_text: str) -> int:
    return len(matched_terms(question, chunk_text))


def refused_by_rule(matched_count: int, min_matched: int) -> bool:
    """True when the matched-term rule alone would force a refusal.

    ``min_matched`` of 0 or 1 can never refuse a question the TF-IDF
    threshold already let through, because a positive cosine score
    requires at least one matched term.
    """
    if min_matched < 0:
        raise ValueError("min_matched must be >= 0")
    return matched_count < min_matched


def top_chunk_evidence(engine, question: str) -> dict:
    """Top retrieved chunk, its score, and its matched-term evidence."""
    hits = engine.index.search(question, top_k=1)
    if not hits:
        return {"top_source": None, "top_score": None,
                "matched_terms": [], "matched_count": 0,
                "query_term_count": len(set(tokenize(question)))}
    chunk, score = engine.chunks[hits[0][0]], hits[0][1]
    matched = matched_terms(question, chunk.text)
    return {"top_source": chunk.title, "top_score": round(score, 4),
            "matched_terms": sorted(matched),
            "matched_count": len(matched),
            "query_term_count": len(set(tokenize(question)))}


def evaluate(engine, questions: list[dict], min_matched: int) -> dict:
    """Score the dev set with threshold + matched-term rule combined.

    The engine is asked exactly as in production (so its TF-IDF
    threshold applies first); the rule can only turn an answer into a
    refusal, never the reverse. The engine itself is not modified.
    """
    if min_matched < 0:
        raise ValueError("min_matched must be >= 0")
    rows = []
    for question in questions:
        evidence = top_chunk_evidence(engine, question["question"])
        result = engine.ask(question["question"])
        forced_refusal = (
            result["answer"] != REFUSAL
            and refused_by_rule(evidence["matched_count"], min_matched)
        )
        if forced_refusal:
            result = {"answer": REFUSAL, "sources": []}
        rows.append({
            "question": question["question"],
            "kind": question.get("kind", "unknown"),
            "expected_source": question["expected_source"],
            "forced_refusal": forced_refusal,
            # Evidence last: its top_source/top_score describe the top
            # retrieved chunk even when the rule forced a refusal,
            # where score_question reports None for "no answer given".
            **score_question(question, result),
            **evidence,
        })
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    summary = {
        "min_matched": min_matched,
        "questions": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "answerable_passed": sum(r["passed"] for r in answerable),
        "answerable": len(answerable),
        "refused": sum(r["passed"] for r in unanswerable),
        "unanswerable": len(unanswerable),
        "by_kind": {
            kind: {"passed": sum(r["passed"] for r in rows if r["kind"] == kind),
                   "total": sum(1 for r in rows if r["kind"] == kind)}
            for kind in sorted({r["kind"] for r in rows})
        },
    }
    return {"summary": summary, "rows": rows}


def matched_count_distribution(engine, questions: list[dict]) -> dict:
    """How many distinct terms the top chunk matches, by answerability."""
    distribution = {"answerable": Counter(), "unanswerable": Counter()}
    for question in questions:
        evidence = top_chunk_evidence(engine, question["question"])
        key = "answerable" if question["expected_source"] is not None \
            else "unanswerable"
        distribution[key][evidence["matched_count"]] += 1
    return {key: dict(sorted(counts.items()))
            for key, counts in distribution.items()}


def main() -> int:
    questions = json.loads(
        (ROOT / "evals" / "questions.json").read_text(encoding="utf-8"))
    engine = build_engine(ROOT / "data" / "sample")
    engine.min_matched_terms = 0  # reproduce dev measurement; rule now adopted in app
    print("Minimum matched-term refusal rule, dev set only "
          "(evals/questions.json, 60 questions); TF-IDF threshold "
          f"{engine.min_score} unchanged. Measured before adoption; "
          "N=2 was later adopted after the locked test (evals/LOCKED_TEST.md).")
    print("Matched-term counts in the top chunk, by answerability:")
    for key, counts in matched_count_distribution(engine, questions).items():
        print(f"  {key}: {counts}")
    print()
    baseline = evaluate(engine, questions, min_matched=0)
    for min_matched in (0, 1, 2, 3):
        report = baseline if min_matched == 0 else evaluate(
            engine, questions, min_matched)
        s = report["summary"]
        label = "threshold only" if min_matched == 0 else f"N={min_matched}"
        kinds = "  ".join(
            f"{kind}={c['passed']}/{c['total']}"
            for kind, c in s["by_kind"].items())
        print(f"{label}: passed={s['passed']}/{s['questions']}  "
              f"answerable_passed={s['answerable_passed']}/{s['answerable']}  "
              f"refused={s['refused']}/{s['unanswerable']}  {kinds}")
        if min_matched:
            newly = [r for r in report["rows"] if r["forced_refusal"]]
            for row in newly:
                verdict = ("correct refusal" if not row["answerable"]
                           else "answerable question now refused")
                print(f"    newly refused ({verdict}): "
                      f"matched={row['matched_terms']} "
                      f"score={row['top_score']}  {row['question']}")
    print()
    print("Diagnostic only: choosing N on this same dev set would "
          "overfit. Default behaviour is unchanged; the held-out fresh "
          "questions were not read.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
