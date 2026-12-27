"""Sort every eval failure by cause, instead of reporting one pass rate.

A single number (42/60) does not say what to fix next. This script runs
the 60-question set through the default TF-IDF engine and puts each of
the failures into exactly one bucket, decided from observable evidence:

- ``refusal_off_topic``: an off-topic question was answered instead of
  refused. The matched terms are printed, because the usual cause is a
  single stray word ("city", "long", "will") clearing the threshold.
- ``refusal_near_miss``: a topical question about something the documents
  do not cover was answered. Harder: real topical words match, so a
  threshold alone cannot separate these from answerable questions.
- ``wrong_document``: an answerable question retrieved another document's
  chunk first (keyword overlap beat the right document).
- ``right_document_weak_answer``: the right document was retrieved first
  but the composed answer missed the expected keywords -- the extractive
  sentence picker, not the retriever, is the weak part.

Run from the repository root:

    python3 evals/failure_analysis.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "evals"))

from app.embeddings import tokenize  # noqa: E402
from run_evals import build_engine, run_evals  # noqa: E402

CAUSES = (
    "refusal_off_topic",
    "refusal_near_miss",
    "wrong_document",
    "right_document_weak_answer",
)


def classify(question: dict, row: dict, engine) -> dict | None:
    """Return a failure record with its cause, or None if it passed."""
    if row["passed"]:
        return None
    hits = engine.index.search(question["question"], top_k=1)
    top_chunk = engine.chunks[hits[0][0]] if hits else None
    matched = sorted(
        set(tokenize(question["question"]))
        & set(tokenize(top_chunk.text))
    ) if top_chunk else []
    if question["expected_source"] is None:
        cause = ("refusal_near_miss" if question.get("kind") == "near_miss"
                 else "refusal_off_topic")
    elif not row["source_correct"]:
        cause = "wrong_document"
    else:
        cause = "right_document_weak_answer"
    return {
        "cause": cause,
        "question": question["question"],
        "kind": question.get("kind", "unknown"),
        "expected_source": question["expected_source"],
        "top_source": top_chunk.title if top_chunk else None,
        "top_score": round(hits[0][1], 4) if hits else None,
        "matched_terms": matched,
        "keyword_coverage": row["keyword_coverage"],
    }


def analyse(engine, questions: list[dict]) -> dict:
    rows = run_evals(engine, questions)["rows"]
    failures = [f for q, r in zip(questions, rows)
                if (f := classify(q, r, engine)) is not None]
    counts = Counter(f["cause"] for f in failures)
    return {
        "questions": len(questions),
        "passed": len(questions) - len(failures),
        "failures": failures,
        "by_cause": {cause: counts.get(cause, 0) for cause in CAUSES},
    }


def main() -> int:
    questions = json.loads(
        (ROOT / "evals" / "questions.json").read_text(encoding="utf-8"))
    engine = build_engine(ROOT / "data" / "sample")
    report = analyse(engine, questions)
    print(f"Passed {report['passed']} / {report['questions']}; "
          f"{len(report['failures'])} failures by cause:")
    for cause, count in report["by_cause"].items():
        print(f"  {cause}: {count}")
    for cause in CAUSES:
        group = [f for f in report["failures"] if f["cause"] == cause]
        if not group:
            continue
        print(f"\n{cause} ({len(group)}):")
        for failure in group:
            print(f"  - {failure['question']}")
            print(f"    top={failure['top_source']} "
                  f"score={failure['top_score']} "
                  f"matched={failure['matched_terms']} "
                  f"expected={failure['expected_source']} "
                  f"keywords={failure['keyword_coverage']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
