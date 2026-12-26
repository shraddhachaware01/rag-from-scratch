"""Measured evaluation for the RAG-from-scratch engine.

Loads every document in data/sample/ (six documents, 27 chunks at the
default 180/40 chunking), asks each of the 60 questions in
evals/questions.json, and scores three things separately:

- source accuracy: for answerable questions, was the top cited chunk from
  the expected document?
- keyword coverage: what fraction of the expected keywords appear in the
  composed answer?
- refusal accuracy: for unanswerable questions (expected_source is null),
  did the engine refuse instead of guessing?

An answerable question passes when the top source is correct and at least
half of its expected keywords appear in the answer. An unanswerable
question passes when the engine returns the refusal with no sources.

Each question also carries a "kind": "paraphrase" and "scenario" questions
are answerable but deliberately worded differently from the documents
(synonyms, or an applied situation instead of a definition), while
"unanswerable" questions are off-topic and "near_miss" questions are
topical but ask about something the documents do not cover. Results are
broken down by kind, because a single pass rate hides which of those the
engine actually fails. The script also sweeps the refusal threshold, to
show what raising or lowering it would trade off on this set.

Run from the repository root:

    python3 evals/run_evals.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.rag import RagEngine, REFUSAL  # noqa: E402


def score_question(question: dict, result: dict) -> dict:
    """Score one engine result against its expected source/keywords."""
    expected_source = question["expected_source"]
    if expected_source is None:
        refused = result["answer"] == REFUSAL and not result["sources"]
        return {"answerable": False, "passed": refused, "refused": refused,
                "source_correct": None, "keyword_coverage": None,
                "top_source": None, "top_score": None}
    sources = result["sources"]
    top_source = sources[0]["title"] if sources else None
    source_correct = top_source == expected_source
    keywords = [k.lower() for k in question.get("expected_keywords", [])]
    answer = result["answer"].lower()
    coverage = (sum(k in answer for k in keywords) / len(keywords)) if keywords else 1.0
    return {"answerable": True,
            "passed": bool(source_correct and coverage >= 0.5),
            "refused": result["answer"] == REFUSAL,
            "source_correct": source_correct,
            "keyword_coverage": round(coverage, 3),
            "top_source": top_source,
            "top_score": sources[0]["score"] if sources else None}


def run_evals(engine: RagEngine, questions: list[dict]) -> dict:
    rows = []
    for question in questions:
        result = engine.ask(question["question"])
        rows.append({"question": question["question"],
                     "expected_source": question["expected_source"],
                     "kind": question.get("kind", "unknown"),
                     **score_question(question, result)})
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]

    def ratio(part: int, whole: int) -> float:
        return round(part / whole, 3) if whole else 0.0

    summary = {
        "questions": len(rows),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "passed": sum(r["passed"] for r in rows),
        "pass_rate": ratio(sum(r["passed"] for r in rows), len(rows)),
        "source_accuracy": ratio(sum(bool(r["source_correct"]) for r in answerable),
                                 len(answerable)),
        "mean_keyword_coverage": round(
            sum(r["keyword_coverage"] for r in answerable) / len(answerable), 3
        ) if answerable else 0.0,
        "refusal_accuracy": ratio(sum(r["passed"] for r in unanswerable),
                                  len(unanswerable)),
        "by_kind": {
            kind: {"passed": sum(r["passed"] for r in rows if r["kind"] == kind),
                   "total": sum(1 for r in rows if r["kind"] == kind)}
            for kind in sorted({r["kind"] for r in rows})
        },
    }
    return {"summary": summary, "rows": rows}


def threshold_sweep(engine: RagEngine, questions: list[dict],
                    thresholds=(0.05, 0.08, 0.10, 0.13, 0.16, 0.20)) -> list[dict]:
    """Re-score the same set at several refusal thresholds.

    This is diagnostic, not tuning: picking the best threshold on the same
    questions used to judge it would overfit. It shows whether any single
    threshold separates answerable from unanswerable questions at all.
    The engine's original threshold is restored afterwards.
    """
    original = engine.min_score
    try:
        sweep = []
        for threshold in thresholds:
            engine.min_score = threshold
            summary = run_evals(engine, questions)["summary"]
            sweep.append({"threshold": threshold,
                          "passed": summary["passed"],
                          "questions": summary["questions"],
                          "source_accuracy": summary["source_accuracy"],
                          "refusal_accuracy": summary["refusal_accuracy"]})
        return sweep
    finally:
        engine.min_score = original


def build_engine(sample_dir: Path) -> RagEngine:
    engine = RagEngine()
    for path in sorted(sample_dir.glob("*.md")):
        engine.add_document(path.name, path.read_text(encoding="utf-8"))
    return engine


def main() -> int:
    questions = json.loads((ROOT / "evals" / "questions.json").read_text(encoding="utf-8"))
    engine = build_engine(ROOT / "data" / "sample")
    report = run_evals(engine, questions)
    for row in report["rows"]:
        mark = "PASS" if row["passed"] else "FAIL"
        detail = (f"top={row['top_source']} score={row['top_score']} "
                  f"keywords={row['keyword_coverage']}") if row["answerable"] \
            else f"refused={row['refused']}"
        print(f"{mark}  {row['question']}  [{detail}]")
    print()
    for key, value in report["summary"].items():
        if key == "by_kind":
            for kind, counts in value.items():
                print(f"by_kind[{kind}]: {counts['passed']} / {counts['total']}")
        else:
            print(f"{key}: {value}")
    print()
    print("Refusal-threshold sweep (diagnostic only; choosing the best row "
          "on this same set would overfit):")
    for row in threshold_sweep(engine, questions):
        print(f"threshold={row['threshold']:.2f}  passed={row['passed']} / "
              f"{row['questions']}  source_accuracy={row['source_accuracy']}  "
              f"refusal_accuracy={row['refusal_accuracy']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
