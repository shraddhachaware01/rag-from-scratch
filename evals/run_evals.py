"""Measured evaluation for the RAG-from-scratch engine.

Loads every document in data/sample/, asks each question in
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
    }
    return {"summary": summary, "rows": rows}


def build_engine(sample_dir: Path) -> RagEngine:
    engine = RagEngine()
    for path in sorted(sample_dir.glob("*.md")):
        engine.add_document(path.name, path.read_text(encoding="utf-8"))
    return engine


def main() -> int:
    questions = json.loads((ROOT / "evals" / "questions.json").read_text(encoding="utf-8"))
    report = run_evals(build_engine(ROOT / "data" / "sample"), questions)
    for row in report["rows"]:
        mark = "PASS" if row["passed"] else "FAIL"
        detail = (f"top={row['top_source']} score={row['top_score']} "
                  f"keywords={row['keyword_coverage']}") if row["answerable"] \
            else f"refused={row['refused']}"
        print(f"{mark}  {row['question']}  [{detail}]")
    print()
    for key, value in report["summary"].items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
