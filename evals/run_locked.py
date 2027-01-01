"""Run the locked test set ONCE to judge the frozen N=2 refusal rule.

See evals/LOCKED_TEST.md: the questions, the new document, the rule
(N=2) and the adoption criteria were committed before this script was
run. Corpus = 6 sample documents + evals/locked_doc.md.

Run from the repository root:  python3 evals/run_locked.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "evals"))

from app.rag import RagEngine, REFUSAL  # noqa: E402
from refusal_evidence import evaluate  # noqa: E402


def build_locked_engine() -> RagEngine:
    engine = RagEngine(min_matched_terms=0)  # rule applied by evaluate(), so baseline stays threshold-only
    for path in sorted((ROOT / "data" / "sample").glob("*.md")):
        engine.add_document(path.name, path.read_text(encoding="utf-8"))
    locked = ROOT / "evals" / "locked_doc.md"
    engine.add_document(locked.name, locked.read_text(encoding="utf-8"))
    return engine


def main() -> int:
    questions = json.loads(
        (ROOT / "evals" / "locked_questions.json").read_text(encoding="utf-8"))
    engine = build_locked_engine()
    print(f"Locked set: {len(questions)} questions, corpus "
          f"{len(engine.documents)} documents / {len(engine.chunks)} chunks, "
          f"threshold {engine.min_score}.")
    for min_matched in (0, 2):
        report = evaluate(engine, questions, min_matched=min_matched)
        s = report["summary"]
        label = "baseline (threshold only)" if min_matched == 0 else "frozen rule N=2"
        false_answers = s["unanswerable"] - s["refused"]
        false_refusals = sum(1 for r in report["rows"]
                              if r["answerable"] and r["refused"])
        print(f"{label}: passed={s['passed']}/{s['questions']}  "
              f"answerable_passed={s['answerable_passed']}/{s['answerable']}  "
              f"correct_refusals={s['refused']}/{s['unanswerable']}  "
              f"false_answers={false_answers}/{s['unanswerable']}  "
              f"false_refusals={false_refusals}/{s['answerable']}")
        for row in report["rows"]:
            if not row["passed"]:
                print(f"    FAIL matched={row['matched_terms']} "
                      f"score={row['top_score']} top={row['top_source']}  "
                      f"{row['question']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
