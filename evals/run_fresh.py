"""Fresh held-out questions: the final-score check (2026-12-30).

Every retriever change so far (stemming, BM25, hybrid) was measured on
the same 60 questions in evals/questions.json. Measuring on the set you
tuned on flatters the result. This script runs the identical benchmark
on 24 fresh questions (evals/fresh_questions.json) that were written
after those changes and used for no tuning decision — thresholds stay
exactly where the 60-question work left them.

Honest limit: 24 questions is small, and the same author wrote both
sets, so this is a sanity check against overfitting, not proof of
generalisation. The number to watch is whether the ranking of
retrievers and the refusal weakness look the same here as there.

Run from the repository root:

    python3 evals/run_fresh.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "evals"))

from compare_retrievers import compare  # noqa: E402


def main() -> None:
    questions = json.loads(
        (ROOT / "evals" / "fresh_questions.json").read_text(encoding="utf-8"))
    results = compare(questions, ROOT / "data" / "sample",
                      include_openai=False)
    print(f"Fresh held-out set: {len(questions)} questions "
          "(never used for tuning)\n")
    for row in results:
        summary = row["summary"]
        print(f"{row['name']}")
        print(f"  passed {summary['passed']}/{summary['questions']}  "
              f"top-source {summary['source_accuracy']}  "
              f"keyword {summary['mean_keyword_coverage']}  "
              f"refusal {summary['refusal_accuracy']}")
        for failure in row["failures"]:
            print(f"    FAIL: {failure}")


if __name__ == "__main__":
    main()
