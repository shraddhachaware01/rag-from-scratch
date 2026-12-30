"""Integrity of the fresh held-out question set (2026-12-30).

The fresh set only proves something if it stays fresh: no question may
duplicate the tuning set, every expected source must be a real sample
document, and unanswerable questions must carry no expected source.
"""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load(name):
    return json.loads((ROOT / "evals" / name).read_text(encoding="utf-8"))


class TestFreshQuestions(unittest.TestCase):
    def test_no_overlap_with_tuning_set(self):
        tuning = {q["question"] for q in load("questions.json")}
        fresh = {q["question"] for q in load("fresh_questions.json")}
        self.assertEqual(tuning & fresh, set())

    def test_shape_and_sources(self):
        sample_docs = {p.name for p in (ROOT / "data" / "sample").glob("*.md")}
        fresh = load("fresh_questions.json")
        self.assertEqual(len(fresh), 24)
        answerable = [q for q in fresh if q["expected_source"]]
        unanswerable = [q for q in fresh if q["expected_source"] is None]
        self.assertEqual(len(answerable), 18)
        self.assertEqual(len(unanswerable), 6)
        for q in answerable:
            self.assertIn(q["expected_source"], sample_docs)
            self.assertTrue(q["expected_keywords"])
        for q in unanswerable:
            self.assertEqual(q["expected_keywords"], [])


if __name__ == "__main__":
    unittest.main()
