import json, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "evals"))
from app.rag import REFUSAL
from run_evals import build_engine, run_evals, score_question


class TestScoreQuestion(unittest.TestCase):
    def test_answerable_pass_needs_source_and_keywords(self):
        question = {"question": "q", "expected_source": "a.md",
                    "expected_keywords": ["closure", "scope"]}
        good = {"answer": "A closure keeps its scope.",
                "sources": [{"title": "a.md", "score": 0.5}]}
        self.assertTrue(score_question(question, good)["passed"])
        wrong_source = {"answer": "A closure keeps its scope.",
                        "sources": [{"title": "b.md", "score": 0.5}]}
        self.assertFalse(score_question(question, wrong_source)["passed"])
        no_keywords = {"answer": "Something unrelated.",
                       "sources": [{"title": "a.md", "score": 0.5}]}
        self.assertFalse(score_question(question, no_keywords)["passed"])

    def test_unanswerable_pass_needs_refusal(self):
        question = {"question": "q", "expected_source": None, "expected_keywords": []}
        self.assertTrue(score_question(
            question, {"answer": REFUSAL, "sources": []})["passed"])
        self.assertFalse(score_question(
            question, {"answer": "Paris.", "sources": [{"title": "a.md", "score": 0.9}]}
        )["passed"])


class TestEvalSet(unittest.TestCase):
    def test_questions_are_well_formed(self):
        questions = json.loads((ROOT / "evals" / "questions.json").read_text())
        sample_docs = {p.name for p in (ROOT / "data" / "sample").glob("*.md")}
        self.assertEqual(len(questions), 30)
        for question in questions:
            self.assertTrue(question["question"].strip())
            if question["expected_source"] is None:
                self.assertEqual(question["expected_keywords"], [])
            else:
                self.assertIn(question["expected_source"], sample_docs)
                self.assertTrue(question["expected_keywords"])

    def test_full_eval_run_produces_summary(self):
        questions = json.loads((ROOT / "evals" / "questions.json").read_text())
        report = run_evals(build_engine(ROOT / "data" / "sample"), questions)
        summary = report["summary"]
        self.assertEqual(summary["questions"], 30)
        self.assertEqual(summary["answerable"] + summary["unanswerable"], 30)
        for key in ("pass_rate", "source_accuracy", "refusal_accuracy"):
            self.assertGreaterEqual(summary[key], 0.0)
            self.assertLessEqual(summary[key], 1.0)


if __name__ == "__main__":
    unittest.main()
