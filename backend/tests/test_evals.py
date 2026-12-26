import json, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "evals"))
from app.rag import REFUSAL
from run_evals import build_engine, run_evals, score_question, threshold_sweep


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
        sample_docs = {p.name: p.read_text(encoding="utf-8").lower()
                       for p in (ROOT / "data" / "sample").glob("*.md")}
        self.assertEqual(len(questions), 60)
        self.assertEqual(len({q["question"] for q in questions}), 60,
                         "eval questions must be unique")
        kinds = {}
        per_source = {}
        for question in questions:
            self.assertTrue(question["question"].strip())
            self.assertIn(question["kind"],
                          {"paraphrase", "scenario", "unanswerable", "near_miss"})
            kinds[question["kind"]] = kinds.get(question["kind"], 0) + 1
            if question["expected_source"] is None:
                self.assertEqual(question["expected_keywords"], [])
                self.assertIn(question["kind"], {"unanswerable", "near_miss"})
            else:
                self.assertIn(question["expected_source"], sample_docs)
                self.assertTrue(question["expected_keywords"])
                self.assertIn(question["kind"], {"paraphrase", "scenario"})
                per_source[question["expected_source"]] = \
                    per_source.get(question["expected_source"], 0) + 1
                # Every expected keyword must actually occur in the expected
                # document, or the question could never pass honestly.
                for keyword in question["expected_keywords"]:
                    self.assertIn(keyword.lower(),
                                  sample_docs[question["expected_source"]],
                                  f"{keyword!r} not in {question['expected_source']}")
        self.assertEqual(kinds, {"paraphrase": 24, "scenario": 24,
                                 "unanswerable": 6, "near_miss": 6})
        # Every sample document is covered by the same number of questions.
        self.assertEqual(set(per_source), set(sample_docs))
        self.assertEqual(set(per_source.values()), {8})

    def test_full_eval_run_produces_summary(self):
        questions = json.loads((ROOT / "evals" / "questions.json").read_text())
        report = run_evals(build_engine(ROOT / "data" / "sample"), questions)
        summary = report["summary"]
        self.assertEqual(summary["questions"], 60)
        self.assertEqual(summary["answerable"], 48)
        self.assertEqual(summary["unanswerable"], 12)
        self.assertEqual(
            sum(c["total"] for c in summary["by_kind"].values()), 60)
        self.assertEqual(
            sum(c["passed"] for c in summary["by_kind"].values()),
            summary["passed"])
        for key in ("pass_rate", "source_accuracy", "refusal_accuracy"):
            self.assertGreaterEqual(summary[key], 0.0)
            self.assertLessEqual(summary[key], 1.0)


    def test_threshold_sweep_restores_engine_threshold(self):
        questions = json.loads((ROOT / "evals" / "questions.json").read_text())
        engine = build_engine(ROOT / "data" / "sample")
        original = engine.min_score
        sweep = threshold_sweep(engine, questions, thresholds=(0.08, 0.20))
        self.assertEqual(engine.min_score, original)
        self.assertEqual([row["threshold"] for row in sweep], [0.08, 0.20])
        # A very high threshold refuses (almost) everything, so refusal
        # accuracy cannot be worse than at the default threshold.
        self.assertGreaterEqual(sweep[1]["refusal_accuracy"],
                                sweep[0]["refusal_accuracy"])


if __name__ == "__main__":
    unittest.main()
