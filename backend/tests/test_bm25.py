import json, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "evals"))
from app.bm25 import BM25Index
from app.rag import RagEngine, REFUSAL
from failure_analysis import analyse
from run_evals import build_engine


class TestBM25Index(unittest.TestCase):
    def test_ranks_relevant_chunk_first(self):
        index = BM25Index()
        index.fit([
            "A closure remembers variables from its outer scope.",
            "A Promise has pending, fulfilled, and rejected states.",
        ])
        hits = index.search("What states can a Promise be in?")
        self.assertTrue(hits)
        self.assertEqual(hits[0][0], 1)

    def test_term_frequency_saturates(self):
        # Repeating one query word 20x must not score anywhere near 20x
        # a single occurrence -- that is BM25's k1 saturation, and why a
        # chunk matching several different query words can win.
        index = BM25Index()
        index.fit([
            "closure " + "filler " * 19,
            "closure " * 20,
            "unrelated words about databases and tables here now",
        ])
        scores = dict(index.search("closure", top_k=3))
        self.assertLess(scores[1] / scores[0], 3.0)

    def test_shorter_chunk_scores_higher_for_same_match(self):
        index = BM25Index()
        index.fit([
            "closure scope",
            "closure " + "padding words that dilute the match " * 10,
        ])
        hits = index.search("closure")
        self.assertEqual(hits[0][0], 0)

    def test_rejects_invalid_parameters(self):
        with self.assertRaises(ValueError):
            BM25Index(k1=0)
        with self.assertRaises(ValueError):
            BM25Index(b=1.5)

    def test_empty_or_stopword_query_returns_no_hits(self):
        index = BM25Index()
        index.fit(["Some document text about closures."])
        self.assertEqual(index.search("what is the"), [])
        self.assertEqual(BM25Index().search("closure"), [])


class TestBM25RagEngine(unittest.TestCase):
    def test_answers_and_refuses_on_bm25_scale(self):
        # BM25 scores are unbounded, so the engine threshold must be on
        # BM25's scale, not TF-IDF's 0.08 cosine scale.
        # Small-corpus IDF values are lower than on the 27-chunk eval
        # corpus, so this illustrative threshold is lower too.
        engine = RagEngine(index=BM25Index(), min_score=1.0)
        engine.add_document(
            "Promises",
            "A Promise represents the eventual completion of an asynchronous "
            "operation. Promises have pending, fulfilled, and rejected states.")
        engine.add_document(
            "Databases",
            "A transaction groups database writes so they succeed or "
            "roll back together, keeping tables consistent.")
        result = engine.ask("What states can a Promise be in?")
        self.assertTrue(result["sources"])
        self.assertEqual(result["sources"][0]["title"], "Promises")
        refused = engine.ask("Which city is the capital of France?")
        self.assertEqual(refused["answer"], REFUSAL)


class TestFailureAnalysis(unittest.TestCase):
    def test_every_failure_gets_exactly_one_cause(self):
        questions = json.loads(
            (ROOT / "evals" / "questions.json").read_text(encoding="utf-8"))
        report = analyse(build_engine(ROOT / "data" / "sample"), questions)
        self.assertEqual(report["passed"] + len(report["failures"]),
                         report["questions"])
        self.assertEqual(sum(report["by_cause"].values()),
                         len(report["failures"]))
        # 2026-12-27 threshold-only: refusal failures 10 of 18. After
        # adopting the matched-term rule (locked test, 2027-01-01):
        # off-topic refusal failures 0, near-miss 3.
        self.assertEqual(report["by_cause"], {
            "refusal_off_topic": 0,
            "refusal_near_miss": 3,
            "wrong_document": 5,
            "right_document_weak_answer": 3,
        })
        off_topic = [f for f in report["failures"]
                     if f["cause"] == "refusal_off_topic"]
        # Every off-topic failure matched exactly one stray term.
        self.assertTrue(all(len(f["matched_terms"]) == 1
                            for f in off_topic))


if __name__ == "__main__":
    unittest.main()
