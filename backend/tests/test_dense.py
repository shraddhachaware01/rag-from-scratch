import json, math, os, sys, unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "evals"))
from app.dense import HashedDenseIndex, OpenAIEmbeddingIndex
from app.rag import RagEngine, REFUSAL
from compare_retrievers import compare, format_markdown


class TestHashedDenseIndex(unittest.TestCase):
    def test_deterministic_fixed_dim_and_normalised(self):
        first = HashedDenseIndex(dim=128).embed("Closures remember outer scope")
        second = HashedDenseIndex(dim=128).embed("Closures remember outer scope")
        self.assertEqual(first, second)
        self.assertEqual(len(first), 128)
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in first)), 1.0, places=6)

    def test_rejects_non_positive_dim(self):
        with self.assertRaises(ValueError):
            HashedDenseIndex(dim=0)

    def test_search_ranks_relevant_chunk_first(self):
        index = HashedDenseIndex()
        index.fit([
            "A closure remembers variables from its outer scope.",
            "A Promise has pending, fulfilled, and rejected states.",
        ])
        hits = index.search("What states can a Promise be in?")
        self.assertTrue(hits)
        self.assertEqual(hits[0][0], 1)
        self.assertGreater(hits[0][1], 0)

    def test_character_grams_match_word_variants(self):
        # "chunking"/"overlaps" never appear verbatim; char n-grams still
        # match "chunks"/"overlap". This is spelling robustness, not meaning.
        index = HashedDenseIndex()
        index.fit(["Chunks overlap at the boundary.",
                   "Promises have pending states."])
        hits = index.search("chunking overlaps")
        self.assertTrue(hits)
        self.assertEqual(hits[0][0], 0)

    def test_empty_query_returns_no_hits(self):
        index = HashedDenseIndex()
        index.fit(["Some document text about closures."])
        self.assertEqual(index.search("what is the"), [])


class TestDenseRagEngine(unittest.TestCase):
    def setUp(self):
        self.engine = RagEngine(index=HashedDenseIndex(), min_score=0.08)
        self.engine.add_document(
            "Closures",
            "A closure is a function that remembers variables from its outer "
            "scope even after the outer function has returned.")
        self.engine.add_document(
            "Promises",
            "A Promise represents the eventual completion of an asynchronous "
            "operation. Promises have pending, fulfilled, and rejected states.")

    def test_answers_with_sources(self):
        result = self.engine.ask("What states can a Promise be in?")
        self.assertTrue(result["sources"])
        self.assertEqual(result["sources"][0]["title"], "Promises")

    def test_refuses_when_no_evidence(self):
        result = self.engine.ask("What is the capital of France?")
        self.assertEqual(result["answer"], REFUSAL)
        self.assertEqual(result["sources"], [])


class TestOpenAIEmbeddingIndex(unittest.TestCase):
    """Offline tests only: a fake embed_fn stands in for the live API,
    which remains unverified without a real key."""

    def test_search_with_injected_embed_fn(self):
        vectors = {"closure scope": [1.0, 0.0], "promise states": [0.0, 1.0],
                   "how do closures work": [0.9, 0.1]}
        index = OpenAIEmbeddingIndex(embed_fn=lambda texts: [vectors[t] for t in texts])
        index.fit(["closure scope", "promise states"])
        hits = index.search("how do closures work")
        self.assertEqual(hits[0][0], 0)

    def test_fit_caches_embeddings_by_text(self):
        calls = []

        def fake_embed(texts):
            calls.append(list(texts))
            return [[1.0, 0.0] for _ in texts]

        index = OpenAIEmbeddingIndex(embed_fn=fake_embed)
        index.fit(["alpha", "beta"])
        index.fit(["alpha", "beta", "gamma"])  # only the new text is embedded
        self.assertEqual(calls, [["alpha", "beta"], ["gamma"]])

    def test_missing_key_raises_clear_error(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            index = OpenAIEmbeddingIndex()
            with self.assertRaises(RuntimeError):
                index.fit(["some text"])


class TestCompareRetrievers(unittest.TestCase):
    def test_compare_runs_all_offline_retrievers_on_eval_set(self):
        questions = json.loads((ROOT / "evals" / "questions.json").read_text())
        results = compare(questions, ROOT / "data" / "sample", include_openai=False)
        self.assertEqual(len(results), 7)  # + stemming rows, + hybrid RRF rows
        for result in results:
            summary = result["summary"]
            self.assertEqual(summary["questions"], 60)
            self.assertEqual(summary["answerable"] + summary["unanswerable"], 60)
            for key in ("pass_rate", "source_accuracy", "refusal_accuracy"):
                self.assertGreaterEqual(summary[key], 0.0)
                self.assertLessEqual(summary[key], 1.0)
            self.assertIsNotNone(result["min_answerable_top"])
            self.assertIsNotNone(result["max_unanswerable_top"])
        table = format_markdown(results)
        self.assertIn("TF-IDF", table)
        self.assertIn("BM25", table)
        self.assertIn("Hashed dense", table)
        self.assertIn("stemming", table)
        self.assertIn("Hybrid RRF", table)


if __name__ == "__main__":
    unittest.main()
