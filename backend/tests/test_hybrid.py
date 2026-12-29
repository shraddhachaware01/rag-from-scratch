import sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.hybrid import HybridIndex, reciprocal_rank_fusion
from app.rag import RagEngine, REFUSAL


class TestReciprocalRankFusion(unittest.TestCase):
    def test_agreement_beats_single_list_favourite(self):
        # Chunk 1 is rank 2 in both lists: 2/(60+2). Chunks 0 and 2 are
        # rank 1 in one list and absent from the other: 1/61. Agreement
        # between the retrievers wins over one list's favourite.
        fused = reciprocal_rank_fusion([[0, 1], [2, 1]], k=60)
        self.assertEqual(fused[0][0], 1)
        self.assertAlmostEqual(fused[0][1], 2 / 62)
        self.assertAlmostEqual(dict(fused)[0], 1 / 61)

    def test_weights_shift_the_fusion(self):
        fused = reciprocal_rank_fusion([[0, 1], [1, 0]], k=60,
                                       weights=[3.0, 1.0])
        self.assertEqual(fused[0][0], 0)  # first list counts triple

    def test_duplicate_in_one_list_counts_once_and_ties_are_deterministic(self):
        fused = reciprocal_rank_fusion([[5, 5, 3], [3, 5]], k=60)
        self.assertAlmostEqual(dict(fused)[5], 1 / 61 + 1 / 62)
        tied = reciprocal_rank_fusion([[2], [1]], k=60)
        self.assertEqual([chunk for chunk, _ in tied], [1, 2])

    def test_rejects_invalid_parameters(self):
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([[0]], k=0)
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([[0], [1]], weights=[1.0])
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([[0]], weights=[-1.0])
        with self.assertRaises(ValueError):
            HybridIndex(k=0)
        with self.assertRaises(ValueError):
            HybridIndex(weights=(1.0,))
        with self.assertRaises(ValueError):
            HybridIndex(candidate_k=0)


class TestHybridIndex(unittest.TestCase):
    def test_ranks_relevant_chunk_first(self):
        index = HybridIndex()
        index.fit([
            "A closure remembers variables from its outer scope.",
            "A Promise has pending, fulfilled, and rejected states.",
        ])
        hits = index.search("What states can a Promise be in?")
        self.assertTrue(hits)
        self.assertEqual(hits[0][0], 1)
        # Both retrievers rank it first, so the RRF score is the maximum.
        self.assertAlmostEqual(hits[0][1], 2 / 61)

    def test_stemming_is_opt_in_for_both_retrievers(self):
        texts = ["Chunks overlap at the boundary of each window.",
                 "Promises have pending states."]
        plain = HybridIndex()
        plain.fit(texts)
        # "chunking" matches nothing without stemming...
        self.assertEqual(plain.search("chunking"), [])
        stemmed = HybridIndex(stem=True)
        stemmed.fit(texts)
        # ...and matches "Chunks" with it, in both underlying indexes.
        self.assertEqual(stemmed.search("chunking")[0][0], 0)

    def test_empty_or_stopword_query_returns_no_hits(self):
        index = HybridIndex()
        index.fit(["Some document text about closures."])
        self.assertEqual(index.search("what is the"), [])
        self.assertEqual(HybridIndex().search("closure"), [])

    def test_rrf_score_does_not_measure_match_strength(self):
        # The documented refusal problem, pinned as a test: a one-stray-word
        # match and a many-word match both get rank 1 in both lists, so
        # both score exactly 2/61. No threshold on this score can refuse
        # the first and answer the second.
        index = HybridIndex()
        index.fit([
            "A closure remembers variables from its outer scope, so an "
            "inner function keeps using them after the outer call ends.",
            "Databases store tables in a city column for each customer.",
        ])
        strong = index.search("closure remembers variables outer scope")
        stray = index.search("Which city is the capital of France?")
        self.assertAlmostEqual(strong[0][1], 2 / 61)
        self.assertAlmostEqual(stray[0][1], 2 / 61)


class TestHybridRagEngine(unittest.TestCase):
    def test_engine_answers_and_refuses_only_on_no_match(self):
        # min_score=0.0: with RRF scores there is no honest refusal
        # threshold (see app.hybrid docstring), so the engine answers
        # whenever either retriever finds any match and refuses only
        # when nothing matches at all.
        engine = RagEngine(index=HybridIndex(), min_score=0.0)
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
        refused = engine.ask("How long should I bake a chocolate cake?")
        self.assertEqual(refused["answer"], REFUSAL)
        self.assertEqual(refused["sources"], [])


if __name__ == "__main__":
    unittest.main()
