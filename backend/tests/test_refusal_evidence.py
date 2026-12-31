import sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "evals"))
from app.rag import RagEngine
from refusal_evidence import (
    evaluate, matched_term_count, matched_terms, refused_by_rule,
)


class TestMatchedTermCounting(unittest.TestCase):
    def test_counts_distinct_shared_terms_once(self):
        # Repeats on either side count once: this is distinct-term
        # evidence, not term frequency.
        self.assertEqual(
            matched_terms("closure closure scope scope",
                          "A closure keeps scope. Closure, scope!"),
            {"closure", "scope"})
        self.assertEqual(
            matched_term_count("closure closure scope",
                               "closure closure closure"), 1)

    def test_stopwords_and_single_letters_never_count(self):
        # tokenize() removes its stopwords and one-character tokens, so
        # a question sharing only those with a chunk matches nothing.
        self.assertEqual(
            matched_terms("What is the a x closure?",
                          "What is the a x?"), set())
        self.assertEqual(
            matched_terms("What is a closure?",
                          "A closure is a function."), {"closure"})

    def test_case_and_punctuation_are_ignored(self):
        self.assertEqual(
            matched_terms("CITY, Capital!", "the city. capital?"),
            {"city", "capital"})

    def test_no_overlap_and_empty_text_match_nothing(self):
        self.assertEqual(matched_term_count("rain tomorrow", "git branch"), 0)
        self.assertEqual(matched_term_count("", "git branch"), 0)
        self.assertEqual(matched_term_count("git branch", ""), 0)

    def test_word_forms_do_not_match_without_stemming(self):
        # Honest limit of the lexical count: "chunking" != "chunks"
        # unless stemming is on, and this rule does not turn it on.
        self.assertEqual(
            matched_terms("chunking documents", "chunks of documents"),
            {"documents"})


class TestRefusedByRule(unittest.TestCase):
    def test_boundary_count_equal_to_n_passes(self):
        self.assertFalse(refused_by_rule(2, 2))
        self.assertTrue(refused_by_rule(1, 2))
        self.assertFalse(refused_by_rule(3, 2))

    def test_zero_and_one_never_refuse_a_matched_question(self):
        self.assertFalse(refused_by_rule(0, 0))
        self.assertFalse(refused_by_rule(1, 1))
        self.assertTrue(refused_by_rule(0, 1))

    def test_negative_minimum_is_rejected(self):
        with self.assertRaises(ValueError):
            refused_by_rule(1, -1)


class TestEvaluateCombinedRule(unittest.TestCase):
    def _engine_and_questions(self):
        engine = RagEngine()
        engine.add_document(
            "notes.md",
            "The city stores customer records. "
            "A closure keeps variables from its outer scope.")
        questions = [
            {"question": "What does a closure keep from its outer scope?",
             "kind": "paraphrase", "expected_source": "notes.md",
             "expected_keywords": ["closure", "scope"]},
            # Matches only the stray term "city" in the top chunk.
            {"question": "Which city is the capital of France?",
             "kind": "unanswerable", "expected_source": None,
             "expected_keywords": []},
        ]
        return engine, questions

    def test_n2_refuses_single_term_match_keeps_answerable(self):
        engine, questions = self._engine_and_questions()
        summary = evaluate(engine, questions, min_matched=2)["summary"]
        self.assertEqual(summary["passed"], 2)
        self.assertEqual(summary["answerable_passed"], 1)
        self.assertEqual(summary["refused"], 1)

    def test_rule_only_adds_refusals_and_leaves_engine_unchanged(self):
        engine, questions = self._engine_and_questions()
        original = engine.min_score
        baseline = evaluate(engine, questions, min_matched=0)["summary"]
        stricter = evaluate(engine, questions, min_matched=3)["summary"]
        self.assertEqual(engine.min_score, original)
        # A stricter rule can refuse more, never answer more.
        self.assertGreaterEqual(stricter["refused"], baseline["refused"])
        self.assertLessEqual(stricter["answerable_passed"],
                             baseline["answerable_passed"])


if __name__ == "__main__":
    unittest.main()
