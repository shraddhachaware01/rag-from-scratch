"""Adopted matched-term refusal rule (locked test, 1 Jan 2027)."""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.rag import RagEngine, REFUSAL

DOC = ("The city garden club grows plants in every city park. "
       "Photosynthesis is how plants convert sunlight, water and carbon "
       "dioxide into oxygen and glucose energy inside leaf cells. "
       "Chlorophyll in the leaf absorbs sunlight for photosynthesis.")

class TestMatchedTermRule(unittest.TestCase):
    def engine(self, **kw):
        e = RagEngine(**kw); e.add_document("plants.md", DOC); return e
    def test_single_stray_word_refuses_with_reason(self):
        r = self.engine().ask("Which city is the capital of France?")
        self.assertEqual(r["answer"], REFUSAL); self.assertEqual(r["sources"], [])
        self.assertIn("matching words", r["refusal_reason"])
    def test_two_matched_words_answer_with_terms(self):
        r = self.engine().ask("How does photosynthesis use sunlight in leaf cells?")
        self.assertNotEqual(r["answer"], REFUSAL)
        self.assertIsNone(r["refusal_reason"])
        self.assertGreaterEqual(len(r["sources"][0]["matched_terms"]), 2)
    def test_rule_can_be_disabled_for_benchmarks(self):
        r = self.engine(min_matched_terms=0).ask("Which city is the capital of France?")
        # threshold-only behaviour may answer or refuse on score alone;
        # either way the matched-term reason must not appear
        self.assertNotIn("matching words", r["refusal_reason"] or "")
if __name__ == "__main__":
    unittest.main()

class TestSingleTermQuestion(unittest.TestCase):
    def test_one_content_word_question_can_answer(self):
        e = RagEngine(); e.add_document("c.md", "A closure is a function that remembers variables from its outer scope after the outer function returns.")
        r = e.ask("What is a closure?")
        self.assertNotEqual(r["answer"], REFUSAL)
