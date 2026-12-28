import sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.bm25 import BM25Index
from app.embeddings import TfidfIndex, tokenize
from app.stemming import stem


class TestStem(unittest.TestCase):
    def test_word_forms_meet(self):
        for forms in [("chunking", "chunks", "chunked"),
                      ("retrieving", "retrieval"),
                      ("promise", "promises"),
                      ("state", "states"),
                      ("study", "studies"),
                      ("generate", "generating"),
                      ("running", "run"),
                      ("stopped", "stop")]:
            self.assertEqual(len({stem(w) for w in forms}), 1, forms)

    def test_lookalike_words_left_alone(self):
        # Endings that are part of the word, not a suffix to chop.
        for word in ("king", "this", "status", "class"):
            self.assertEqual(stem(word), word)

    def test_short_and_numeric_tokens_unchanged(self):
        self.assertEqual(stem("git"), "git")
        self.assertEqual(stem("oauth2"), "oauth2")

    def test_tokenize_stemming_is_opt_in(self):
        text = "Chunking documents into chunks"
        self.assertIn("chunking", tokenize(text))
        stemmed = tokenize(text, stem=True)
        self.assertEqual(stemmed.count("chunk"), 2)
        self.assertNotIn("chunking", stemmed)


class TestStemmedIndexes(unittest.TestCase):
    DOCS = [
        "Chunking splits documents into overlapping chunks for retrieval.",
        "A Promise has pending, fulfilled, and rejected states.",
    ]

    def test_tfidf_stemming_matches_other_word_form(self):
        plain = TfidfIndex(); plain.fit(self.DOCS)
        stemmed = TfidfIndex(stem=True); stemmed.fit(self.DOCS)
        # "chunked" appears in neither document as-is.
        self.assertEqual(plain.search("chunked"), [])
        self.assertEqual(stemmed.search("chunked")[0][0], 0)

    def test_bm25_stemming_matches_other_word_form(self):
        stemmed = BM25Index(stem=True); stemmed.fit(self.DOCS)
        self.assertEqual(stemmed.search("chunked")[0][0], 0)
        plain = BM25Index(); plain.fit(self.DOCS)
        self.assertEqual(plain.search("chunked"), [])


if __name__ == "__main__":
    unittest.main()
