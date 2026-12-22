import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.chunking import chunk_text
from app.rag import RagEngine, REFUSAL


class TestChunking(unittest.TestCase):
    def test_overlap(self):
        chunks = chunk_text("d1", "Doc", " ".join(f"w{i}" for i in range(100)), chunk_size=40, overlap=10)
        self.assertGreater(len(chunks), 2)
        self.assertIn("w30", chunks[1].text)


class TestRag(unittest.TestCase):
    def setUp(self):
        self.engine = RagEngine()
        self.engine.add_document("Closures", "A closure is a function that remembers variables from its outer scope even after the outer function has returned. Closures are useful for private state and function factories.")
        self.engine.add_document("Promises", "A Promise represents the eventual completion of an asynchronous operation. Promises have pending, fulfilled, and rejected states.")

    def test_answers_with_sources(self):
        result = self.engine.ask("What is a closure?")
        self.assertIn("closure", result["answer"].lower())
        self.assertTrue(result["sources"])
        self.assertEqual(result["sources"][0]["title"], "Closures")

    def test_refuses_when_no_evidence(self):
        result = self.engine.ask("What is the capital of France?")
        self.assertEqual(result["answer"], REFUSAL)


if __name__ == "__main__":
    unittest.main()
