"""Stateless /ask: documents travel with the question (2027-01-01)."""
import asyncio, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi import HTTPException
from pydantic import ValidationError
from app.main import AskIn, DocumentIn, ask, health, upload_document, MAX_DOCUMENT_CHARS
from app.rag import REFUSAL

CATS = DocumentIn(title="cats.md", text="Cats sleep for long hours and groom their fur with rough tongues. A cat uses whiskers to judge narrow spaces.")
DOGS = DocumentIn(title="dogs.md", text="Dogs bark at strangers and wag tails when happy. A dog needs daily walks and training with rewards.")

class FakeUpload:
    def __init__(self, filename, data): self.filename, self._data = filename, data
    async def read(self, size=-1): return self._data[:size] if size > 0 else self._data

class TestStatelessAsk(unittest.TestCase):
    def test_two_documents_never_cross(self):
        r1 = ask(AskIn(question="Why do cats groom their fur?", documents=[CATS]))
        self.assertEqual(r1["sources"][0]["title"], "cats.md")
        r2 = ask(AskIn(question="Why do cats groom their fur?", documents=[DOGS]))
        self.assertEqual(r2["answer"], REFUSAL)  # cat text not stored from before
        r3 = ask(AskIn(question="Why do dogs wag tails?", documents=[DOGS]))
        self.assertEqual(r3["sources"][0]["title"], "dogs.md")
    def test_no_documents_refuses_with_reason(self):
        r = ask(AskIn(question="What is a closure?"))
        self.assertEqual(r["answer"], REFUSAL); self.assertIn("No documents", r["refusal_reason"])
    def test_size_limits(self):
        with self.assertRaises(ValidationError):
            DocumentIn(title="x", text="a" * (MAX_DOCUMENT_CHARS + 1))
        with self.assertRaises(ValidationError):
            AskIn(question="q", documents=[CATS] * 6)
    def test_health(self):
        self.assertEqual(health(), {"status": "ok", "stateless": True})
    def test_upload_txt_md_only_and_size(self):
        ok = asyncio.run(upload_document(FakeUpload("notes.md", b"hello world")))
        self.assertEqual(ok, {"title": "notes.md", "text": "hello world"})
        with self.assertRaises(HTTPException):
            asyncio.run(upload_document(FakeUpload("evil.pdf", b"%PDF")))
        with self.assertRaises(HTTPException):
            asyncio.run(upload_document(FakeUpload("big.txt", b"a" * 200_001)))
if __name__ == "__main__":
    unittest.main()
