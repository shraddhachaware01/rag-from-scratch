"""Input limits on POST /ask (2027-01-01 daily slice).

The endpoint caps the question at 1,000 characters and top_k at 1-10
(default 4, unchanged). FastAPI turns a validation failure into a 422;
these tests check the schema and the endpoint function directly, so no
extra test dependency (httpx/TestClient) is needed. Retrieval defaults,
thresholds and answering behaviour are untouched.
"""
import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi import HTTPException
from pydantic import ValidationError

from app.main import AskIn, ask
from app.rag import REFUSAL


class TestAskLimits(unittest.TestCase):
    def test_defaults_unchanged(self):
        body = AskIn(question="What is a closure?")
        self.assertEqual(body.top_k, 4)

    def test_question_length_cap(self):
        AskIn(question="x" * 1000)  # at the cap: accepted
        with self.assertRaises(ValidationError):
            AskIn(question="x" * 1001)

    def test_top_k_bounds(self):
        for ok in (1, 4, 10):
            self.assertEqual(AskIn(question="q", top_k=ok).top_k, ok)
        for bad in (0, -1, 11, 1000):
            with self.assertRaises(ValidationError):
                AskIn(question="q", top_k=bad)

    def test_top_k_must_be_an_integer(self):
        with self.assertRaises(ValidationError):
            AskIn(question="q", top_k="four")

    def test_blank_question_still_400(self):
        for blank in ("", "   "):
            with self.assertRaises(HTTPException) as caught:
                ask(AskIn(question=blank))
            self.assertEqual(caught.exception.status_code, 400)

    def test_valid_ask_reaches_engine(self):
        # The module-level engine starts empty, so a valid question is a
        # clean refusal rather than an error: limits did not break /ask.
        result = ask(AskIn(question="What is a closure?", top_k=10))
        self.assertEqual(result["answer"], REFUSAL)
        self.assertEqual(result["sources"], [])


if __name__ == "__main__":
    unittest.main()
