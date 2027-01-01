"""FastAPI service for the RAG-from-scratch project.

Stateless by design (1 Jan 2027, 10/10 plan item 4): every /ask
request carries its documents and question together, and a fresh
RagEngine is built per request. Nothing is stored between requests,
so one visitor's document can never leak into another visitor's
answer. The cost is re-indexing per request, acceptable for the
small documents the size limits allow.
"""
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .rag import RagEngine

MAX_DOCUMENT_CHARS = 50_000
MAX_DOCUMENTS = 5
MAX_UPLOAD_BYTES = 200_000

app = FastAPI(title="RAG from Scratch")

# Comma-separated origins from the environment, e.g.
# CORS_ORIGINS=https://my-app.vercel.app,http://localhost:5173
_origins = [o.strip() for o in os.environ.get(
    "CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware, allow_origins=_origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_methods=["*"], allow_headers=["*"],
)


class DocumentIn(BaseModel):
    title: str = Field(default="Untitled", max_length=200)
    text: str = Field(max_length=MAX_DOCUMENT_CHARS)


class AskIn(BaseModel):
    # Input limits: a question is a short query, and top_k only needs to
    # cover a handful of chunks. Out-of-range values get FastAPI's 422
    # instead of reaching retrieval (where a negative/huge top_k would
    # silently slice oddly).
    question: str = Field(max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)
    documents: list[DocumentIn] = Field(default_factory=list,
                                        max_length=MAX_DOCUMENTS)


@app.get("/health")
def health():
    return {"status": "ok", "stateless": True}


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    """Extract text from a .txt/.md upload; stores nothing.

    The client sends the returned text back inside /ask, which keeps
    the service stateless.
    """
    name = file.filename or "Untitled"
    if not name.lower().endswith((".txt", ".md")):
        raise HTTPException(400, "only .txt and .md files are supported")
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"file too large (max {MAX_UPLOAD_BYTES} bytes)")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(400, "only UTF-8 text/markdown files are supported")
    if len(text) > MAX_DOCUMENT_CHARS:
        raise HTTPException(
            413, f"document too large (max {MAX_DOCUMENT_CHARS} characters)")
    return {"title": name, "text": text}


@app.post("/ask")
def ask(body: AskIn):
    if not body.question.strip():
        raise HTTPException(400, "question must not be empty")
    engine = RagEngine()  # fresh per request: no shared state
    for doc in body.documents:
        if doc.text.strip():
            engine.add_document(doc.title or "Untitled", doc.text)
    return engine.ask(body.question, top_k=body.top_k)
