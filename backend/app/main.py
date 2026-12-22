"""FastAPI service for the RAG-from-scratch project."""
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .rag import RagEngine

app = FastAPI(title="RAG from Scratch")
app.add_middleware(
    CORSMiddleware, allow_origins=["http://localhost:5173"],
    allow_methods=["*"], allow_headers=["*"],
)
engine = RagEngine()


class DocumentIn(BaseModel):
    title: str
    text: str


class AskIn(BaseModel):
    question: str
    top_k: int = 4


@app.get("/health")
def health():
    return {"status": "ok", "documents": len(engine.documents), "chunks": len(engine.chunks)}


@app.get("/documents")
def list_documents():
    return [{"id": doc_id, "title": title} for doc_id, title in engine.documents.items()]


@app.post("/documents")
def add_document(doc: DocumentIn):
    if not doc.text.strip():
        raise HTTPException(400, "text must not be empty")
    return {"id": engine.add_document(doc.title, doc.text), "title": doc.title}


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(400, "only UTF-8 text/markdown files are supported in the MVP")
    return {"id": engine.add_document(file.filename or "Untitled", text), "title": file.filename}


@app.post("/ask")
def ask(body: AskIn):
    if not body.question.strip():
        raise HTTPException(400, "question must not be empty")
    return engine.ask(body.question, top_k=body.top_k)
