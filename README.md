# RAG from Scratch

A retrieval-augmented generation (RAG) system built from scratch — no LangChain, no vector-database magic. Chunking, TF-IDF embeddings, cosine-similarity retrieval, and grounded answering are implemented by hand so every step can be explained in an interview.

**Stack:** Python · FastAPI · React.js · Vite

## How it works

1. **Chunk** — documents are split into overlapping word windows (`backend/app/chunking.py`).
2. **Embed** — each chunk becomes a TF-IDF vector, written from scratch (`backend/app/embeddings.py`).
3. **Retrieve** — a question is vectorised the same way and matched by cosine similarity.
4. **Answer** — the most relevant sentences from the top chunks are composed into an answer with sources. If retrieval confidence is low, the system refuses instead of guessing.

The MVP answerer is extractive by design. An LLM generator can be plugged in later behind the same interface, using retrieved chunks as context.

## Run it

Backend:

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Frontend (new terminal):

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173, paste a document (try `data/sample/javascript-notes.md`), then ask: *“What is a closure?”*

## Tests

```bash
cd backend && python3 -m unittest discover -s tests -v
```

## Roadmap

- [x] Chunking, TF-IDF retrieval, cited answers, refusal on weak evidence
- [x] FastAPI service + React UI
- [ ] PDF upload and parsing
- [ ] Dense embeddings (sentence-transformers) compared against TF-IDF
- [ ] LLM-generated answers grounded in retrieved chunks
- [ ] Evals: 50-question test set with retrieval/answer scoring (see `evals/`)

## What I learned

- Why chunk overlap matters for answers that cross boundaries
- How IDF weighting makes rare, informative terms dominate retrieval
- Why a refusal path matters more than a confident wrong answer
