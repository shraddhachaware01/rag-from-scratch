# RAG from Scratch

A retrieval-augmented generation (RAG) system built from scratch — no LangChain, no vector-database magic. Chunking, TF-IDF embeddings, cosine-similarity retrieval, and grounded answering are implemented by hand so every step can be explained in an interview. A dense-vector retriever is implemented alongside TF-IDF and benchmarked against it on a fixed 30-question eval set (see "Retriever comparison" below — TF-IDF currently wins, and the README says why).

**Stack:** Python · FastAPI · React.js · Vite

## How it works

1. **Chunk** — documents are split into overlapping word windows (`backend/app/chunking.py`).
2. **Embed** — each chunk becomes a TF-IDF vector, written from scratch (`backend/app/embeddings.py`).
3. **Retrieve** — a question is vectorised the same way and matched by cosine similarity.
4. **Answer** — the most relevant sentences from the top chunks are composed into an answer with sources. If retrieval confidence is low, the system refuses instead of guessing.

The MVP answerer is extractive by design. An LLM generator can be plugged in later behind the same interface, using retrieved chunks as context.

### Retrievers

`RagEngine` takes any index with `fit(texts)` / `search(query, top_k)`, so the retriever can be swapped without touching chunking or answering:

- **TF-IDF (default)** — sparse word vectors with IDF weighting (`backend/app/embeddings.py`).
- **Hashed dense** — fixed 512-dimension dense vectors built by signed feature hashing of word unigrams, word bigrams, and character 3–5-grams (`backend/app/dense.py`). Fully offline and deterministic. **This is not a semantic embedding model**: it has no training and no notion of meaning, so it cannot match synonyms. What it does add is spelling/morphology robustness (character grams match "chunking" to "chunks", where TF-IDF sees two unrelated tokens) and a real dense-vector search path.
- **OpenAI embeddings (optional)** — `OpenAIEmbeddingIndex` in the same file calls the OpenAI embeddings API (standard-library `urllib`, no extra dependency) when `OPENAI_API_KEY` is set; model via `OPENAI_EMBEDDING_MODEL` (default `text-embedding-3-small`). **Unverified**: no API key was available when this was written, so it is covered only by unit tests with a fake embedding function and has never run against the live API. Its refusal threshold is likewise uncalibrated.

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

### Backend with Docker

```bash
docker build -t rag-from-scratch-backend ./backend
docker run --rm -p 8000:8000 rag-from-scratch-backend
curl http://localhost:8000/health
```

The image (`backend/Dockerfile`, Python 3.12 slim, non-root user, healthcheck on `/health`) packages the backend only; run the frontend separately as above. Honest status: the Dockerfile is written but the image build has **not yet been verified** (no Docker was available in the environment where it was added) — the first `docker build` is still to be run and confirmed.

## Tests

```bash
cd backend && python3 -m unittest discover -s tests -v
```

18 tests covering chunking, answering/refusal, the eval scorer, the hashed dense index, the OpenAI index (fake embedding function, offline), and the retriever benchmark. GitHub Actions (`.github/workflows/ci.yml`) runs these tests plus both eval scripts on every push and pull request; the eval scripts print measured numbers and fail CI only if they crash — the unit tests are the pass/fail gate.

## Evals

`evals/questions.json` holds 30 questions over the three sample documents in
`data/sample/` (JavaScript, Python, and RAG notes): 24 answerable questions
with an expected source document and expected answer keywords, plus 6
unanswerable questions the engine must refuse. `evals/run_evals.py` scores
source accuracy, keyword coverage, and refusal accuracy separately:

```bash
python3 evals/run_evals.py
```

Measured on 2026-12-26 (chunk size 180, overlap 40, refusal threshold 0.08):

| Metric | Result |
| --- | --- |
| Questions passed | 30 / 30 |
| Top-source accuracy (24 answerable) | 24 / 24 (1.000) |
| Mean keyword coverage | 0.979 |
| Refusal accuracy (6 unanswerable) | 6 / 6 (1.000) |

Honest limits: the corpus is only three short documents and the questions
were written from those documents, so a perfect score here mainly proves the
pipeline is wired correctly — it is not evidence the system handles unseen
documents well. One near-miss is worth noting: "What is a closure?" scored
0.0802, barely above the 0.08 refusal threshold, so small corpus changes
could flip it to a refusal. Growing this set toward 50 questions, including
harder paraphrases, is the next eval step.

## Retriever comparison: TF-IDF vs dense

`evals/compare_retrievers.py` runs the same 30 questions through both retrievers with everything else held fixed — same documents, chunking (180/40), extractive answerer, refusal threshold (0.08), and scoring — so the retriever is the only variable:

```bash
python3 evals/compare_retrievers.py
```

Measured on 2026-12-26:

| Retriever | Passed | Top-source accuracy | Mean keyword coverage | Refusal accuracy | Min answerable top score | Max unanswerable top score |
| --- | --- | --- | --- | --- | --- | --- |
| TF-IDF (sparse) | 30 / 30 | 1.000 | 0.979 | 1.000 | 0.0802 | 0.0735 |
| Hashed dense 512-d (not semantic) | 25 / 30 | 0.958 | 0.875 | 0.667 | 0.0484 | 0.1297 |

The hashed dense retriever **loses**, and the failure pattern is the interesting part. Its five failures: "What is a closure?" was refused (its top score, 0.0484, fell below the 0.08 threshold — a one-content-word question gets diluted across hundreds of character-gram features), two questions retrieved the right document but composed answers missing the expected keywords, and two unanswerable questions ("Who won the cricket world cup final?", "What are the symptoms of a common cold?") scored 0.105 and 0.1297 — above the threshold — because shared character fragments with unrelated chunks inflate similarity. The last two columns show the deeper problem: for TF-IDF the answerable and unanswerable score ranges barely separate (0.0802 vs 0.0735), while for hashed dense they overlap outright (0.0484 vs 0.1297), so **no refusal threshold** can separate the two groups for the dense retriever on this set. Two honest reasons: the hashed vectors have no IDF weighting, so common fragments count as much as rare informative words; and without training there is no semantics to rescue a question whose words differ from the document's.

So the conclusion is not "dense retrieval is worse" — it is "dense vectors without a trained embedding model are worse than TF-IDF here." The next step is a real semantic model (sentence-transformers locally, or the OpenAI path above once verified with a key) run through this same benchmark. Caveats: three short documents, six chunks, questions written from those documents, and a shared 0.08 threshold even though the two retrievers' score scales differ — the numbers compare these implementations on this set, nothing more.

## Roadmap

- [x] Chunking, TF-IDF retrieval, cited answers, refusal on weak evidence
- [x] FastAPI service + React UI
- [ ] PDF upload and parsing
- [x] Dense retrieval path (hashed n-gram vectors, not semantic) benchmarked against TF-IDF — TF-IDF wins on this set, see above
- [ ] Real semantic embeddings (sentence-transformers, or OpenAI path verified with a key) through the same benchmark
- [ ] Verify the backend Docker image build/run
- [x] CI: backend tests + evals on push/PR (GitHub Actions)
- [ ] LLM-generated answers grounded in retrieved chunks
- [ ] Evals: 50-question test set with retrieval/answer scoring (30 done, see `evals/`)

## What I learned

- Why chunk overlap matters for answers that cross boundaries
- How IDF weighting makes rare, informative terms dominate retrieval
- Why a refusal path matters more than a confident wrong answer
- How to measure retrieval, answering, and refusal separately with a fixed question set instead of judging by impressions
- That "dense" alone buys nothing: hashed n-gram vectors without IDF or training scored worse than TF-IDF (25/30 vs 30/30) and their answerable/unanswerable score ranges overlap, so no refusal threshold can fix them — the value of dense retrieval comes from the trained embedding model, not the vector shape
