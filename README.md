# RAG from Scratch
![CI](https://github.com/shraddhachaware01/rag-from-scratch/actions/workflows/ci.yml/badge.svg)

Ask questions over your own document and get answers **only from that
document**, with citations and the matched words highlighted — or an
honest refusal when the evidence is weak. Chunking, TF-IDF retrieval,
cosine similarity, BM25, stemming, hybrid rank fusion, and the refusal
rules are all implemented by hand: no LangChain, no vector database,
no LLM generating answers. The point is that every step can be
explained and every claim below is measured.

**Stack:** Python · FastAPI · React.js · Vite · 68 tests

**Live demo:** https://rag-from-scratch-gamma.vercel.app (free tier, first load may take ~1 minute to wake)


![RAG from Scratch UI: cited answer with matched words highlighted](docs/screenshot.png)

## Results (measured, counts not percentages)

| Question set | Passed | Answerable | Correct refusals |
| --- | --- | --- | --- |
| Dev set, 60 questions (used for tuning) | 49/60 | 40/48 | 9/12 |
| Fresh set, 24 questions (never used for tuning) | 23/24 | 17/18 | 6/6 |
| Locked set, 30 questions, new document (judged the refusal rule once) | 26/30 | 15/15 | 11/15 |

The refusal rule — answer only if the top chunk clears the score
threshold **and** matches at least 2 distinct question words — was
chosen on the dev set, frozen in writing, then judged once on the
locked set before adoption: refusals 6/15 → 11/15 with answerable
passes unchanged at 15/15. See `evals/LOCKED_TEST.md`. The 4 locked
false answers that remain are published there, not tuned away.
Fresh-set numbers above are the current production engine reported
after adoption; the fresh set played no part in choosing the rule.

## Honest limits

- **Extractive, not generative:** answers are sentences picked from
  the document, never written by an LLM. They can still be irrelevant
  if retrieval picks the wrong chunk.
- **Keyword matching, not meaning:** TF-IDF matches words, so
  synonyms ("leave" vs "vacation") can miss. The hashed dense
  retriever is not semantic either; real embeddings are unverified.
- **Small corpus:** sample documents are ~3,576 words / 27 chunks.
  Scores on larger real documents will differ.
- **Stateless demo:** your document is sent with each question and
  never stored; documents are capped at 50,000 characters, .txt/.md
  upload only (no PDF yet).

## How it works

1. **Chunk** — documents are split into overlapping word windows (`backend/app/chunking.py`).
2. **Embed** — each chunk becomes a TF-IDF vector, written from scratch (`backend/app/embeddings.py`).
3. **Retrieve** — a question is vectorised the same way and matched by cosine similarity.
4. **Answer** — the most relevant sentences from the top chunks are composed into an answer with sources. If retrieval confidence is low, the system refuses instead of guessing.

The MVP answerer is extractive by design. An LLM generator can be plugged in later behind the same interface, using retrieved chunks as context.

### Retrievers

`RagEngine` takes any index with `fit(texts)` / `search(query, top_k)`, so the retriever can be swapped without touching chunking or answering:

- **TF-IDF (default)** — sparse word vectors with IDF weighting (`backend/app/embeddings.py`).
- **BM25** — classic keyword ranking with term-frequency saturation and document-length normalisation (`backend/app/bm25.py`), benchmarked below. Its scores are unbounded, so it needs a refusal threshold on its own scale; none is adopted yet (see the comparison section).
- **Hybrid RRF (opt-in)** — TF-IDF and BM25 rankings fused by reciprocal rank fusion (`backend/app/hybrid.py`, k=60): each chunk scores `1/(60+rank)` per list, summed, so agreement between the two retrievers wins and their incompatible score scales never need normalising. Measured below: best top-source accuracy on this set when combined with stemming, but RRF scores encode rank, not match strength, so they cannot drive refusal — that needs separate evidence (see the comparison section).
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

Open `http://localhost:5173`, paste a document (try `data/sample/javascript-notes.md`), then ask: *“What is a closure?”*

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

68 tests covering chunking, answering/refusal, the `/ask` input limits (question at most 1,000 characters, `top_k` 1–10, default 4; out-of-range requests are rejected with 422 before retrieval), the eval scorer, BM25 (saturation, length normalisation, engine integration), the failure-cause classifier, the matched-term refusal evidence (distinct-term counting, stopwords never counting, the N boundary, and the combined rule on a synthetic engine), stemming (word forms meeting, lookalike words untouched, opt-in indexes), hybrid RRF (agreement beats a single list's favourite, weights, opt-in stemming, and a pinned test that a one-stray-word match scores the same 2/61 as a strong match), the hashed dense index, the OpenAI index (fake embedding function, offline), and the retriever benchmark. GitHub Actions (`.github/workflows/ci.yml`) runs these tests plus the eval scripts on every push and pull request; the eval scripts print measured numbers and fail CI only if they crash — the unit tests are the pass/fail gate.

## Evals

`evals/questions.json` holds 60 questions over the six sample documents in
`data/sample/` (JavaScript, Python, RAG, databases, Git, and HTTP/APIs
notes; about 3,576 words, 27 chunks at chunk size 180 / overlap 40). The
48 answerable questions (8 per document) are deliberately worded
differently from the documents: 24 "paraphrase" questions use synonyms
instead of the document's phrasing, and 24 "scenario" questions describe
an applied situation instead of asking for a definition. The 12
unanswerable questions split into 6 off-topic questions and 6 "near-miss"
questions that are topical but ask about something the documents do not
cover (TypeScript generics, Django migrations, database sharding, and so
on), which the engine must refuse. `evals/run_evals.py` scores source
accuracy, keyword coverage, and refusal accuracy separately, breaks the
result down by question kind, and sweeps the refusal threshold:

```bash
python3 evals/run_evals.py
```

Measured on 2026-12-26 (chunk size 180, overlap 40, refusal threshold 0.08):

| Metric | Result |
| --- | --- |
| Questions passed | 42 / 60 |
| Top-source accuracy (48 answerable) | 43 / 48 (0.896) |
| Mean keyword coverage | 0.844 |
| Refusal accuracy (12 unanswerable) | 2 / 12 (0.167) |
| Paraphrase questions | 21 / 24 |
| Scenario questions | 19 / 24 |
| Off-topic questions refused | 1 / 6 |
| Near-miss questions refused | 1 / 6 |

This is worse than the previous set (30 questions over three short
documents, 30/30, refusal 6/6), and that is the point: the old perfect
score mainly proved the pipeline was wired correctly. The harder set
exposes two real weaknesses.

**Refusal does not scale with the corpus.** 10 of the 12 unanswerable
questions were answered instead of refused. Every off-topic failure
matched exactly one word in some chunk — "city" (capital of France →
the databases note about a customer's city), "long" (how long to bake a
cake → a Cache-Control sentence), "most", "will", "common" — and that
single match scored 0.080–0.121, above the 0.08 threshold. With more
chunks, IDF weights grow and there are more chances for a stray word to
match somewhere, so a threshold calibrated on three short documents is
far too low for six longer ones. The threshold sweep in
`evals/run_evals.py` shows the trade-off: at 0.13 the set scores 46/60
with refusal accuracy 0.750, but top-source accuracy falls to 0.812
because genuinely answerable questions start being refused, and picking
0.13 because it wins on this same set would be overfitting. No single
threshold separates the groups (lowest answerable top score 0.0926,
highest unanswerable 0.1991). Candidate fixes: require a minimum number of distinct matched query
terms (or a minimum fraction of the question's terms) before answering,
widen the stopword list, and calibrate any new rule on questions held
out from the ones used to judge it. The matched-term rule has since
been measured on this dev set — see "Refusal evidence" below — but it
is not adopted.

**Paraphrases sometimes retrieve the wrong document, or the right
document but the wrong sentences.** 8 of 48 answerable questions failed:
5 retrieved another document's chunk first (for example, a question
about adding logging around a function retrieved the JavaScript notes,
because "function" is frequent there), and 3 retrieved the right document
but composed an answer missing the expected keywords (for example, the
Promise-states question, where several sentences mention "Promise" and
the extractive answerer picks by word overlap alone). This is the
expected limit of keyword matching: TF-IDF cannot tell that "ground its
reply in documents" means retrieval-augmented generation.

Honest limits: the documents and questions were still written together,
so this measures this engine on this corpus, not on unseen documents.
The numbers are recorded as measured, including the refusal failure,
rather than tuned until they look good.

## Failure investigation: where the 18 misses come from

One pass rate does not say what to fix. `evals/failure_analysis.py` sorts
every failure into exactly one cause, from observable evidence (top chunk,
its score, and which query terms actually matched):

```bash
python3 evals/failure_analysis.py
```

Measured on 2026-12-27, default TF-IDF engine, same 60 questions:

| Cause | Count | What it means |
| --- | ---: | --- |
| Refusal, off-topic | 5 | Answered instead of refused; **every one matched exactly one stray term** ("city", "long", "most", "will", "common") scoring 0.080–0.121, just over the 0.08 threshold |
| Refusal, near-miss | 5 | Topical but not covered (TypeScript generics, Django migrations, sharding…); real topical words match, so these are the hard refusals |
| Wrong document | 5 | Another document's chunk ranked first (e.g. "function" pulling a Python-decorator question into the JavaScript notes) |
| Right document, weak answer | 3 | Correct document first, but the extractive sentence picker missed the expected keywords — the answerer, not the retriever, is weak here |

So refusal is 10 of the 18 misses, and half of those are single-term
matches. That ordering drives the fix sequence: change **one thing at a
time** and re-measure — BM25 first (below), then stemming, then a hybrid
— and judge the final configuration on fresh questions it was never
tuned on, not on this set.

## Refusal evidence: a minimum matched-term rule (measured, then adopted after a locked test)

Cosine similarity normalises away *how many* distinct query terms
matched, which is why one stray word can clear the 0.08 threshold.
`evals/refusal_evidence.py` measures the candidate fix from the
roadmap as separate evidence, combined with the current threshold:

> Answer only if the top chunk clears the TF-IDF threshold of 0.08
> **and** matches at least N distinct query terms.

"Terms" are the content terms `tokenize()` produces (stopwords and
one-character tokens removed, repeats counted once) — a lexical count,
not a semantic one, so words missing from the stopword list ("will",
"most", "long") still count. Measured on 2026-12-31, dev set only
(`evals/questions.json`); the held-out fresh questions were not read:

```bash
python3 evals/refusal_evidence.py
```

| Rule (with 0.08 threshold) | Passed | Answerable passed | Refused | Off-topic refused | Near-miss refused |
| --- | --- | --- | --- | --- | --- |
| Threshold only (baseline) | 42 / 60 | 40 / 48 | 2 / 12 | 1 / 6 | 1 / 6 |
| N = 1 | 42 / 60 | 40 / 48 | 2 / 12 | 1 / 6 | 1 / 6 |
| N = 2 | 49 / 60 | 40 / 48 | 9 / 12 | 6 / 6 | 3 / 6 |
| N = 3 | 50 / 60 | 38 / 48 | 12 / 12 | 6 / 6 | 6 / 6 |

Why: the top chunk matches 2–10 distinct terms for every answerable
question (minimum 2, three questions), but only 1 term for 9 of the 12
unanswerable questions and 2 terms for the other 3 (all near-miss).
N = 1 changes nothing, as expected — a positive cosine score already
requires one matched term. N = 2 newly refuses 7 unanswerable
questions (the other two single-term ones were already refused by the
threshold) and loses no answerable passes on this set. N = 3 refuses
all 12, but at a real cost: it also refuses the three answerable
questions whose top chunk matches only 2 terms, two of which were
passing, so answerable passes fall 40 → 38. The extra point of
headline score (50 vs 49) is bought with answerable questions.

**Adopted after a locked test (1 Jan 2027).** These dev numbers alone
would have been overfitting, so N = 2 was frozen in writing and judged
once on a new locked set (15 answerable + 15 unanswerable questions
over a new gardening document, committed before running): correct
refusals 6/15 → 11/15, answerable passed 15/15 both ways, false
refusals 0/15. That met the pre-written adoption criteria, so N = 2 is
now the default in `RagEngine`, with a refusal reason shown in the UI.
Full protocol and the 4 remaining false answers: `evals/LOCKED_TEST.md`.

## Retriever comparison: TF-IDF vs BM25 vs hybrid vs dense

`evals/compare_retrievers.py` runs the same 60 questions through each retriever with everything else held fixed — same documents, chunking (180/40), extractive answerer, and scoring — so the retriever is the only variable. TF-IDF and hashed dense share the 0.08 cosine threshold; BM25 scores are unbounded, so its row uses a diagnostic threshold of 3.0 from the sweep the script prints, labelled as such; hybrid RRF scores are rank-based and cannot carry a refusal threshold at all, so its rows use threshold 0.0 — answer on any match, refuse only when nothing matches — and refusal is reported as measured:

```bash
python3 evals/compare_retrievers.py
```

Measured on 2026-12-27 (BM25 row), 2026-12-28 (stemming rows) and 2026-12-29 (hybrid rows; TF-IDF and dense rows unchanged from 2026-12-26):

| Retriever | Passed | Top-source accuracy | Mean keyword coverage | Refusal accuracy | Min answerable top score | Max unanswerable top score |
| --- | --- | --- | --- | --- | --- | --- |
| TF-IDF (sparse) | 42 / 60 | 0.896 | 0.844 | 0.167 | 0.0926 | 0.1991 |
| BM25 (diagnostic threshold 3.0, see below) | 45 / 60 | 0.917 | 0.802 | 0.500 | 5.5285 | 6.8604 |
| TF-IDF + stemming | 44 / 60 | 0.958 | 0.844 | 0.167 | 0.101 | 0.2337 |
| BM25 + stemming (diagnostic threshold 3.0) | 48 / 60 | 0.958 | 0.844 | 0.500 | 5.7468 | 7.9944 |
| Hybrid RRF TF-IDF+BM25 (no refusal threshold) | 40 / 60 | 0.917 | 0.823 | 0.000 | 0.0323 | 0.0328 |
| Hybrid RRF + stemming (no refusal threshold) | 43 / 60 | 0.979 | 0.854 | 0.000 | 0.032 | 0.0328 |
| Hashed dense 512-d (not semantic) | 39 / 60 | 0.875 | 0.792 | 0.000 | 0.0771 | 0.1981 |

**BM25, honestly.** The fair, threshold-free comparison is top-source
accuracy: BM25 ranks the right document first for 44/48 answerable
questions against TF-IDF's 43/48 — one question better, not a rout — and
its mean keyword coverage is *lower* (0.802 vs 0.844), so the composed
answers are slightly worse even when retrieval is right. The 45/60
headline must not be quoted as "BM25 beats TF-IDF by 3": the 3.0
threshold was read off a sweep on this same set (0.5 → 39/60, 2.5 →
42/60, 3.0 → 45/60, 5.0 → 48/60), and picking the best row on the
questions used to judge it is overfitting. No BM25 threshold is adopted
and TF-IDF stays the default until a threshold is calibrated on held-out
questions. What the sweep does show, and what is genuinely different, is
score separation: BM25 sums per-term evidence, so a single stray word
scores ~2–3 while every answerable question's top chunk scores at least
5.53. TF-IDF cosine normalises that count away, which is exactly why one
matched word ("city") can clear its threshold. The remaining overlap
(max unanswerable 6.86, a near-miss) means no threshold separates the
groups perfectly for BM25 either.

**Stemming (change 2, measured 2026-12-28).** A light stemmer written
from scratch (`backend/app/stemming.py`: ordered suffix rules, so
"chunking"/"chunks"/"chunked" all become "chunk" and
"retrieving"/"retrieval" meet at "retriev"; lookalikes like "king",
"this", "status" are left alone). It is opt-in (`stem=True`) and was
measured alone, at each baseline's own threshold, so stemming is the
only variable. It helps ranking clearly: top-source accuracy rises
from 43/48 to 46/48 for TF-IDF and 44/48 to 46/48 for BM25, passed
42→44 and 45→48, and BM25 keyword coverage recovers 0.802→0.844.
It does **not** help refusal: refusal accuracy is unchanged for both
(2/12 and 6/12), and the highest unanswerable score *rises*
(0.199→0.234 TF-IDF, 6.86→7.99 BM25) because stemming also creates
more matches for near-miss questions — one previously refused
question (GitHub Actions YAML) is now answered, offset by one newly
refused. So stemming is a ranking win and a refusal wash, and it
stays opt-in, not the default, until the hybrid step and a final
score on fresh questions say otherwise.

**Hybrid RRF (change 3, measured 2026-12-29).** Reciprocal rank fusion
(`backend/app/hybrid.py`, k=60, equal weights) of the TF-IDF and BM25
rankings, measured plain and with stemming so each change stays a
separate variable. On ranking it is the best configuration measured so
far on this set: plain hybrid matches BM25's top-source accuracy
(44/48, against TF-IDF's 43/48), and hybrid + stemming reaches 47/48
(0.979) with the highest mean keyword coverage (0.854) and 43 of 48
answerable questions passed — more than any single retriever. The two
retrievers make partly different mistakes, and fusion keeps the chunk
both of them rank highly. On refusal it is the worst row in the table,
and honestly so: 0/12 refused. That is not a tuning failure, it is what
RRF scores are. RRF keeps only ranks and discards match strength, so a
question matching one stray word ("city") still has a rank-1 chunk in
both lists and scores the maximum 2/61 = 0.0328 — the same as a strong
many-word match, and *higher* than the weakest answerable question's
top score (0.0323 plain, 0.032 with stemming). The diagnostic sweep the
script prints shows the cliff: refusal stays 0.000 at every threshold
up to 0.032, then at 0.033 (just above 2/61) everything is refused and
the set scores 12/60. No threshold on the fused score can separate the
groups, and none was tuned or adopted. So hybrid + stemming is the
ranking winner and a refusal non-starter on its own: adopting it needs
refusal evidence from outside the fused score — a minimum
matched-term/coverage rule, or a threshold on one underlying
retriever's score — calibrated on held-out questions, then judged on
fresh questions. Until then it stays opt-in and TF-IDF stays default.
The 40/60 and 43/60 headlines must not be compared with the other rows'
pass counts, because those rows include refusals at their thresholds
and the hybrid rows refuse nothing; top-source accuracy and keyword
coverage are the fair columns.

**Fresh held-out questions (measured 2026-12-30).** All changes above
were measured on the same 60 questions, which flatters them. So the
identical benchmark was run on 24 fresh questions
(`evals/fresh_questions.json`, `python3 evals/run_fresh.py`) written
after those changes and used for no tuning; thresholds stayed exactly
where the 60-question work left them. Result: ranking generalises —
TF-IDF, BM25, stemming and hybrid all rank the right document first
for 18/18 answerable fresh questions (hashed dense 16/18) — and the
refusal weakness is real, not a quirk of the tuning set: TF-IDF and
hybrid refuse only 1/6 fresh unanswerable questions. BM25 at its
diagnostic 3.0 threshold (read off the old set, so still not adopted)
refuses 5/6 fresh and passes 22/24, the best fresh headline; that is
the first held-out evidence that a BM25 threshold in that region may
be genuinely calibrated rather than overfit, and calibrating it
properly is the next step. Honest limits: 24 questions is small, the
same author wrote both sets, and one fresh answerable question (Python
`*args`/`**kwargs`) fails keyword coverage for most retrievers — right
document, weak composed answer.

The hashed dense retriever still **loses**, though by less than on the old
30-question set (25/30 vs 30/30 then; 39/60 vs 42/60 now). Both
retrievers fail the same six answerable questions, which points at the
shared parts — chunking and the extractive answerer — rather than either
retriever. The dense retriever's clearest weakness is refusal: it refused
none of the 12 unanswerable questions, because shared character fragments
with unrelated chunks inflate similarity. TF-IDF is barely better on
refusal at this threshold (2/12, see the Evals section), and for both
retrievers the answerable and unanswerable score ranges now overlap
outright, so **no refusal threshold** can separate the two groups for
either retriever on this set. Two honest reasons the hashed vectors
trail: they have no IDF weighting, so common fragments count as much as
rare informative words; and without training there is no semantics to
rescue a question whose words differ from the document's.

So the conclusion is not "dense retrieval is worse" — it is "dense vectors without a trained embedding model are worse than TF-IDF here." The next step is a real semantic model (sentence-transformers locally, or the OpenAI path above once verified with a key) run through this same benchmark. Caveats: six documents, 27 chunks, questions written alongside those documents, and a shared 0.08 threshold even though the two retrievers' score scales differ — the numbers compare these implementations on this set, nothing more.

## Roadmap

- [x] Chunking, TF-IDF retrieval, cited answers, refusal on weak evidence
- [x] FastAPI service + React UI
- [ ] PDF upload and parsing
- [x] Dense retrieval path (hashed n-gram vectors, not semantic) benchmarked against TF-IDF — TF-IDF wins on this set, see above
- [ ] Real semantic embeddings (sentence-transformers, or OpenAI path verified with a key) through the same benchmark
- [ ] Verify the backend Docker image build/run
- [x] CI: backend tests + evals on push/PR (GitHub Actions)
- [ ] LLM-generated answers grounded in retrieved chunks
- [x] Evals: 60-question test set (paraphrase, scenario, off-topic, near-miss) with retrieval/answer/refusal scoring and a threshold sweep (see `evals/`)
- [x] Failure investigation: all 18 misses sorted by cause (`evals/failure_analysis.py`) — refusal 10, wrong document 5, weak answer 3
- [x] BM25 retriever from scratch, benchmarked one-change-at-a-time (top-source 44/48 vs TF-IDF 43/48; threshold not yet calibrated, TF-IDF stays default)
- [x] Stemming from scratch, measured separately (top-source 43→46/48 TF-IDF, 44→46/48 BM25; refusal unchanged, stays opt-in)
- [x] Hybrid retrieval (RRF over TF-IDF + BM25), measured separately: top-source 44/48 plain, 47/48 with stemming — best ranking on this set — but refusal 0/12, because rank-based RRF scores cannot carry a refusal threshold; stays opt-in until refusal uses separate evidence calibrated on held-out questions
- [x] Fix refusal at corpus scale: matched-term rule N=2 measured on dev set, frozen, judged once on locked set (refusals 6/15→11/15, answerable 15/15), adopted 2027-01-01
- [x] Stateless /ask (document + question together, no cross-visitor leakage), size limits, env-based CORS/API URL
- [x] UI: sample button, matched-word highlighting, refusal reason, loading/error states, .txt/.md upload
- [x] Final score on fresh questions never used for tuning (23/24 with adopted rule)

## What I learned

- Why chunk overlap matters for answers that cross boundaries
- How IDF weighting makes rare, informative terms dominate retrieval
- Why a refusal path matters more than a confident wrong answer
- How to measure retrieval, answering, and refusal separately with a fixed question set instead of judging by impressions
- That a perfect eval score on a tiny corpus can hide a broken refusal path: growing from 3 documents/6 chunks to 6 documents/27 chunks and paraphrasing the questions dropped refusal accuracy from 6/6 to 2/12, because single stray word matches clear a threshold calibrated on the small corpus
- That "dense" alone buys nothing: hashed n-gram vectors without IDF or training scored worse than TF-IDF (39/60 vs 42/60) and their answerable/unanswerable score ranges overlap, so no refusal threshold can fix them — the value of dense retrieval comes from the trained embedding model, not the vector shape
- That stemming fixes word-form mismatches ("chunking" vs "chunks") and measurably improves ranking, but creates matches for near-miss questions too, so refusal does not improve — a fix for one failure bucket is not a fix for another
- That hybrid fusion fixes ranking, not refusal: RRF over TF-IDF + BM25 (with stemming) ranked the right document first for 47/48 answerable questions, the best measured here, yet refused 0/12 unanswerable ones — because a rank-based score gives a one-stray-word match the same maximum 2/61 as a strong match, so refusal needs evidence the fused score throws away
- That sorting failures by cause changes the fix order: 10 of 18 misses were refusal failures and 5 of those matched exactly one stray word, so the threshold/score-scale problem mattered more than ranking — and that BM25's summed per-term scores separate single-word matches (~2–3) from real multi-term matches (≥5.53) in a way cosine similarity cannot, while still not separating near-miss questions
- That counting distinct matched terms is refusal evidence cosine throws away: on the dev set every answerable question's top chunk matched ≥2 terms while 9 of 12 unanswerable ones matched exactly 1, so an N=2 rule would lift refusals 2/12 → 9/12 with no answerable passes lost — and that a dev-set win like that is exactly what must not be adopted until held-out questions confirm it
