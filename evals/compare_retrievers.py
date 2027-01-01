"""Benchmark: TF-IDF vs dense retrieval on the same 60-question eval set.

Everything except the retriever is held fixed -- same sample documents,
same chunking (180/40), same extractive answerer, same refusal threshold
(0.08), same scoring as ``evals/run_evals.py`` -- so the only variable is
how chunks are represented and matched:

- TF-IDF: sparse word vectors with IDF weighting (``app.embeddings``).
- BM25: classic keyword ranking with term-frequency saturation and
  document-length normalisation (``app.bm25``). Its scores are unbounded,
  so the 0.08 cosine threshold does not apply; the row below uses a
  diagnostic threshold from a sweep on this same set, which is labelled
  as such because choosing it here and judging it here would overfit.
  The threshold-free comparison is top-source accuracy.
- Hybrid (change 3): TF-IDF + BM25 rankings fused by reciprocal rank
  fusion (``app.hybrid``, k=60), measured plain and with stemming so each
  change stays a separate variable. RRF scores are rank-based -- a
  one-stray-word match ranked first by both retrievers scores the same
  2/61 as a strong many-word match -- so there is no honest refusal
  threshold on the RRF score. The hybrid rows therefore use threshold
  0.0 (answer whenever either retriever finds any match; refuse only on
  no match at all) and refusal is reported as measured, not tuned. A
  diagnostic sweep below shows the cliff any RRF threshold would hit.
  The fair comparison for hybrid is top-source accuracy.
- Hashed dense: fixed 512-dim dense vectors from signed hashing of word
  unigrams/bigrams and character 3-5-grams (``app.dense``). This is NOT
  a semantic embedding model; it is an offline, deterministic stand-in
  that exercises the dense-retrieval path.
- OpenAI embeddings (optional): only run when ``OPENAI_API_KEY`` is set.
  Real semantic embeddings, but this path is unverified (no key was
  available when written) and its refusal threshold is uncalibrated
  (``OPENAI_MIN_SCORE`` env var, default 0.25, because semantic cosine
  scores run higher than TF-IDF scores).

Besides the eval summary, the report shows the lowest top score among
answerable questions and the highest top score among unanswerable ones.
If those overlap, no refusal threshold can separate the two groups for
that retriever on this set -- which is itself a finding.

Run from the repository root:

    python3 evals/compare_retrievers.py
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "evals"))

from app.bm25 import BM25Index  # noqa: E402
from app.dense import HashedDenseIndex, OpenAIEmbeddingIndex  # noqa: E402
from app.embeddings import TfidfIndex  # noqa: E402
from app.hybrid import HybridIndex  # noqa: E402
from app.rag import RagEngine  # noqa: E402
from run_evals import run_evals  # noqa: E402

REFUSAL_THRESHOLD = 0.08
# Diagnostic only: picked from the sweep printed by main(), on this same
# question set. Not adopted as a production threshold; that needs
# held-out questions the threshold was never tuned on.
BM25_DIAGNOSTIC_THRESHOLD = 3.0
BM25_SWEEP_THRESHOLDS = (0.5, 1.5, 2.5, 3.0, 4.0, 5.0)
# Not a calibrated threshold: 0.0 means "answer on any match, refuse only
# when neither retriever matches anything". RRF scores encode rank, not
# match strength (max 2/61 at k=60), so no value separates answerable
# from unanswerable questions; see hybrid_threshold_sweep().
HYBRID_NO_THRESHOLD = 0.0
HYBRID_SWEEP_THRESHOLDS = (0.0, 0.016, 0.025, 0.032, 0.033)


def build_engine(index, min_score: float, sample_dir: Path) -> RagEngine:
    engine = RagEngine(index=index, min_score=min_score, min_matched_terms=0)  # pure retriever comparison
    for path in sorted(sample_dir.glob("*.md")):
        engine.add_document(path.name, path.read_text(encoding="utf-8"))
    return engine


def benchmark(name: str, index, min_score: float,
              questions: list[dict], sample_dir: Path) -> dict:
    start = time.perf_counter()
    engine = build_engine(index, min_score, sample_dir)
    build_seconds = time.perf_counter() - start

    start = time.perf_counter()
    report = run_evals(engine, questions)
    ask_seconds = time.perf_counter() - start

    # Raw top-1 scores (before the refusal threshold) per group.
    answerable_tops, unanswerable_tops = [], []
    for question in questions:
        hits = engine.index.search(question["question"], top_k=1)
        top = hits[0][1] if hits else 0.0
        group = answerable_tops if question["expected_source"] else unanswerable_tops
        group.append(top)

    return {
        "name": name,
        "min_score": min_score,
        "summary": report["summary"],
        "failures": [row["question"] for row in report["rows"] if not row["passed"]],
        "min_answerable_top": round(min(answerable_tops), 4) if answerable_tops else None,
        "max_unanswerable_top": round(max(unanswerable_tops), 4) if unanswerable_tops else None,
        "chunks": len(engine.chunks),
        "build_ms": round(build_seconds * 1000, 1),
        "mean_ask_ms": round(ask_seconds * 1000 / len(questions), 2) if questions else 0.0,
    }


def compare(questions: list[dict], sample_dir: Path,
            include_openai: bool | None = None) -> list[dict]:
    """Run the benchmark. ``include_openai=None`` means: if a key is set."""
    results = [
        benchmark("TF-IDF (sparse)", TfidfIndex(), REFUSAL_THRESHOLD,
                  questions, sample_dir),
        benchmark("BM25 (diagnostic threshold, see sweep)", BM25Index(),
                  BM25_DIAGNOSTIC_THRESHOLD, questions, sample_dir),
        # Change 2 in the fix sequence: stemming alone, same thresholds
        # as each baseline, so stemming is the only variable.
        benchmark("TF-IDF + stemming", TfidfIndex(stem=True),
                  REFUSAL_THRESHOLD, questions, sample_dir),
        benchmark("BM25 + stemming (diagnostic threshold)", BM25Index(stem=True),
                  BM25_DIAGNOSTIC_THRESHOLD, questions, sample_dir),
        # Change 3: hybrid RRF, plain then with stemming. Threshold 0.0
        # is "no refusal threshold" (see HYBRID_NO_THRESHOLD), so the
        # refusal column is measured honestly, not tuned on this set.
        benchmark("Hybrid RRF TF-IDF+BM25 (no refusal threshold)",
                  HybridIndex(), HYBRID_NO_THRESHOLD, questions, sample_dir),
        benchmark("Hybrid RRF + stemming (no refusal threshold)",
                  HybridIndex(stem=True), HYBRID_NO_THRESHOLD,
                  questions, sample_dir),
        benchmark("Hashed dense 512-d (not semantic)", HashedDenseIndex(dim=512),
                  REFUSAL_THRESHOLD, questions, sample_dir),
    ]
    if include_openai is None:
        include_openai = bool(os.environ.get("OPENAI_API_KEY"))
    if include_openai:
        threshold = float(os.environ.get("OPENAI_MIN_SCORE", "0.25"))
        results.append(benchmark(
            "OpenAI embeddings (unverified, uncalibrated threshold)",
            OpenAIEmbeddingIndex(), threshold, questions, sample_dir))
    return results


def bm25_threshold_sweep(questions: list[dict], sample_dir: Path) -> list[dict]:
    """BM25 pass/refusal trade-off across thresholds (diagnostic).

    BM25 scores are unbounded, so there is no pre-calibrated threshold to
    reuse. This sweep shows what each candidate threshold would trade
    off; it must not be read as "the best row is the BM25 score", because
    that row was chosen on the same questions used to judge it.
    """
    engine = build_engine(BM25Index(), BM25_DIAGNOSTIC_THRESHOLD, sample_dir)
    sweep = []
    for threshold in BM25_SWEEP_THRESHOLDS:
        engine.min_score = threshold
        summary = run_evals(engine, questions)["summary"]
        sweep.append({"threshold": threshold, "passed": summary["passed"],
                      "questions": summary["questions"],
                      "source_accuracy": summary["source_accuracy"],
                      "refusal_accuracy": summary["refusal_accuracy"]})
    return sweep


def hybrid_threshold_sweep(questions: list[dict], sample_dir: Path) -> list[dict]:
    """Hybrid pass/refusal across RRF-score thresholds (diagnostic).

    Expected shape, from the maths rather than tuning: RRF scores cluster
    just under the 2/61 maximum for both answerable and unanswerable
    questions (both have a rank-1 chunk in each list), so refusal stays
    near zero until the threshold passes 2/61, where everything is
    refused. That cliff is the finding: refusal for a hybrid needs
    separate evidence, not a threshold on the fused score.
    """
    engine = build_engine(HybridIndex(), HYBRID_NO_THRESHOLD, sample_dir)
    sweep = []
    for threshold in HYBRID_SWEEP_THRESHOLDS:
        engine.min_score = threshold
        summary = run_evals(engine, questions)["summary"]
        sweep.append({"threshold": threshold, "passed": summary["passed"],
                      "questions": summary["questions"],
                      "source_accuracy": summary["source_accuracy"],
                      "refusal_accuracy": summary["refusal_accuracy"]})
    return sweep


def format_markdown(results: list[dict]) -> str:
    lines = [
        "| Retriever | Passed | Top-source accuracy | Mean keyword coverage "
        "| Refusal accuracy | Min answerable top score | Max unanswerable top score |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for result in results:
        s = result["summary"]
        lines.append(
            f"| {result['name']} | {s['passed']} / {s['questions']} "
            f"| {s['source_accuracy']:.3f} | {s['mean_keyword_coverage']:.3f} "
            f"| {s['refusal_accuracy']:.3f} | {result['min_answerable_top']} "
            f"| {result['max_unanswerable_top']} |")
    return "\n".join(lines)


def main() -> int:
    questions = json.loads((ROOT / "evals" / "questions.json").read_text(encoding="utf-8"))
    results = compare(questions, ROOT / "data" / "sample")
    print(format_markdown(results))
    print()
    for result in results:
        print(f"{result['name']}: threshold={result['min_score']} "
              f"build={result['build_ms']} ms, "
              f"mean ask={result['mean_ask_ms']} ms/question "
              f"(timings are machine-dependent, corpus is "
              f"{result['chunks']} chunks)")
        if result["failures"]:
            print("  failed questions:")
            for question in result["failures"]:
                print(f"    - {question}")
        else:
            print("  failed questions: none")
    print("\nBM25 refusal-threshold sweep (diagnostic only; the best row "
          "was chosen on this same set, so it is not a fair headline "
          "score and no threshold is adopted yet):")
    for row in bm25_threshold_sweep(questions, ROOT / "data" / "sample"):
        print(f"threshold={row['threshold']:.1f}  passed={row['passed']} / "
              f"{row['questions']}  source_accuracy={row['source_accuracy']}  "
              f"refusal_accuracy={row['refusal_accuracy']}")
    print("\nHybrid RRF refusal-threshold sweep (diagnostic only; RRF "
          "scores are rank-based, max 2/61 = 0.0328, so this shows the "
          "cliff rather than a threshold to adopt -- none is adopted):")
    for row in hybrid_threshold_sweep(questions, ROOT / "data" / "sample"):
        print(f"threshold={row['threshold']:.3f}  passed={row['passed']} / "
              f"{row['questions']}  source_accuracy={row['source_accuracy']}  "
              f"refusal_accuracy={row['refusal_accuracy']}")
    if not os.environ.get("OPENAI_API_KEY"):
        print("\nOpenAI embeddings row skipped: OPENAI_API_KEY is not set. "
              "That path is unverified against the live API.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
