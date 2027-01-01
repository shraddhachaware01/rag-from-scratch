# Locked test set — frozen before running (1 Jan 2027)

This set exists to judge ONE decision honestly: should the matched-term
refusal rule with **N = 2** be adopted?

- Rule, frozen in writing before any locked question is run: answer
  only if the top chunk clears the TF-IDF threshold (0.08) AND matches
  at least **2 distinct content terms** from the question (same
  `tokenize` as the retriever). N was chosen from the dev set on
  31 Dec 2026 and is not changed after seeing locked results.
- `locked_doc.md` is a new document (home gardening) that was not in
  the corpus when the dev (60) or fresh (24) questions were written.
- `locked_questions.json`: 15 answerable questions about that document
  plus 15 unanswerable questions. None were copied from the dev or
  fresh sets. They are committed BEFORE the rule is run on them.
- Corpus for the locked run: the 6 sample documents plus
  `locked_doc.md`, so unanswerable questions face the full corpus.
- Adoption rule, also frozen: adopt N = 2 only if, versus the
  threshold-only baseline on this locked set, correct refusals
  increase AND answerable questions passed drop by at most 1.
  Otherwise reject it and keep the current behaviour.
- The locked set is run once. Results are published as counts
  (x/15), including failures. Tuning after seeing them would turn
  this into another dev set, so any future change needs a new set.

## Result (run once, 1 Jan 2027, after the commit above)

Corpus: 7 documents / 30 chunks. Reproduce with
`python3 evals/run_locked.py` (the script rebuilds the threshold-only
baseline explicitly, so the numbers stay reproducible now that the
rule is adopted in the app).

| | Passed | Answerable passed | Correct refusals | False answers | False refusals |
|---|---|---|---|---|---|
| Baseline (threshold only) | 21/30 | 15/15 | 6/15 | 9/15 | 0/15 |
| Frozen rule N=2 | 26/30 | 15/15 | 11/15 | 4/15 | 0/15 |

Adoption criteria met (refusals up, answerable passed unchanged), so
**N=2 is adopted** as the default in `RagEngine`. The 4 remaining
false answers matched 2+ stray words (e.g. "soil/need", "first/
hosted"); they stay published, not tuned away. One edge case found by
an existing unit test after adoption: a one-content-word question
("What is a closure?") can only match one term, so it requires that
one term (`min(2, question terms)`). No locked question has one
content term, so locked numbers are unchanged.
