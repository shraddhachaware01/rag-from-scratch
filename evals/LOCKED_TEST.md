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
