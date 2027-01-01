# Demo video script (under 90 seconds)

`demo.webm` is a silent screen recording of the real app running
locally (17 seconds): sample answer, refusal, known failure.
Record your voice over it, or re-record on the live link with this
script. Do not claim anything the screen does not show.

1. **Answer with citation (0-30s):** "This is RAG from Scratch. I load
   a sample document and ask why an inner function can still use
   variables from the function that created it. The answer is picked
   from the document itself - no LLM - and the source chunk is cited
   with the matched words highlighted."
2. **Refusal (30-55s):** "Now I ask the capital of France, which the
   document does not cover. Instead of guessing, it refuses and shows
   why: the evidence was too weak. Refusal is measured separately -
   on a locked test set it correctly refused 11 of 15 unanswerable
   questions."
3. **Known failure (55-85s):** "It still fails sometimes. This
   gardening document does not mention blueberries, but the question
   shares the words soil and need, so it answers anyway. That failure
   is published in the repo, not hidden."
4. **Close (85-90s):** "Chunking, TF-IDF, BM25, hybrid fusion and the
   refusal rule are all built from scratch and measured on dev, fresh
   and locked question sets."
