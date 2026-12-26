# RAG Notes

Retrieval-augmented generation, or RAG, answers questions by first retrieving relevant passages from a document collection and then composing an answer grounded in those passages. Grounding the answer in retrieved text reduces hallucination compared with answering from model memory alone.

Chunking splits a long document into smaller pieces so that retrieval can return the specific passage that matches a question instead of the whole document. Overlapping chunks repeat some words at the boundary so that an idea crossing the boundary still appears whole in at least one chunk. Chunks that are too large dilute the matching signal, while chunks that are too small may lose the context needed to answer.

TF-IDF represents each chunk as a sparse vector where rare informative words receive higher weight than common words. Cosine similarity compares the angle between a question vector and a chunk vector, so chunks sharing rare words with the question score highest. Dense embeddings from neural models can match meaning even when the exact words differ, which TF-IDF cannot do.

A refusal threshold is a minimum similarity score below which the system says it does not know instead of guessing. A threshold that is too low lets weak unrelated chunks produce confident wrong answers, while a threshold that is too high refuses questions the documents could actually answer. Citations show which chunk each part of the answer came from so a reader can verify the answer against the source.

Evaluation of a RAG system measures retrieval and answering separately, for example whether the top retrieved chunk came from the expected document and whether unanswerable questions are refused. A fixed question set with expected sources makes it possible to compare changes, such as a new chunk size or threshold, with measured numbers instead of impressions.
