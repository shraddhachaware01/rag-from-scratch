# RAG Notes

Retrieval-augmented generation, or RAG, answers questions by first retrieving relevant passages from a document collection and then composing an answer grounded in those passages. Grounding the answer in retrieved text reduces hallucination compared with answering from model memory alone.

Chunking splits a long document into smaller pieces so that retrieval can return the specific passage that matches a question instead of the whole document. Overlapping chunks repeat some words at the boundary so that an idea crossing the boundary still appears whole in at least one chunk. Chunks that are too large dilute the matching signal, while chunks that are too small may lose the context needed to answer.

TF-IDF represents each chunk as a sparse vector where rare informative words receive higher weight than common words. Cosine similarity compares the angle between a question vector and a chunk vector, so chunks sharing rare words with the question score highest. Dense embeddings from neural models can match meaning even when the exact words differ, which TF-IDF cannot do.

A refusal threshold is a minimum similarity score below which the system says it does not know instead of guessing. A threshold that is too low lets weak unrelated chunks produce confident wrong answers, while a threshold that is too high refuses questions the documents could actually answer. Citations show which chunk each part of the answer came from so a reader can verify the answer against the source.

Evaluation of a RAG system measures retrieval and answering separately, for example whether the top retrieved chunk came from the expected document and whether unanswerable questions are refused. A fixed question set with expected sources makes it possible to compare changes, such as a new chunk size or threshold, with measured numbers instead of impressions.

A vector database stores embeddings and searches them with approximate nearest neighbour indexes so that searching millions of chunks stays fast. Approximation trades a small amount of recall for a large speed gain compared with comparing against every vector. Metadata stored beside each vector lets a search filter by source, date, or access level before ranking.

Hybrid search combines keyword retrieval such as BM25 with dense embedding retrieval and merges the two ranked lists. Keyword search is strong on exact names, codes, and rare terms, while dense search is strong when the question uses different words from the document. Combining both usually beats either one alone on mixed question sets.

Reranking takes the top candidates from a fast first retrieval stage and reorders them with a slower, more accurate model that reads the question and each passage together. Because reranking only scores a short candidate list, its extra cost stays manageable. A good reranker can push the truly relevant passage to the top even when first stage retrieval ranked it fifth.

Recall at k measures whether at least one relevant chunk appears in the top k retrieved results, regardless of its exact position. Mean reciprocal rank rewards putting the first relevant chunk as high as possible, so it punishes systems that bury the right passage at rank four. Both metrics judge retrieval alone and say nothing about whether the final answer is correct.

Query rewriting transforms a vague or conversational user question into a clearer standalone search query before retrieval. Expanding abbreviations and resolving pronouns such as it or that one are common rewriting steps. A bad rewrite can also drift away from what the user actually asked, so rewrites should be evaluated rather than assumed helpful.

Grounding instructions tell a generating model to answer only from the supplied passages and to say when the passages do not contain the answer. Even with grounding instructions, generated answers can hallucinate details that sound plausible but appear nowhere in the retrieved text. Checking each claim against its citation is how a reader catches those unsupported details.

Chunk size is a trade-off between precision and context, because small chunks match questions sharply but may omit the surrounding explanation. Larger chunks carry more context but also more unrelated text that dilutes the match. The right size depends on the documents and should be chosen by measuring retrieval on a fixed question set.
