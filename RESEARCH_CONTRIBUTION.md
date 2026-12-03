# Candidate research contribution

## Defensible contribution based on the current blueprint

Design and systematically evaluate an offline hybrid retrieval system for heterogeneous personal documents that preserves page/section provenance and combines local dense retrieval, lexical BM25, rank fusion and optional reranking while measuring retrieval quality and local resource costs.

This contribution is primarily an empirical systems study. It should not be presented as a new embedding architecture or a novel retrieval algorithm.

## Stronger experimental angle to investigate

Study whether a resource-aware local retrieval pipeline can preserve retrieval effectiveness while reducing the cost of re-indexing changing personal document collections. The implementation now supports deterministic chunk identity and cached embeddings, enabling a controlled comparison of:
- full rebuild versus changed-chunk re-embedding;
- fixed, sentence and heading-aware chunking;
- dense, BM25 and hybrid retrieval;
- HNSW versus exact FAISS Flat indexing;
- CPU versus GPU embedding;
- optional reranking and HyDE.

A research contribution is established only if controlled experiments demonstrate a meaningful and reproducible result. The proposed angle is a hypothesis, not a proven novelty claim.
