# Experimental protocol

## Research questions from the project blueprint
- RQ1: Dense semantic retrieval versus lexical retrieval.
- RQ2: Whether hybrid retrieval improves over dense or lexical alone.
- RQ3: Effect of chunking strategy.
- RQ4: Embedding dimension versus accuracy, storage and latency.
- RQ5: Effect of cross-encoder reranking.
- RQ6: Effect of HyDE on difficult natural-language queries.

## Dataset
Use a genuine heterogeneous local corpus (personal notes, lecture notes, technical PDFs and scanned PDFs). The bundled generated documents are for software smoke tests only. Record each source's SHA-256 hash, type, page count and provenance. Do not include copyrighted or private documents in public releases without permission.

## Query set and judgments
Prepare queries covering:
- paraphrased semantic questions;
- exact technical terminology and identifiers;
- acronyms and abbreviations;
- equations and numerical expressions;
- page-specific questions;
- OCR-derived content.

Use 0–3 graded relevance. Keep a held-out test set. Two annotators should independently judge at least a subset and adjudicate disagreements. Export chunk IDs for passage-level labels. Use page-level labels only for chunking comparisons, and explain the coarser unit.

## Systems
1. BM25
2. Dense E5 + FAISS
3. Dense + BM25 + RRF
4. Hybrid + local cross-encoder
5. HyDE dense query + original-query BM25 + RRF

## Controlled variables
Keep corpus, query set, relevance judgments, top-k, chunk size, overlap, model revision and hardware constant unless that variable is the experimental factor. Record all parameter changes.

## Metrics
- Precision@10
- Recall@10
- MRR
- nDCG@10
- mean, median and p95 query latency
- indexing/embedding construction time
- peak/current RAM
- vector/index bytes
- SQLite bytes
- model directory bytes

## Ablations
- fixed vs sentence vs heading-aware chunks;
- E5 model choices where locally available;
- dimensions 768/512/256/128 only when supported by native model dimension;
- RRF vs weighted score fusion and alpha values 0, .25, .5, .75, 1;
- hybrid vs hybrid + reranker;
- normal retrieval vs HyDE;
- CPU vs GPU where available;
- small vs large corpus.

## Statistical analysis
Report macro averages across queries and query-level 95% bootstrap confidence intervals. Use paired resampling for system comparisons. Report the number of queries and corpus items. Do not claim statistical significance from overlapping/non-overlapping confidence intervals alone without a defined inferential procedure.

## Reproducibility
Save software versions, model identifiers/revisions, hardware, operating system, configuration, corpus manifest, qrels version, random seeds and raw per-query outputs. Do not overwrite prior experiment outputs; version them.
