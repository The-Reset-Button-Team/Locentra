# Final research report template

## Title
A Privacy-Preserving Offline Hybrid Semantic Retrieval System for Heterogeneous Personal Documents

## Abstract
[Write only after experiments. Include objective, dataset, systems compared, metrics and measured findings.]

## 1. Introduction
Problem, motivation, scope and contributions.

## 2. Related Work
Use the verified literature matrix. Compare dense, lexical, sparse, hybrid and reranking research.

## 3. Research Gap and Questions
State the gap narrowly. Include RQ1–RQ6 from the project blueprint.

## 4. System Design
Architecture, document ingestion, OCR, structure extraction, chunking, E5, FAISS, BM25, RRF, reranker, incremental indexing and privacy design.

## 5. Experimental Method
Corpus provenance and hashes, query construction, relevance grading, annotator protocol, hardware, software versions, parameters and reproducibility.

## 6. Results
Populate the tables below with measured outputs only.

| System | Recall@10 | MRR | nDCG@10 | Mean latency | RAM | Index size |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | — | — | — | — | — | — |
| Dense E5 | — | — | — | — | — | — |
| Hybrid RRF | — | — | — | — | — | — |
| Hybrid + reranker | — | — | — | — | — | — |
| HyDE + hybrid | — | — | — | — | — | — |

## 7. Ablation Studies
Chunking, embedding model/dimension, fusion, reranking, HyDE, CPU/GPU and corpus scale.

## 8. Discussion
Explain results, trade-offs, error cases, confidence intervals and comparison with prior work.

## 9. Privacy and Offline Verification
Describe model setup, network-disabled test procedure, data handling and limitations.

## 10. Threats to Validity
Corpus representativeness, query bias, annotator agreement, model selection, hardware dependence and limited sample size.

## 11. Conclusion
Answer each research question from measured evidence.

## 12. Limitations and Future Work

## References
Use the required citation style and verified bibliographic records.

## Appendix
Configuration files, corpus manifest, qrels schema, per-query metrics and reproducibility instructions.
