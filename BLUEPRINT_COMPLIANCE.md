# Blueprint compliance matrix

This matrix distinguishes implemented code from verified execution and research evidence. "Implemented" does not mean the model-backed path has been executed in this environment.

| Blueprint requirement | Implementation location | Current evidence / status |
|---|---|---|
| PDF, TXT and Markdown ingestion | `app/ingestion/loaders.py` | Implemented; 50 generated PDFs + 6 notes parsed in corpus smoke test |
| Preserve page, heading and section | `loaders.py`, `chunker.py`, SQLite schema | Implemented heuristically; needs validation on diverse real PDFs |
| Local OCR for scanned PDFs | `loaders.py`, `requirements-ocr.txt` | Tesseract smoke test passed on a generated scanned PDF |
| Structure-aware chunking | `app/chunking/chunker.py` | Fixed, sentence and heading strategies; model-tokenizer aware when E5 is installed; unit tests passed |
| E5 local embeddings with query/passage prefixes | `app/embeddings/encoder.py` | Implemented with local-only loading; actual E5 weights unavailable here |
| Local FAISS vector index | `app/indexing.py`, `app/retrieval/dense.py` | HNSW ANN default / Flat exact option; real FAISS unavailable here; NumPy fallback tested |
| BM25 lexical retrieval | `app/retrieval/bm25.py` | `rank_bm25` path implemented; native Okapi fallback tested because package unavailable |
| RRF hybrid fusion | `app/retrieval/fusion.py`, `app/search.py` | Implemented; unit and smoke tests passed |
| Weighted score fusion ablation | `fusion.py`, `app/evaluation/runner.py` | Implemented; unit test passed; no real qrels run |
| Optional local cross-encoder | `app/retrieval/reranker.py` | Implemented; reranker package/weights not available for execution |
| Page-aware result display | `app/search.py`, `app/main.py` | Implemented; Streamlit UI not launched in this environment |
| SHA-256 incremental indexing | `app/indexing.py` | Implemented; new/unchanged/modified/deleted cases tested with deterministic encoder |
| Chunk-level embedding reuse | `chunker.py`, `indexing.py`, SQLite `embeddings` | Deterministic chunk IDs preserve unchanged chunk vectors; one-chunk edit and folder-prune tests passed |
| Deleted-file pruning / watcher | `indexing.py` | Implemented; delete path unit-tested; long-running watcher not stress-tested |
| SQLite metadata and vector provenance | `app/index/store.py` | Schema, migration and integrity tests passed |
| Precision@K, Recall@K, MRR, nDCG@K | `app/evaluation/metrics.py` | Unit tests passed |
| Annotated relevance judgments | `app/evaluation/qrels.py`, `ANNOTATION_GUIDE.md` | Schema/validation implemented; real judgments not supplied |
| Bootstrap confidence intervals | `app/evaluation/metrics.py`, `runner.py` | Implemented; no real experiment run |
| BM25 vs dense vs hybrid evaluation | `app/evaluation/runner.py` | Implemented; actual E5/FAISS evaluation blocked by missing dependencies/weights |
| Chunking ablation | `scripts/benchmark_chunking.py` | Implemented; requires page-level human qrels and local E5 |
| Embedding dimension/model ablation | `scripts/benchmark_dimensions.py`, `benchmark_models.py` | Implemented; requires local model weights and qrels |
| CPU vs GPU comparison | `scripts/benchmark_devices.py` | Implemented; requires local E5 and CUDA for GPU branch |
| Small vs larger corpus comparison | `scripts/benchmark_corpus_sizes.py` | Implemented; requires qrels and local E5 |
| Resource measurements | `app/evaluation/benchmark.py` | Implemented; not run with actual E5/FAISS |
| Offline operation | local-only model loading, `offline_smoke_test.py` | Design implemented; network-blocked test not run with actual model weights |
| Optional HyDE | `app/local_generation.py`, `app/evaluation/runner.py` | Implemented; no local LLM weights available for execution |
| Optional local RAG with source labels | `app/rag.py` | Implemented; no local LLM weights available for execution |
| Streamlit productization | `app/main.py` | Implemented; Streamlit not installed, UI not launched |
| Literature matrix | `LITERATURE_MATRIX.md`, `references.bib` | Ten 2022+ candidate works and one 2021 evaluation background source verified bibliographically/abstract-level; full-paper reading still required |
| Final report | `FINAL_REPORT_TEMPLATE.md` | Template provided; empirical results intentionally blank |

## Current blockers to full research compliance

1. Install `requirements-dev.txt` on a supported Python version and download E5 weights.
2. Build the actual HNSW/FAISS index and verify dense search against the real model.
3. Install and test `rank_bm25` and the cross-encoder model.
4. Launch and manually test Streamlit.
5. Add a genuine, legally usable heterogeneous corpus and manually graded qrels.
6. Run the complete experiment matrix and preserve raw per-query outputs.
7. Read and annotate the ten full research papers.
8. Run the network-blocked offline smoke test with the downloaded local models.
9. Fill the final report using measured results only.

The included 50 PDFs are synthetic test fixtures. They demonstrate ingestion and chunking mechanics, not research validity.
