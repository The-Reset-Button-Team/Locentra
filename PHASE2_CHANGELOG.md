### Phase 2 implementation

- Added optional page-level local OCR integration for low-text PDF pages using Tesseract.
- Added optional local cross-encoder reranking and a one-time model download helper.
- Added Recall@K, Precision@K, MRR and nDCG@K evaluation against manually annotated JSONL relevance judgments.
- Added BM25/dense/hybrid comparisons and latency/resource benchmark reporting.
- Added chunk export for preparing relevance labels, CLI commands, Streamlit controls, and tests.

Run `python -m app.cli export-chunks` before preparing qrels. See README.md for the full procedure.
