# Test and validation report — Offline Semantic Search

## Environment
- Python: 3.13.5
- PyMuPDF, NumPy, Pillow, pytesseract and psutil available.
- Tesseract executable available at `/usr/bin/tesseract`.
- Not installed in this execution environment: `faiss-cpu`, `sentence-transformers`, `rank-bm25`, `streamlit`, `transformers`.
- PyTorch is installed, but Transformers is not.
- The E5 and cross-encoder model weights are not present.

## Automated tests
- `pytest -q`: **19 passed**.
- Python AST syntax validation: all project Python files parsed successfully.
- `python -m compileall -q app scripts tests`: passed.
- `python -m app.cli --help`: passed.

## Full bundled corpus ingestion smoke test
The application ingestion/chunking/indexing control flow was run over the bundled synthetic corpus using a deterministic test encoder (not E5) and NumPy fallback (not FAISS).

| Measurement | Result |
|---|---:|
| Files scanned | 56 |
| PDF files | 50 |
| TXT files | 3 |
| Markdown files | 3 |
| PDF pages | 100 |
| Chunks | 115 |
| Test-double vectors persisted | 115 |
| SQLite integrity | `ok` |
| Foreign-key violations | 0 |
| Hybrid smoke query | 5 results returned |

This confirms the file parsing, chunk creation, SQLite persistence, deterministic-vector plumbing, BM25 fallback, NumPy dense search and RRF path can work together. It does **not** confirm E5 embeddings or FAISS behavior.

## Additional tests
- OCR: generated a scanned PDF image and verified Tesseract extracted the phrase `cache memory`; record extraction mode was `ocr`.
- Incremental indexing: new document, unchanged skip, modified document, deletion, cached vector retention and one-chunk re-embedding on a one-chunk edit were tested with a deterministic encoder. Model identity/fingerprint, chunking configuration and OCR mode are included in re-index decisions. Folder pruning and watcher stop behavior were also tested.
- BM25: lexical match test passed using the local Okapi fallback because `rank_bm25` is not installed here.
- Dense retrieval: NumPy inner-product fallback test passed.
- RRF and weighted fusion: unit tests passed.
- Evaluation metrics: Precision@K, Recall@K, MRR, nDCG@K and page-level de-duplication tests passed.
- SQLite: schema migration, integrity and foreign-key tests passed.

## Packaged sample corpus database
The release includes a portable SQLite metadata index for 56 synthetic documents and 115 chunks. It intentionally has no embedding vectors and blank content hashes. On the first model-backed indexing run, files are reprocessed using the installed E5 tokenizer and actual embeddings are generated. The `doctor` command therefore reports `ready_for_search: False` until setup/indexing is completed.

## Not verified in this environment
- Real E5 model loading, tokenization and embedding generation.
- Actual FAISS HNSW/Flat index construction and search.
- The `rank_bm25` package implementation.
- Cross-encoder reranking with downloaded weights.
- Streamlit browser interaction.
- Local LLM generation, HyDE and RAG.
- Full network-disabled search using real local model weights.
- Retrieval-quality metrics on human-annotated real documents.
- CPU/GPU, corpus-scale and embedding-dimension experiments.

## Reproduction after installation

```bash
pip install -r requirements-dev.txt
python scripts/download_model.py
python -m app.cli index --folder data/documents --prune
python -m app.cli doctor
streamlit run app/main.py
```

For OCR, install Tesseract and `requirements-ocr.txt`. For reranking, run `scripts/download_reranker.py`. For local RAG/HyDE, install `requirements-rag.txt` and download a compatible local causal LM using `scripts/download_local_llm.py`.

To test no-network operation after model setup:

```bash
python scripts/offline_smoke_test.py --query "What is the purpose of cache memory?"
```

## Research integrity
The bundled corpus is generated teaching content. It is not a collection of peer-reviewed publications. No retrieval accuracy, superiority, significance or patent novelty claim is made. Such claims require real corpus data, human relevance judgments, reproducible experiments and prior-art review.
