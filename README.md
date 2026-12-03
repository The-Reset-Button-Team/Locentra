# Offline Semantic Search over Personal Notes and PDF Documents

**Proposed research title:** A Privacy-Preserving Offline Hybrid Semantic Retrieval System for Heterogeneous Personal Documents.

This repository implements the system described in the supplied research blueprint. It is a local-first search application for PDF, TXT and Markdown documents. After dependencies and model files are installed, normal ingestion, indexing and search are designed to run without cloud embedding APIs, cloud OCR or a cloud vector database.

## 1. Architecture

```text
Local PDF / TXT / Markdown
          |
          v
PyMuPDF text extraction + optional local Tesseract OCR
          |
          v
Page / heading / section metadata
          |
          v
Fixed / sentence / heading-aware chunking
          |
          +--------------------------+
          |                          |
          v                          v
Local E5 passage embeddings       BM25 lexical index
          |                          |
          v                          |
FAISS inner-product index            |
          |                          |
          +------------+-------------+
                       |
                       v
                Reciprocal Rank Fusion
                       |
                       v
            Optional local cross-encoder
                       |
                       v
          Filename / page / section passages
                       |
                       v
                 Streamlit UI

Optional research branches:
- HyDE: local LLM -> hypothetical passage -> dense retrieval + original-query BM25 -> RRF
- Local RAG: retrieved passages -> local LLM -> answer with source labels
```

## 2. Features

- PDF, TXT, Markdown ingestion.
- Page-aware PDF extraction and Markdown heading metadata.
- Optional local OCR for scanned/low-text PDF pages.
- Fixed, sentence-boundary and heading-aware chunking.
- E5 query/passage prefixes and normalized embeddings.
- Local FAISS HNSW inner-product ANN index by default (`FAISS_INDEX_TYPE=hnsw`), with exact `IndexFlatIP` available via `FAISS_INDEX_TYPE=flat`.
- Exact NumPy inner-product fallback for small local corpora when FAISS is unavailable.
- BM25 using `rank_bm25`, with a small Okapi fallback for minimal environments.
- RRF rank fusion and optional local cross-encoder reranking.
- SQLite metadata and cached chunk embeddings.
- SHA-256 change detection plus deterministic chunk IDs; unchanged chunks retain cached embeddings when a document changes.
- Folder watcher and deleted-file pruning.
- File type and filename filters.
- Page/section/source metadata in results and PDF page preview in the UI.
- Optional local HyDE and source-grounded RAG.
- Evaluation metrics: Precision@K, Recall@K, MRR and graded nDCG@K.
- Query-level bootstrap confidence intervals and paired bootstrap comparisons.
- Resource benchmark: build time, query latency, RSS, model size, SQLite/index/vector storage.
- Chunking and embedding-dimension experiment scripts.

## 3. Requirements

- Python 3.11 or 3.12 recommended; use a Python version supported by the pinned FAISS, PyTorch and Sentence Transformers wheels for your operating system.
- Local storage for source documents, indexes and model weights.
- For OCR: Tesseract executable plus Python OCR dependencies.
- For dense retrieval: a locally downloaded E5 model.
- For reranking: a locally downloaded cross-encoder.
- For RAG/HyDE: a locally downloaded causal language model and `requirements-rag.txt`.

## 4. Installation

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

Install the application:

```bash
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
cp .env.example .env  # Windows: copy .env.example .env
```

Download E5 once while online:

```bash
python scripts/download_model.py
```

The default model is `intfloat/e5-base-v2` (768-dimensional). Set `EMBEDDING_MODEL` and `EMBEDDING_MODEL_PATH` together if selecting another compatible E5-family model.

### OCR

Install Tesseract separately, then:

```bash
pip install -r requirements-ocr.txt
```

Example Ubuntu installation:

```bash
sudo apt-get install tesseract-ocr
```

The application invokes OCR only when the OCR option is enabled and a PDF page has too little native text. OCR language data must be installed for each requested language. See the official [PyMuPDF OCR documentation](https://pymupdf.readthedocs.io/en/latest/ocr/index.html).

### Optional reranker

```bash
python scripts/download_reranker.py
```

The downloaded cross-encoder is stored under `models/reranker`.

### Optional local RAG / HyDE

```bash
pip install -r requirements-rag.txt
```

Download a compatible causal language model while online:

```bash
python scripts/download_local_llm.py --repo-id YOUR-APPROVED-MODEL-REPO --target models/local-llm
```

At runtime, the project uses `local_files_only=True`. Pass that local directory with `--model` or `--hyde-model`. Check the model license and hardware requirements before downloading or redistributing any weights.

## 5. Run the application

```bash
streamlit run app/main.py
```

Upload files or place them in `data/documents/` and use the indexing control.

CLI alternatives:

```bash
python -m app.cli doctor
python -m app.cli index --folder data/documents --prune
python -m app.cli search "What is the purpose of cache memory?"
python -m app.cli search "TCP acknowledgements" --file-type pdf --top-k 10
python -m app.cli watch --folder data/documents --interval 5
python -m app.cli delete "lecture-notes.pdf"
```

## 6. Offline operation and privacy

1. Install packages and download all required model weights while online.
2. Confirm `MODEL_LOCAL_ONLY=true` (the default).
3. Confirm model paths exist locally with `python -m app.cli doctor`. Before the first model-backed index is built, `doctor` is expected to report `ready_for_search: False`.
4. Disconnect networking and test indexing/search on a test copy of your documents.
5. Verify no application-level network calls are made during normal retrieval.
6. Keep query logging disabled; this project does not persist query history.
7. Treat source documents and SQLite/index files as private data and protect local disk backups.

Model installation is the only expected online preparation step. Local model loading fails clearly if the required model directory is absent; it does not silently download weights during search.

## 7. Incremental indexing

The SQLite `embeddings` table stores a model fingerprint, vector dimension and vector bytes for each chunk. Deterministic chunk IDs allow unchanged chunks to retain cached vectors when a document changes; only added/changed chunks are embedded. The dense search structure is rebuilt from cached vectors so deleted/changed vectors do not remain searchable. Folder watcher mode prunes files removed from the watched folder.

```bash
python -m app.cli index --folder data/documents --prune
python -m app.cli watch --folder data/documents --interval 5
```

## 8. Research evaluation

The bundled documents are **synthetic smoke-test documents**, not research publications. They validate ingestion and application mechanics only. Do not use them to claim retrieval-quality improvements.

### Create a real corpus and labels

1. Add a representative corpus of personal notes and PDFs.
2. Export passage IDs:

```bash
python -m app.cli export-chunks --output data/evaluation/chunks.jsonl
```

3. Annotate query-to-passage relevance using grades 0–3. Follow `data/evaluation/ANNOTATION_GUIDE.md`.
4. Use a held-out query set and do not tune parameters against the test labels.
5. For chunking ablations, use page-level qrels keys such as `document.pdf::page:12`, or create a separate passage-level annotation for each chunking strategy.

### Core retrieval comparison

```bash
python -m app.cli evaluate --qrels data/evaluation/qrels.jsonl --output experiments/evaluation.json
```

Optional reranking and HyDE:

```bash
python -m app.cli evaluate --qrels data/evaluation/qrels.jsonl --reranker-model models/reranker\npython -m app.cli evaluate --qrels data/evaluation/qrels.jsonl --fusion weighted --alpha 0.25
# Repeat with alpha 0, 0.25, 0.5, 0.75 and 1 for the weighted-fusion ablation.
python -m app.cli evaluate --qrels data/evaluation/qrels.jsonl --hyde-model models/local-llm
```

### Chunking and dimension ablations

```bash
python scripts/benchmark_chunking.py --qrels data/evaluation/qrels-page-level.jsonl
python scripts/benchmark_dimensions.py --dimensions 768,512,256,128 --qrels data/evaluation/qrels.jsonl\npython scripts/benchmark_devices.py --qrels data/evaluation/qrels.jsonl\npython scripts/benchmark_models.py --models models/e5-base-v2,models/other-e5-model --qrels data/evaluation/qrels.jsonl\npython scripts/benchmark_corpus_sizes.py --limits 10,25,50 --qrels data/evaluation/qrels.jsonl
```

Dimension truncation is an experimental ablation, not a guarantee that the model was trained with Matryoshka representations. Only dimensions no larger than the selected model's native output are supported.

### Resource benchmark

```bash
python -m app.cli benchmark --queries data/evaluation/benchmark_queries.txt --repeats 5
```

Report quality and system costs separately. Record hardware, OS, Python version, model revision, chunk size, overlap, retrieval parameters, corpus hashes and query-set version.

## 9. Tests

```bash
pytest -q
python -m compileall -q app scripts tests
python -m app.cli doctor
```

The test report distinguishes unit tests and deterministic test doubles from actual model-backed integration tests. Real E5/FAISS/reranker/RAG execution must be run on a machine with those dependencies and weights installed.

## 10. Research limitations and claims

The repository is an implementation of a known retrieval architecture. It does not claim to invent E5, FAISS, BM25, RRF, cross-encoders or HyDE. A defensible paper contribution must come from a clearly stated research question and controlled, reproducible experiments on a genuine annotated corpus.

No retrieval-quality results are included as facts until measured. Patentability is a separate legal and prior-art question and is not implied by software completion.

## 11. Key technical references

- E5: https://arxiv.org/abs/2212.03533
- HyDE: https://aclanthology.org/2023.acl-long.99/
- Matryoshka Representation Learning: https://arxiv.org/abs/2205.13147
- BEIR: https://arxiv.org/abs/2104.08663
- FAISS getting started: https://github.com/facebookresearch/faiss/wiki/Getting-started
- PyMuPDF OCR: https://pymupdf.readthedocs.io/en/latest/ocr/index.html
