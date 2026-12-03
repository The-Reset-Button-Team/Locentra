"""Compare fixed, sentence and heading-aware chunking using page-level relevance labels.

For fair chunking comparisons, qrels should use source keys like
'lecture.pdf::page:12' rather than chunk IDs, because chunk IDs change when chunking changes.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np

from app.config import DOCUMENTS_DIR, CHUNK_TOKENS, CHUNK_OVERLAP
from app.ingestion.loaders import load_document, SUPPORTED
from app.chunking.chunker import chunk_records
from app.embeddings.encoder import LocalEncoder
from app.retrieval.dense import DenseRetriever
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.fusion import reciprocal_rank_fusion
from app.evaluation.qrels import load_qrels
from app.evaluation.metrics import evaluate_query, bootstrap_mean_ci


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qrels", default="data/evaluation/qrels-page-level.jsonl")
    parser.add_argument("--output", default="experiments/chunking_comparison.json")
    args = parser.parse_args()
    qrels = load_qrels(args.qrels)
    records = []
    for path in sorted(p for p in DOCUMENTS_DIR.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED):
        doc_records = load_document(path, ocr=False)
        records.append((path, doc_records))
    encoder = LocalEncoder()
    report = {"systems": {}, "judgment_unit": "filename::page:N",
              "note": "Page-level judgments permit fair comparison across changing chunk IDs; passage-level relabeling is preferable."}
    for strategy in ("fixed", "sentence", "heading"):
        chunks = []
        for path, doc_records in records:
            chunks.extend(chunk_records(doc_records, str(path), path.name,
                                        CHUNK_TOKENS, CHUNK_OVERLAP, strategy=strategy, tokenizer=encoder.tokenizer))
        if not chunks:
            continue
        embed_started = time.perf_counter()
        vectors = encoder.encode_passages([c["text"] for c in chunks])
        embed_seconds = time.perf_counter() - embed_started
        dense = DenseRetriever(chunks, vectors=vectors)
        lexical = BM25Retriever(chunks)
        rows, latencies = [], []
        for row in qrels:
            t = time.perf_counter()
            de = dense.search(encoder.encode_query(row["query"]), 50)
            bm = lexical.search(row["query"], 50)
            fused = reciprocal_rank_fusion(de, bm, top_k=10)
            latencies.append((time.perf_counter() - t) * 1000)
            rows.append(evaluate_query(fused, row["relevant"], 10))
        report["systems"][strategy] = {
            "chunks": len(chunks), "embedding_seconds": embed_seconds,
            "mean_latency_ms": float(np.mean(latencies)),
            "metrics": {name: bootstrap_mean_ci([r[name] for r in rows]) for name in rows[0]}
        }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
