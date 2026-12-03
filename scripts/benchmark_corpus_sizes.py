"""Compare dense, BM25 and hybrid retrieval at several corpus sizes."""
import argparse
import json
import time
from pathlib import Path
import numpy as np

from app.index.store import connect, all_chunks
from app.embeddings.encoder import LocalEncoder
from app.retrieval.dense import DenseRetriever
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.fusion import reciprocal_rank_fusion
from app.evaluation.qrels import load_qrels
from app.evaluation.metrics import evaluate_query, bootstrap_mean_ci


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limits", default="10,25,50", help="Maximum number of documents per run")
    parser.add_argument("--qrels", default="data/evaluation/qrels.jsonl")
    parser.add_argument("--output", default="experiments/corpus_scale_comparison.json")
    args = parser.parse_args()
    qrels = load_qrels(args.qrels)
    con = connect()
    try:
        chunks = all_chunks(con)
    finally:
        con.close()
    if not chunks:
        raise RuntimeError("Index documents first")
    filenames = sorted({c["filename"] for c in chunks})
    encoder = LocalEncoder()
    report = {"systems": {}, "note": "Each run uses the first N sorted filenames; ensure qrels include relevant items in each subset."}
    for limit in [int(x) for x in args.limits.split(",")]:
        selected_names = set(filenames[:limit])
        subset = [c for c in chunks if c["filename"] in selected_names]
        if not subset:
            continue
        t0 = time.perf_counter()
        vectors = encoder.encode_passages([c["text"] for c in subset])
        dense_build_seconds = time.perf_counter() - t0
        t0 = time.perf_counter()
        lexical = BM25Retriever(subset)
        bm25_build_seconds = time.perf_counter() - t0
        dense = DenseRetriever(subset, vectors=vectors)
        metric_rows = {"bm25": [], "dense": [], "hybrid": []}
        query_latency = {"bm25": [], "dense": [], "hybrid": []}
        for row in qrels:
            t0 = time.perf_counter()
            bm = lexical.search(row["query"], 50)
            query_latency["bm25"].append((time.perf_counter()-t0)*1000)
            t0 = time.perf_counter()
            de = dense.search(encoder.encode_query(row["query"]), 50)
            query_latency["dense"].append((time.perf_counter()-t0)*1000)
            t0 = time.perf_counter()
            hy = reciprocal_rank_fusion(de, bm, top_k=10)
            query_latency["hybrid"].append((time.perf_counter()-t0)*1000)
            for name, results in (("bm25",bm),("dense",de),("hybrid",hy)):
                metric_rows[name].append(evaluate_query(results,row["relevant"],10))
        report["systems"][str(limit)] = {
            "documents": len(selected_names), "chunks": len(subset),
            "vector_bytes": int(vectors.nbytes),
            "dense_build_seconds": dense_build_seconds,
            "bm25_build_seconds": bm25_build_seconds,
            "systems": {
                name: {
                    "latency_mean_ms": float(np.mean(query_latency[name])),
                    "latency_p95_ms": float(np.percentile(query_latency[name],95)),
                    "metrics": {metric: bootstrap_mean_ci([r[metric] for r in rows]) for metric in rows[0]}
                } for name, rows in metric_rows.items()
            }
        }
    out = Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
