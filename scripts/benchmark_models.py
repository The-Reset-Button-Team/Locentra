"""Compare locally available sentence-transformer models on the same qrels."""
import argparse
import json
import time
from pathlib import Path
import numpy as np

from app.index.store import connect, all_chunks
from app.embeddings.encoder import LocalEncoder
from app.retrieval.dense import DenseRetriever
from app.evaluation.qrels import load_qrels
from app.evaluation.metrics import evaluate_query, bootstrap_mean_ci


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", required=True,
                        help="Comma-separated local model directories; all must be downloaded first")
    parser.add_argument("--qrels", default="data/evaluation/qrels.jsonl")
    parser.add_argument("--output", default="experiments/model_comparison.json")
    args = parser.parse_args()
    qrels = load_qrels(args.qrels)
    con = connect()
    try:
        chunks = all_chunks(con)
    finally:
        con.close()
    if not chunks:
        raise RuntimeError("Index documents first")
    report = {"systems": {}, "note": "Models are loaded from local paths; keep corpus and qrels fixed."}
    for model_path in [p.strip() for p in args.models.split(",") if p.strip()]:
        encoder = LocalEncoder(model_path=model_path)
        t0 = time.perf_counter()
        vectors = encoder.encode_passages([c["text"] for c in chunks])
        build_seconds = time.perf_counter() - t0
        retriever = DenseRetriever(chunks, vectors=vectors)
        rows, latency = [], []
        for row in qrels:
            t0 = time.perf_counter()
            ranked = retriever.search(encoder.encode_query(row["query"]), 10)
            latency.append((time.perf_counter() - t0) * 1000)
            rows.append(evaluate_query(ranked, row["relevant"], 10))
        report["systems"][model_path] = {
            "dimension": int(vectors.shape[1]), "vector_bytes": int(vectors.nbytes),
            "embedding_build_seconds": build_seconds, "mean_query_latency_ms": float(np.mean(latency)),
            "metrics": {name: bootstrap_mean_ci([m[name] for m in rows]) for name in rows[0]}
        }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
