"""Evaluate E5 embedding truncation dimensions against manually labeled qrels."""
import argparse
import json
import time
from pathlib import Path
import numpy as np

from app.config import INDEX_DIR
from app.embeddings.encoder import LocalEncoder
from app.index.store import connect, all_chunks
from app.retrieval.dense import DenseRetriever
from app.evaluation.qrels import load_qrels
from app.evaluation.metrics import evaluate_query, bootstrap_mean_ci


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dimensions", default="768,512,256,128")
    parser.add_argument("--qrels", default="data/evaluation/qrels.jsonl")
    parser.add_argument("--output", default="experiments/dimension_comparison.json")
    args = parser.parse_args()
    qrels = load_qrels(args.qrels)
    con = connect()
    try:
        chunks = all_chunks(con)
    finally:
        con.close()
    if not chunks:
        raise RuntimeError("Index documents first")
    requested = [int(x) for x in args.dimensions.split(",")]
    report = {"method": "E5 vector truncation; validate model support and treat as an ablation",
              "systems": {}, "limitations": "Truncation dimensions are not necessarily Matryoshka-trained; accuracy must be measured."}
    for dim in requested:
        started = time.perf_counter()
        try:
            encoder = LocalEncoder(truncate_dim=dim)
        except ValueError as exc:
            report["systems"][str(dim)] = {"status": "unsupported", "reason": str(exc)}
            continue
        vectors = encoder.encode_passages([c["text"] for c in chunks])
        build_seconds = time.perf_counter() - started
        retriever = DenseRetriever(chunks, vectors=vectors)
        metric_rows, query_times = [], []
        for row in qrels:
            t = time.perf_counter()
            ranked = retriever.search(encoder.encode_query(row["query"]), 10)
            query_times.append((time.perf_counter() - t) * 1000)
            metric_rows.append(evaluate_query(ranked, row["relevant"], 10))
        metric_names = metric_rows[0].keys()
        report["systems"][str(dim)] = {
            "status": "evaluated",
            "dimension": int(vectors.shape[1]),
            "vector_cache_bytes": int(vectors.nbytes),
            "index_build_and_embedding_seconds": build_seconds,
            "mean_query_latency_ms": float(np.mean(query_times)),
            "metrics": {name: bootstrap_mean_ci([m[name] for m in metric_rows]) for name in metric_names}
        }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
