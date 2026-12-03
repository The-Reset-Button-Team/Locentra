"""Compare CPU and CUDA inference where CUDA is available."""
import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
import psutil

from app.config import INDEX_DIR
from app.embeddings.encoder import LocalEncoder
from app.index.store import connect, all_chunks
from app.retrieval.dense import DenseRetriever
from app.evaluation.qrels import load_qrels
from app.evaluation.metrics import evaluate_query, bootstrap_mean_ci


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qrels", default="data/evaluation/qrels.jsonl")
    parser.add_argument("--output", default="experiments/device_comparison.json")
    args = parser.parse_args()
    qrels = load_qrels(args.qrels)
    con = connect()
    try:
        chunks = all_chunks(con)
    finally:
        con.close()
    if not chunks:
        raise RuntimeError("Index documents first")
    devices = ["cpu"]
    try:
        import torch
        if torch.cuda.is_available():
            devices.append("cuda")
    except ImportError:
        pass
    report = {"platform": platform.platform(), "cpu_count": psutil.cpu_count(),
              "systems": {}, "note": "CUDA is included only if available; compare on the same machine."}
    for device in devices:
        encoder = LocalEncoder(device=device)
        try:
            import torch
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        t0 = time.perf_counter()
        vectors = encoder.encode_passages([c["text"] for c in chunks])
        build_seconds = time.perf_counter() - t0
        retriever = DenseRetriever(chunks, vectors=vectors)
        metric_rows, query_ms = [], []
        for row in qrels:
            t0 = time.perf_counter()
            ranked = retriever.search(encoder.encode_query(row["query"]), 10)
            query_ms.append((time.perf_counter() - t0) * 1000)
            metric_rows.append(evaluate_query(ranked, row["relevant"], 10))
        cuda_peak = None
        if device == "cuda":
            import torch
            cuda_peak = int(torch.cuda.max_memory_allocated())
        report["systems"][device] = {
            "embedding_build_seconds": build_seconds,
            "query_latency_mean_ms": float(np.mean(query_ms)),
            "query_latency_p95_ms": float(np.percentile(query_ms, 95)),
            "vector_bytes": int(vectors.nbytes),
            "cuda_peak_allocated_bytes": cuda_peak,
            "metrics": {name: bootstrap_mean_ci([m[name] for m in metric_rows]) for name in metric_rows[0]}
        }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
