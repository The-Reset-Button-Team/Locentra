"""Unlabeled system-cost benchmark. Does not produce retrieval-quality claims."""
import json
import platform
import time
from pathlib import Path
import psutil
import numpy as np

from app.config import FAISS_PATH, DB_PATH, INDEX_DIR, MODEL_PATH
from app.index.store import connect, all_chunks
from app.embeddings.encoder import LocalEncoder
from app.retrieval.bm25 import BM25Retriever
from app.evaluation.runner import _dense_retriever
from app.indexing import rebuild_dense_index
from app.retrieval.fusion import reciprocal_rank_fusion


def _size(path):
    path = Path(path)
    if path.is_file():
        return path.stat().st_size
    if path.exists():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return 0


def run_benchmark(queries, output_path, repeats=3):
    con = connect()
    try:
        chunks = all_chunks(con)
    finally:
        con.close()
    if not chunks:
        raise RuntimeError("No indexed chunks. Index documents before benchmarking.")
    encoder = LocalEncoder()
    process = psutil.Process()
    t0 = time.perf_counter()
    rebuild_dense_index(encoder)
    dense_build_seconds = time.perf_counter() - t0
    dense = _dense_retriever(chunks, encoder)
    t0 = time.perf_counter()
    bm25 = BM25Retriever(chunks)
    bm25_build_seconds = time.perf_counter() - t0
    measurements = {"bm25": [], "dense": [], "hybrid": []}
    for query in queries:
        for _ in range(repeats):
            total_started = time.perf_counter()
            t = time.perf_counter()
            bm = bm25.search(query, 50)
            measurements["bm25"].append((time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            de = dense.search(encoder.encode_query(query), 50)
            measurements["dense"].append((time.perf_counter() - t) * 1000)
            reciprocal_rank_fusion(de, bm, top_k=10)
            measurements["hybrid"].append((time.perf_counter() - total_started) * 1000)

    def summary(values):
        return {"mean_ms": float(np.mean(values)), "p50_ms": float(np.percentile(values, 50)),
                "p95_ms": float(np.percentile(values, 95))}
    report = {
        "metadata": {
            "python": platform.python_version(), "platform": platform.platform(),
            "query_count": len(queries), "repeats": repeats, "indexed_chunks": len(chunks),
            "process_rss_mb": process.memory_info().rss / 1024**2,
            "cpu_count": psutil.cpu_count(),
            "system_memory_total_mb": psutil.virtual_memory().total / 1024**2,
            "system_memory_available_mb": psutil.virtual_memory().available / 1024**2,
            "faiss_index_bytes": _size(FAISS_PATH),
            "numpy_vector_cache_bytes": _size(INDEX_DIR / "dense_vectors.npy"),
            "sqlite_bytes": _size(DB_PATH), "embedding_model_bytes": _size(MODEL_PATH),
            "dense_index_build_seconds": dense_build_seconds,
            "bm25_index_build_seconds": bm25_build_seconds,
            "faiss_index_type": json.loads((INDEX_DIR / "index_metadata.json").read_text()).get("faiss_index_type")
                if (INDEX_DIR / "index_metadata.json").exists() else "not_available"
        },
        "latency": {name: summary(values) for name, values in measurements.items()}
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
