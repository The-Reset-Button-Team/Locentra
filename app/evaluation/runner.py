"""Reproducible evaluation of BM25, dense, hybrid, reranked and HyDE systems."""
import json
import os
import platform
import time
from pathlib import Path
import numpy as np

from app.config import FAISS_PATH, MAPPING_PATH, INDEX_DIR, RRF_K
from app.embeddings.encoder import LocalEncoder
from app.index.store import connect, all_chunks, load_index_mapping
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.dense import DenseRetriever
from app.retrieval.fusion import reciprocal_rank_fusion, weighted_score_fusion
from app.evaluation.metrics import evaluate_query, bootstrap_mean_ci
from app.evaluation.qrels import load_qrels


def _dense_retriever(chunks, encoder):
    mapping = load_index_mapping(MAPPING_PATH)
    by_id = {c["id"]: c for c in chunks}
    if mapping and all(cid in by_id for cid in mapping):
        ordered = [by_id[cid] for cid in mapping]
        try:
            import faiss
            if FAISS_PATH.exists():
                return DenseRetriever(ordered, index=faiss.read_index(str(FAISS_PATH)))
        except ImportError:
            pass
        vector_path = INDEX_DIR / "dense_vectors.npy"
        if vector_path.exists():
            return DenseRetriever(ordered, vectors=np.load(vector_path))
    return DenseRetriever(chunks, vectors=encoder.encode_passages([c["text"] for c in chunks]))


def _paired_bootstrap_difference(a, b, n_boot=5000, seed=23):
    """CI for mean paired difference a-b, resampling queries as paired units."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) != len(b) or not len(a):
        return {"mean_difference": None, "ci_low": None, "ci_high": None}
    diff = a - b
    rng = np.random.default_rng(seed)
    samples = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    return {"mean_difference": float(diff.mean()),
            "ci_low": float(np.quantile(samples, .025)),
            "ci_high": float(np.quantile(samples, .975))}


def run_evaluation(qrels_path, output_path, k=10, reranker=None, encoder=None,
                   hyde_model_path=None, fusion="rrf", alpha=0.5):
    if fusion not in {"rrf", "weighted"}:
        raise ValueError("fusion must be rrf or weighted")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    judgments = load_qrels(qrels_path)
    con = connect()
    try:
        chunks = all_chunks(con)
    finally:
        con.close()
    if not chunks:
        raise RuntimeError("No indexed chunks. Index documents before evaluation.")
    encoder = encoder or LocalEncoder()
    dense = _dense_retriever(chunks, encoder)
    lexical = BM25Retriever(chunks)
    methods = ["bm25", "dense", "hybrid"]
    if reranker:
        methods.append("hybrid_reranker")
    if hyde_model_path:
        methods.append("hyde_hybrid")
        from app.local_generation import LocalGenerator, hypothetical_document
        hyde_generator = LocalGenerator(hyde_model_path)
    accum = {name: [] for name in methods}
    latencies = {name: [] for name in methods}

    for judgment in judgments:
        query, relevant = judgment["query"], judgment["relevant"]
        t = time.perf_counter()
        bm = lexical.search(query, max(50, k))
        bm_elapsed = time.perf_counter() - t
        latencies["bm25"].append(bm_elapsed)
        t = time.perf_counter()
        de = dense.search(encoder.encode_query(query), max(50, k))
        dense_elapsed = time.perf_counter() - t
        latencies["dense"].append(dense_elapsed)
        t = time.perf_counter()
        hy = (weighted_score_fusion(de, bm, alpha=alpha, top_k=max(50, k))
              if fusion == "weighted" else reciprocal_rank_fusion(de, bm, k=RRF_K, top_k=max(50, k)))
        hybrid_elapsed = bm_elapsed + dense_elapsed + (time.perf_counter() - t)
        latencies["hybrid"].append(hybrid_elapsed)
        outputs = {"bm25": bm, "dense": de, "hybrid": hy}
        if reranker:
            t = time.perf_counter()
            outputs["hybrid_reranker"] = reranker.rerank(query, hy, top_k=k)
            latencies["hybrid_reranker"].append(hybrid_elapsed + time.perf_counter() - t)
        if hyde_model_path:
            t = time.perf_counter()
            hypothetical = hypothetical_document(query, hyde_generator)
            hde = dense.search(encoder.encode_query(hypothetical), max(50, k))
            outputs["hyde_hybrid"] = reciprocal_rank_fusion(
                hde, bm, k=RRF_K, top_k=max(50, k))
            latencies["hyde_hybrid"].append(bm_elapsed + time.perf_counter() - t)
        for name in methods:
            accum[name].append(evaluate_query(outputs[name], relevant, k))

    report = {
        "metadata": {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "queries": len(judgments), "indexed_chunks": len(chunks), "k": k,
            "python": platform.python_version(), "platform": platform.platform(),
            "embedding_model_path": os.getenv("EMBEDDING_MODEL_PATH", "models/e5-base-v2"),
            "faiss_index_bytes": FAISS_PATH.stat().st_size if FAISS_PATH.exists() else 0,
            "evaluation_unit": "query-level macro average", "fusion": fusion, "alpha": alpha if fusion == "weighted" else None,
            "confidence_interval": "95% percentile bootstrap over query-level scores"
        },
        "systems": {}, "paired_comparisons": {}
    }
    for name in methods:
        rows = accum[name]
        metric_names = list(rows[0])
        report["systems"][name] = {
            metric: {
                **bootstrap_mean_ci([row[metric] for row in rows]),
                "mean_query_latency_ms": float(1000 * np.mean(latencies[name]))
            } for metric in metric_names
        }
        report["systems"][name]["latency"] = {
            "mean_ms": float(1000 * np.mean(latencies[name])),
            "p50_ms": float(1000 * np.percentile(latencies[name], 50)),
            "p95_ms": float(1000 * np.percentile(latencies[name], 95))
        }
    for baseline_index, baseline in enumerate(methods):
        for candidate in methods[baseline_index + 1:]:
            for metric in accum[baseline][0]:
                report["paired_comparisons"][f"{candidate}_minus_{baseline}_{metric}"] = _paired_bootstrap_difference(
                    [row[metric] for row in accum[candidate]],
                    [row[metric] for row in accum[baseline]])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
