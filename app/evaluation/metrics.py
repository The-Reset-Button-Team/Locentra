"""Standard ranked-retrieval metrics for graded relevance judgments."""
import math


def _relevance_map(relevant):
    if isinstance(relevant, dict):
        return {str(k): max(0.0, min(3.0, float(v))) for k, v in relevant.items()}
    return {str(item): 1.0 for item in (relevant or [])}


def _relevance(item, rel):
    chunk = item[0]
    cid = str(chunk.get("id", chunk.get("chunk_id")))
    if cid in rel:
        return rel[cid]
    filename, page = chunk.get("filename"), chunk.get("page")
    if filename and page is not None:
        return rel.get(f"{filename}::page:{page}", rel.get(filename, 0.0))
    return rel.get(str(filename), 0.0)


def precision_at_k(results, relevant, k=10):
    if k <= 0:
        raise ValueError("k must be positive")
    rel = _relevance_map(relevant)
    return sum(1 for item in results[:k] if _relevance(item, rel) > 0) / k


def recall_at_k(results, relevant, k=10):
    if k <= 0:
        raise ValueError("k must be positive")
    rel = _relevance_map(relevant)
    total = sum(1 for score in rel.values() if score > 0)
    return sum(1 for item in results[:k] if _relevance(item, rel) > 0) / total if total else 0.0


def reciprocal_rank(results, relevant):
    rel = _relevance_map(relevant)
    for rank, item in enumerate(results, 1):
        if _relevance(item, rel) > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(results, relevant, k=10):
    if k <= 0:
        raise ValueError("k must be positive")
    rel = _relevance_map(relevant)
    gains = [_relevance(item, rel) for item in results[:k]]
    dcg = sum((2 ** gain - 1) / math.log2(rank + 1) for rank, gain in enumerate(gains, 1))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** gain - 1) / math.log2(rank + 1) for rank, gain in enumerate(ideal, 1))
    return dcg / idcg if idcg else 0.0


def evaluate_query(results, relevant, k=10):
    # Page-level qrels are used for chunking ablations; collapse duplicate chunks
    # from one source page before scoring so one page cannot inflate recall.
    if isinstance(relevant, dict) and any("::page:" in str(key) for key in relevant):
        seen, unique = set(), []
        for item in results:
            chunk = item[0]
            key = f"{chunk.get('filename')}::page:{chunk.get('page')}"
            if key not in seen:
                seen.add(key)
                unique.append(item)
        results = unique
    return {
        f"precision@{k}": precision_at_k(results, relevant, k),
        f"recall@{k}": recall_at_k(results, relevant, k),
        "mrr": reciprocal_rank(results, relevant),
        f"ndcg@{k}": ndcg_at_k(results, relevant, k)
    }


def bootstrap_mean_ci(values, confidence=0.95, n_boot=2000, seed=17):
    """Percentile bootstrap CI over query-level metric values."""
    import numpy as np
    values = np.asarray(list(values), dtype=float)
    if values.size == 0:
        return {"mean": None, "ci_low": None, "ci_high": None}
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_boot, values.size), replace=True).mean(axis=1)
    alpha = 1 - confidence
    return {
        "mean": float(values.mean()),
        "ci_low": float(np.quantile(samples, alpha / 2)),
        "ci_high": float(np.quantile(samples, 1 - alpha / 2))
    }
