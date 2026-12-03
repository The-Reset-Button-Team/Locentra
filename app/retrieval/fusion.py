def _chunk_id(chunk):
    return chunk["id"] if "id" in chunk else chunk["chunk_id"]


def reciprocal_rank_fusion(*ranked_lists, k: int = 60, top_k: int = 50):
    """Fuse ranked lists using stable chunk IDs; scores need not share a scale."""
    scores, objects = {}, {}
    for ranked in ranked_lists:
        for rank, (chunk, _score) in enumerate(ranked, start=1):
            cid = _chunk_id(chunk)
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            objects[cid] = chunk
    ordered = sorted(scores, key=lambda cid: (-scores[cid], cid))[:top_k]
    return [(objects[cid], scores[cid]) for cid in ordered]


def weighted_score_fusion(dense_results, lexical_results, alpha: float = 0.5, top_k: int = 50):
    """Min-max normalize each channel independently, then combine with alpha."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    scores, objects = {}, {}
    for results, weight in ((dense_results, alpha), (lexical_results, 1 - alpha)):
        if not results or weight == 0:
            continue
        values = [float(score) for _, score in results]
        lo, hi = min(values), max(values)
        for chunk, raw in results:
            cid = _chunk_id(chunk)
            normalized = (float(raw) - lo) / (hi - lo) if hi > lo else 1.0
            scores[cid] = scores.get(cid, 0.0) + weight * normalized
            objects[cid] = chunk
    ordered = sorted(scores, key=lambda cid: (-scores[cid], cid))[:top_k]
    return [(objects[cid], scores[cid]) for cid in ordered]
