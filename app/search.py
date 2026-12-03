import numpy as np
from app.config import (TOP_K, RRF_K, FAISS_PATH, MAPPING_PATH, INDEX_DIR,
                        DENSE_CANDIDATES, LEXICAL_CANDIDATES)
from app.index.store import connect, all_chunks, load_index_mapping
from app.embeddings.encoder import LocalEncoder
from app.retrieval.dense import DenseRetriever
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.fusion import reciprocal_rank_fusion


def search(query: str, top_k: int = TOP_K, encoder=None, reranker=None,
           file_types=None, filename_contains: str | None = None,
           strategy: str | None = None, dense_query: str | None = None):
    if not query or not query.strip():
        return []
    con = connect()
    try:
        chunks = all_chunks(con)
    finally:
        con.close()
    if file_types:
        allowed = {("." + x.lower().lstrip(".")) for x in file_types}
        chunks = [c for c in chunks if c["source_type"] in allowed]
    if filename_contains:
        term = filename_contains.casefold()
        chunks = [c for c in chunks if term in c["filename"].casefold()]
    if strategy:
        chunks = [c for c in chunks if c.get("chunk_strategy") == strategy]
    if not chunks:
        return []
    encoder = encoder or LocalEncoder()
    mapping = load_index_mapping(MAPPING_PATH)
    by_id = {chunk["id"]: chunk for chunk in chunks}
    dense_results = []
    if mapping and all(cid in by_id for cid in mapping):
        dense_chunks = [by_id[cid] for cid in mapping]
        try:
            import faiss
            if FAISS_PATH.exists():
                dense = DenseRetriever(dense_chunks, index=faiss.read_index(str(FAISS_PATH)))
                dense_results = dense.search(encoder.encode_query(dense_query or query), DENSE_CANDIDATES)
        except ImportError:
            pass
        vectors_path = INDEX_DIR / "dense_vectors.npy"
        if not dense_results and vectors_path.exists():
            vectors = np.load(vectors_path)
            dense = DenseRetriever(dense_chunks, vectors=vectors)
            dense_results = dense.search(encoder.encode_query(dense_query or query), DENSE_CANDIDATES)
    if not dense_results:
        # If the persisted index is absent or filtered, compute only the selected corpus.
        vectors = encoder.encode_passages([c["text"] for c in chunks])
        dense_results = DenseRetriever(chunks, vectors=vectors).search(
            encoder.encode_query(dense_query or query), DENSE_CANDIDATES)
    lexical_results = BM25Retriever(chunks).search(query, LEXICAL_CANDIDATES)
    fused = reciprocal_rank_fusion(dense_results, lexical_results, k=RRF_K,
                                   top_k=max(top_k, DENSE_CANDIDATES, LEXICAL_CANDIDATES))
    if reranker:
        return reranker.rerank(query, fused, top_k=top_k)
    return fused[:top_k]
