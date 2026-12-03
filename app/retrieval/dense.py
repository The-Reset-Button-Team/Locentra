import numpy as np


class DenseRetriever:
    def __init__(self, chunks, vectors=None, index=None):
        self.chunks = chunks
        self.index = index
        self.vectors = None
        if self.index is None and vectors is not None and len(vectors):
            vectors = np.asarray(vectors, dtype="float32")
            self.vectors = vectors
            try:
                import faiss
                self.index = faiss.IndexFlatIP(vectors.shape[1])
                self.index.add(vectors)
            except ImportError:
                # Exact cosine/inner-product fallback for tests and small corpora.
                self.index = None

    def search(self, query_vector, top_k=50):
        if not self.chunks:
            return []
        q = np.asarray(query_vector, dtype="float32").reshape(1, -1)
        if self.index is not None:
            scores, ids = self.index.search(q, min(top_k, len(self.chunks)))
            return [(self.chunks[int(i)], float(s)) for s, i in zip(scores[0], ids[0])
                    if 0 <= i < len(self.chunks)]
        if self.vectors is None:
            return []
        scores = (self.vectors @ q.T).reshape(-1)
        ids = np.argsort(-scores, kind="stable")[:top_k]
        return [(self.chunks[int(i)], float(scores[int(i)])) for i in ids]
