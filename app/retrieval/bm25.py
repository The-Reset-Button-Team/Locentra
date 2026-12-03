import math
import re
from collections import Counter


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\w.-]+", text.lower(), flags=re.UNICODE)


class _BM25Fallback:
    """Small Okapi BM25 implementation used only when rank_bm25 is unavailable."""
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.corpus = corpus
        self.k1, self.b = k1, b
        self.tf = [Counter(doc) for doc in corpus]
        self.lengths = [len(doc) for doc in corpus]
        self.avgdl = sum(self.lengths) / max(1, len(self.lengths))
        n = len(corpus)
        df = Counter(term for doc in self.tf for term in doc)
        self.idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def get_scores(self, query):
        scores = []
        for tf, dl in zip(self.tf, self.lengths):
            score = 0.0
            for term in query:
                freq = tf.get(term, 0)
                if freq:
                    denom = freq + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1))
                    score += self.idf.get(term, 0) * freq * (self.k1 + 1) / denom
            scores.append(score)
        return scores


class BM25Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        corpus = [tokenize(c["text"]) for c in chunks]
        try:
            from rank_bm25 import BM25Okapi
            self.model = BM25Okapi(corpus) if corpus else None
        except ImportError:
            self.model = _BM25Fallback(corpus) if corpus else None

    def search(self, query: str, top_k: int = 50):
        if not self.model:
            return []
        scores = self.model.get_scores(tokenize(query))
        ranked = sorted(enumerate(scores), key=lambda x: (-x[1], x[0]))
        return [(self.chunks[i], float(score)) for i, score in ranked[:top_k] if score > 0]
