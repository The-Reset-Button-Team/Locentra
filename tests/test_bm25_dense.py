import numpy as np
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.dense import DenseRetriever


def test_bm25_returns_lexical_match():
    chunks = [{"id":"a","text":"cache memory stores data"},
              {"id":"b","text":"TCP network protocol"}]
    results = BM25Retriever(chunks).search("cache memory", 2)
    assert results and results[0][0]["id"] == "a"


def test_dense_numpy_fallback():
    chunks = [{"id":"a","text":"a"}, {"id":"b","text":"b"}]
    vectors = np.array([[1.,0.],[0.,1.]], dtype="float32")
    results = DenseRetriever(chunks, vectors=vectors).search(np.array([[0.,1.]], dtype="float32"), 1)
    assert results[0][0]["id"] == "b"
