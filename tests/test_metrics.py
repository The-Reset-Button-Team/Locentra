from app.evaluation.metrics import precision_at_k, recall_at_k, reciprocal_rank, ndcg_at_k

def result(cid): return ({"id": cid}, 1.0)

def test_ranked_metrics():
    results = [result("a"), result("x"), result("b")]
    qrels = {"a": 3, "b": 1, "c": 2}
    assert precision_at_k(results, qrels, 3) == 2/3
    assert recall_at_k(results, qrels, 3) == 2/3
    assert reciprocal_rank(results, qrels) == 1.0
    assert 0 < ndcg_at_k(results, qrels, 3) <= 1

def test_no_relevant_results():
    assert recall_at_k([result("x")], {"a": 1}, 5) == 0
    assert reciprocal_rank([result("x")], {"a": 1}) == 0
    assert ndcg_at_k([result("x")], {"a": 1}, 5) == 0
