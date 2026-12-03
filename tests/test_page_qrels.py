from app.evaluation.metrics import evaluate_query


def test_page_level_qrels_deduplicate_chunks():
    results = [
        ({"id":"c1","filename":"a.pdf","page":1}, .9),
        ({"id":"c2","filename":"a.pdf","page":1}, .8),
        ({"id":"c3","filename":"b.pdf","page":2}, .7),
    ]
    metrics = evaluate_query(results, {"a.pdf::page:1":3,"b.pdf::page:2":2}, 2)
    assert metrics["recall@2"] == 1.0
    assert metrics["precision@2"] == 1.0
