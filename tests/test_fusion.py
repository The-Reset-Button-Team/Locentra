from app.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_promotes_items_found_in_both_lists():
    a = {"id": "a", "text": "A"}
    b = {"id": "b", "text": "B"}
    c = {"id": "c", "text": "C"}
    fused = reciprocal_rank_fusion([(a, .9), (b, .8)], [(b, 4), (c, 3)])
    assert fused[0][0]["id"] == "b"
