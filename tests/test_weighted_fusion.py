import pytest
from app.retrieval.fusion import weighted_score_fusion


def test_weighted_fusion_combines_channels():
    a, b, c = {"id":"a"}, {"id":"b"}, {"id":"c"}
    ranked = weighted_score_fusion([(a, .9), (b, .1)], [(b, 10), (c, 1)], alpha=.25)
    assert ranked[0][0]["id"] == "b"


def test_weighted_fusion_rejects_invalid_alpha():
    with pytest.raises(ValueError):
        weighted_score_fusion([], [], alpha=1.2)
