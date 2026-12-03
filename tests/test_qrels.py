import json
import pytest
from app.evaluation.qrels import load_qrels

def test_load_qrels(tmp_path):
    path = tmp_path / "qrels.jsonl"
    path.write_text(json.dumps({"query":"cache purpose", "relevant":{"chunk-1":3}})+"\n")
    assert load_qrels(path)[0]["relevant"]["chunk-1"] == 3

def test_reject_bad_qrels(tmp_path):
    path = tmp_path / "bad.jsonl"; path.write_text('{"query":"x"}\n')
    with pytest.raises(ValueError): load_qrels(path)
