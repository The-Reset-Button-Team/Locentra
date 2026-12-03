from app.chunking.chunker import chunk_records


def test_chunk_metadata_and_size():
    text = " ".join(f"word{i}" for i in range(250))
    chunks = chunk_records([{"page": 3, "section": "Testing", "text": text}], "doc", "a.pdf", 100, 10)
    assert len(chunks) >= 2
    assert all(c["page"] == 3 and c["section"] == "Testing" for c in chunks)
    assert all(c["token_count"] <= 100 for c in chunks)


def test_empty_input():
    assert chunk_records([], "doc", "empty.txt") == []
