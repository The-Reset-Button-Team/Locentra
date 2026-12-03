import numpy as np
import app.index.store as store
import app.indexing as indexing
import app.search as search_module


class FakeEncoder:
    model_name = "fake-encoder-v1"
    dimension = 3
    truncate_dim = None

    def __init__(self):
        self.calls = []

    def encode_passages(self, texts):
        self.calls.append(len(texts))
        rows = []
        for text in texts:
            values = np.array([len(text) + 1, text.count("a") + 1, text.count("e") + 1], dtype="float32")
            values /= np.linalg.norm(values)
            rows.append(values)
        return np.vstack(rows)

    def encode_query(self, query):
        return self.encode_passages([query])


def test_new_unchanged_modified_and_deleted_document(tmp_path, monkeypatch):
    db_path = tmp_path / "metadata.sqlite3"
    index_dir = tmp_path / "index"
    monkeypatch.setattr(store, "DB_PATH", db_path)
    monkeypatch.setattr(indexing, "INDEX_DIR", index_dir)
    monkeypatch.setattr(indexing, "CHUNK_TOKENS", 32)
    monkeypatch.setattr(indexing, "CHUNK_OVERLAP", 4)
    monkeypatch.setattr(indexing, "FAISS_PATH", index_dir / "dense.faiss")
    monkeypatch.setattr(indexing, "MAPPING_PATH", index_dir / "vector_mapping.json")
    monkeypatch.setattr(search_module, "INDEX_DIR", index_dir)
    monkeypatch.setattr(search_module, "FAISS_PATH", index_dir / "dense.faiss")
    monkeypatch.setattr(search_module, "MAPPING_PATH", index_dir / "vector_mapping.json")
    doc_a = tmp_path / "notes_a.txt"
    doc_b = tmp_path / "notes_b.txt"
    doc_a.write_text(" ".join(["semantic retrieval and local indexing"] * 25), encoding="utf-8")
    doc_b.write_text(" ".join(["cache memory stores frequently used data"] * 25), encoding="utf-8")
    encoder = FakeEncoder()

    first = indexing.index_file(doc_a, encoder=encoder)
    assert first[2] == "indexed" and first[1] > 0
    assert encoder.calls == [5]
    second_doc = indexing.index_file(doc_b, encoder=encoder)
    assert second_doc[2] == "indexed"
    assert encoder.calls == [5, 6]  # adding B did not re-embed A

    unchanged = indexing.index_file(doc_a, encoder=encoder)
    assert unchanged[2] == "unchanged" and unchanged[1] == 0
    assert encoder.calls == [5, 6]  # unchanged file is not re-embedded

    results = search_module.search("cache memory", encoder=encoder, top_k=5)
    assert results and results[0][0]["filename"] == "notes_b.txt"

    doc_a.write_text(doc_a.read_text() + " changed material added to this document", encoding="utf-8")
    modified = indexing.index_file(doc_a, encoder=encoder)
    assert modified[2] == "indexed"
    assert encoder.calls[-1] == 1  # only the changed final chunk was embedded

    con = store.connect()
    try:
        assert con.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 2
        assert con.execute("SELECT COUNT(*) FROM embeddings WHERE vector IS NOT NULL").fetchone()[0] == con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        con.close()

    assert indexing.delete_document(doc_a, encoder=encoder)
    con = store.connect()
    try:
        assert con.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == con.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    finally:
        con.close()
