import numpy as np
import app.index.store as store
import app.indexing as indexing


class TinyEncoder:
    model_name = "tiny"
    dimension = 2
    truncate_dim = None
    tokenizer = None

    def encode_passages(self, texts):
        rows = []
        for text in texts:
            v = np.array([len(text) + 1, text.count("a") + 1], dtype="float32")
            v /= np.linalg.norm(v)
            rows.append(v)
        return np.vstack(rows)


def test_folder_prune_removes_deleted_document(tmp_path, monkeypatch):
    index_dir = tmp_path / "index"
    monkeypatch.setattr(store, "DB_PATH", index_dir / "meta.sqlite")
    monkeypatch.setattr(indexing, "INDEX_DIR", index_dir)
    monkeypatch.setattr(indexing, "FAISS_PATH", index_dir / "dense.faiss")
    monkeypatch.setattr(indexing, "MAPPING_PATH", index_dir / "mapping.json")
    docs = tmp_path / "docs"
    docs.mkdir()
    a, b = docs / "a.txt", docs / "b.txt"
    a.write_text("alpha beta gamma " * 30, encoding="utf-8")
    b.write_text("delta epsilon zeta " * 30, encoding="utf-8")
    encoder = TinyEncoder()
    indexing.index_folder(docs, prune=True, encoder=encoder)
    b.unlink()
    indexing.index_folder(docs, prune=True, encoder=encoder)
    con = store.connect()
    try:
        names = [r["filename"] for r in con.execute("SELECT filename FROM documents")]
        assert names == ["a.txt"]
        assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        con.close()


def test_empty_folder_watcher_can_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "meta.sqlite")
    monkeypatch.setattr(indexing, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(indexing, "FAISS_PATH", tmp_path / "index" / "dense.faiss")
    monkeypatch.setattr(indexing, "MAPPING_PATH", tmp_path / "index" / "mapping.json")
    folder = tmp_path / "empty"
    folder.mkdir()
    indexing.watch_folder(folder, interval=0.5, stop_after=0)
