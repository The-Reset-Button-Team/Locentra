from app.index.store import connect


def test_schema_contains_embeddings_and_metadata(tmp_path):
    db = connect(tmp_path / "test.sqlite")
    try:
        tables = {r["name"] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"documents","chunks","embeddings"} <= tables
        cols = {r["name"] for r in db.execute("PRAGMA table_info(chunks)")}
        assert {"page","section","chunk_strategy","extraction"} <= cols
    finally:
        db.close()
