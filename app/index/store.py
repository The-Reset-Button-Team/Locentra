import hashlib
import json
import sqlite3
from pathlib import Path
from app.config import DB_PATH, ROOT

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
 id TEXT PRIMARY KEY, filename TEXT NOT NULL, path TEXT NOT NULL UNIQUE, hash TEXT NOT NULL,
 file_type TEXT NOT NULL, modified_at REAL NOT NULL, page_count INTEGER NOT NULL DEFAULT 0,
 chunk_tokens INTEGER NOT NULL DEFAULT 384, chunk_overlap INTEGER NOT NULL DEFAULT 64,
 chunk_strategy TEXT NOT NULL DEFAULT 'fixed', tokenizer TEXT NOT NULL DEFAULT 'whitespace-approximation',
 ocr_enabled INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS chunks (
 id TEXT PRIMARY KEY, document_id TEXT NOT NULL, page INTEGER, section TEXT,
 chunk_index INTEGER NOT NULL, text TEXT NOT NULL, token_count INTEGER NOT NULL,
 source_type TEXT NOT NULL, chunk_strategy TEXT NOT NULL DEFAULT 'fixed',
 extraction TEXT NOT NULL DEFAULT 'text', tokenizer TEXT NOT NULL DEFAULT 'whitespace-approximation',
 FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS embeddings (
 chunk_id TEXT PRIMARY KEY, model TEXT NOT NULL, dimension INTEGER NOT NULL,
 vector_id INTEGER NOT NULL, vector BLOB, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
 FOREIGN KEY(chunk_id) REFERENCES chunks(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_page ON chunks(document_id,page);
CREATE INDEX IF NOT EXISTS idx_chunks_section ON chunks(section);
"""


def connect(db_path: Path | None = None):
    db_path = db_path or DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    # Lightweight forward-compatible migrations for earlier project databases.
    doc_cols = {row["name"] for row in con.execute("PRAGMA table_info(documents)")}
    for name, declaration in (
        ("chunk_tokens", "INTEGER NOT NULL DEFAULT 384"),
        ("chunk_overlap", "INTEGER NOT NULL DEFAULT 64"),
        ("chunk_strategy", "TEXT NOT NULL DEFAULT 'fixed'"),
        ("tokenizer", "TEXT NOT NULL DEFAULT 'whitespace-approximation'"),
        ("ocr_enabled", "INTEGER NOT NULL DEFAULT 0"),
    ):
        if name not in doc_cols:
            con.execute(f"ALTER TABLE documents ADD COLUMN {name} {declaration}")
    cols = {row["name"] for row in con.execute("PRAGMA table_info(chunks)")}
    if "chunk_strategy" not in cols:
        con.execute("ALTER TABLE chunks ADD COLUMN chunk_strategy TEXT NOT NULL DEFAULT 'fixed'")
    if "extraction" not in cols:
        con.execute("ALTER TABLE chunks ADD COLUMN extraction TEXT NOT NULL DEFAULT 'text'")
    if "tokenizer" not in cols:
        con.execute("ALTER TABLE chunks ADD COLUMN tokenizer TEXT NOT NULL DEFAULT 'whitespace-approximation'")
    embedding_cols = {row["name"] for row in con.execute("PRAGMA table_info(embeddings)")}
    if "vector" not in embedding_cols:
        con.execute("ALTER TABLE embeddings ADD COLUMN vector BLOB")
    con.commit()
    return con


def canonical_path(path: str | Path) -> str:
    """Store project-local paths relatively for portable project bundles."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def all_chunks(con):
    rows = [dict(row) for row in con.execute("""SELECT c.*, d.filename, d.path
        FROM chunks c JOIN documents d ON d.id=c.document_id ORDER BY d.filename,c.chunk_index""")]
    for row in rows:
        stored = Path(row["path"])
        if not stored.is_absolute():
            row["path"] = str((ROOT / stored).resolve())
    return rows


def save_index_mapping(mapping, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")


def load_index_mapping(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
