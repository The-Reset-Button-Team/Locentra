from pathlib import Path
import os
import time
import uuid
import numpy as np

from app.config import (DOCUMENTS_DIR, FAISS_PATH, MAPPING_PATH, CHUNK_TOKENS,
                        CHUNK_OVERLAP, CHUNK_STRATEGY, INDEX_DIR, MODEL_NAME, MODEL_PATH, FAISS_INDEX_TYPE)
from app.ingestion.loaders import load_document, SUPPORTED
from app.chunking.chunker import chunk_records
from app.index.store import connect, sha256_file, all_chunks, save_index_mapping, canonical_path
from app.embeddings.encoder import LocalEncoder


def index_file(path: str | Path, encoder=None, ocr: bool | None = None,
               force: bool = False, strategy: str | None = None,
               rebuild: bool = True) -> tuple[str, int, str]:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    encoder = encoder or LocalEncoder()
    digest = sha256_file(path)
    stored_path = canonical_path(path)
    selected_strategy = strategy or CHUNK_STRATEGY
    desired_tokenizer = (getattr(encoder.tokenizer, "name_or_path", "model-tokenizer")
                        if getattr(encoder, "tokenizer", None) is not None else "whitespace-approximation")
    desired_ocr = bool(ocr) if ocr is not None else os.getenv("OCR_ENABLED", "false").lower() == "true"
    con = connect()
    try:
        existing = con.execute("SELECT * FROM documents WHERE path=?", (stored_path,)).fetchone()
        chunk_config_matches = (
            existing is not None and
            existing["chunk_tokens"] == CHUNK_TOKENS and
            existing["chunk_overlap"] == CHUNK_OVERLAP and
            existing["chunk_strategy"] == selected_strategy and
            existing["tokenizer"] == desired_tokenizer and
            existing["ocr_enabled"] == int(desired_ocr)
        )
        if existing and existing["hash"] == digest and not force and chunk_config_matches:
            doc_id, status, count = existing["id"], "unchanged", 0
        else:
            # Extract and chunk before changing the committed database.
            records = load_document(path, ocr=ocr)
            doc_id = existing["id"] if existing else str(uuid.uuid4())
            chunks = chunk_records(records, doc_id, path.name, CHUNK_TOKENS, CHUNK_OVERLAP,
                                   strategy=selected_strategy, tokenizer=getattr(encoder, "tokenizer", None))
            stat = path.stat()
            with con:
                if existing:
                    con.execute("""UPDATE documents SET filename=?,hash=?,file_type=?,modified_at=?,page_count=?,
                                   chunk_tokens=?,chunk_overlap=?,chunk_strategy=?,tokenizer=?,ocr_enabled=?
                                   WHERE id=?""",
                                (path.name, digest, path.suffix.lower(), stat.st_mtime,
                                 max((r.get("page") or 0 for r in records), default=0),
                                 CHUNK_TOKENS, CHUNK_OVERLAP, selected_strategy, desired_tokenizer,
                                 int(desired_ocr), doc_id))
                else:
                    con.execute("""INSERT INTO documents
                        (id,filename,path,hash,file_type,modified_at,page_count,chunk_tokens,chunk_overlap,chunk_strategy,tokenizer,ocr_enabled)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (doc_id, path.name, stored_path, digest, path.suffix.lower(), stat.st_mtime,
                         max((r.get("page") or 0 for r in records), default=0),
                         CHUNK_TOKENS, CHUNK_OVERLAP, selected_strategy, desired_tokenizer, int(desired_ocr)))
                old_ids = set()
                if existing:
                    old_ids = {row["id"] for row in con.execute(
                        "SELECT id FROM chunks WHERE document_id=?", (doc_id,))}
                new_ids = {chunk["chunk_id"] for chunk in chunks}
                stale_ids = old_ids - new_ids
                if stale_ids:
                    con.executemany("DELETE FROM chunks WHERE id=?", [(cid,) for cid in stale_ids])
                for chunk in chunks:
                    if chunk["chunk_id"] in old_ids:
                        con.execute("UPDATE chunks SET chunk_index=? WHERE id=?",
                                    (chunk["chunk_index"], chunk["chunk_id"]))
                    else:
                        con.execute("""INSERT INTO chunks
                            (id,document_id,page,section,chunk_index,text,token_count,source_type,
                             chunk_strategy,extraction,tokenizer)
                            VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                            (chunk["chunk_id"], chunk["document_id"], chunk["page"], chunk["section"],
                             chunk["chunk_index"], chunk["text"], chunk["token_count"], chunk["source_type"],
                             chunk.get("chunk_strategy", selected_strategy), chunk.get("extraction", "text"),
                             chunk.get("tokenizer", desired_tokenizer)))
            status, count = "indexed", len(chunks)
    finally:
        con.close()
    if rebuild:
        rebuild_dense_index(encoder)
    return doc_id, count, status


def rebuild_dense_index(encoder=None):
    """Ensure vectors exist for current chunks, then rebuild the vector index from cached vectors."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    con = connect()
    try:
        chunks = all_chunks(con)
        if not chunks:
            for p in (FAISS_PATH, MAPPING_PATH, INDEX_DIR / "dense_vectors.npy", INDEX_DIR / "index_metadata.json"):
                if p.exists():
                    p.unlink()
            con.execute("DELETE FROM embeddings")
            con.commit()
            return
        model_name = getattr(encoder, "model_name", None) if encoder is not None else None
        dim = ((getattr(encoder, "truncate_dim", None) or getattr(encoder, "dimension", None))
               if encoder is not None else None)
        rows = {r["chunk_id"]: r for r in con.execute(
            "SELECT chunk_id,model,dimension,vector FROM embeddings")}
        missing = [c for c in chunks if c["id"] not in rows or rows[c["id"]]["vector"] is None]
        if encoder is None and not missing:
            persisted_models = {rows[c["id"]]["model"] for c in chunks}
            persisted_dims = {rows[c["id"]]["dimension"] for c in chunks}
            if len(persisted_models) == 1 and len(persisted_dims) == 1:
                model_name = next(iter(persisted_models))
            else:
                missing = list(chunks)
        if encoder is not None:
            missing = [c for c in chunks if c["id"] not in rows or rows[c["id"]]["model"] != model_name
                       or (dim is not None and rows[c["id"]]["dimension"] != dim)
                       or rows[c["id"]]["vector"] is None]
        if missing:
            encoder = encoder or LocalEncoder()
            model_name = getattr(encoder, "model_name", MODEL_NAME)
            dim = getattr(encoder, "truncate_dim", None) or getattr(encoder, "dimension", None)
            # If a model had to be loaded lazily, re-check every cached vector against its identity.
            missing = [c for c in chunks if c["id"] not in rows or rows[c["id"]]["model"] != model_name
                       or (dim is not None and rows[c["id"]]["dimension"] != dim)
                       or rows[c["id"]]["vector"] is None]
            vectors = np.asarray(encoder.encode_passages([c["text"] for c in missing]), dtype="float32")
            if vectors.ndim != 2 or len(vectors) != len(missing):
                raise ValueError("Embedding model returned an invalid vector matrix")
            dim = int(vectors.shape[1])
            with con:
                for i, chunk in enumerate(missing):
                    con.execute("""INSERT OR REPLACE INTO embeddings
                        (chunk_id,model,dimension,vector_id,vector)
                        VALUES (?,?,?,?,?)""",
                        (chunk["id"], model_name, dim, -1, vectors[i].tobytes()))
        rows = {r["chunk_id"]: r for r in con.execute(
            "SELECT chunk_id,model,dimension,vector FROM embeddings")}
        mapping = [c["id"] for c in chunks]
        vectors = []
        for cid in mapping:
            row = rows.get(cid)
            if row is None or row["vector"] is None:
                raise RuntimeError(f"Missing persisted embedding for chunk {cid}")
            vectors.append(np.frombuffer(row["vector"], dtype="float32"))
        matrix = np.vstack(vectors).astype("float32")
        if len({v.size for v in vectors}) != 1:
            raise RuntimeError("Embedding dimensions are inconsistent; rebuild with one model/dimension")
        try:
            import faiss
            if FAISS_INDEX_TYPE == "hnsw" and hasattr(faiss, "IndexHNSWFlat"):
                index = faiss.IndexHNSWFlat(matrix.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
                index.hnsw.efConstruction = 80
                index.hnsw.efSearch = 64
                actual_index_type = "hnsw"
            else:
                index = faiss.IndexFlatIP(matrix.shape[1])
                actual_index_type = "flat"
            index.add(matrix)
            tmp = FAISS_PATH.with_suffix(".faiss.tmp")
            faiss.write_index(index, str(tmp))
            os.replace(tmp, FAISS_PATH)
            fallback = INDEX_DIR / "dense_vectors.npy"
            if fallback.exists():
                fallback.unlink()
        except ImportError:
            np.save(INDEX_DIR / "dense_vectors.npy", matrix)
            actual_index_type = "numpy_exact_fallback"
            if FAISS_PATH.exists():
                FAISS_PATH.unlink()
        save_index_mapping(mapping, MAPPING_PATH)
        (INDEX_DIR / "index_metadata.json").write_text(
            __import__("json").dumps({
                "model": model_name, "dimension": int(matrix.shape[1]),
                "vectors": len(mapping), "faiss_index_type": actual_index_type,
                "similarity": "inner_product_on_l2_normalized_e5_vectors"
            }, indent=2), encoding="utf-8")
        with con:
            con.execute("UPDATE embeddings SET vector_id=-1")
            con.executemany("UPDATE embeddings SET vector_id=? WHERE chunk_id=?",
                            [(i, cid) for i, cid in enumerate(mapping)])
    finally:
        con.close()


def delete_document(path_or_name: str | Path, encoder=None) -> bool:
    value = canonical_path(path_or_name) if Path(str(path_or_name)).exists() else str(path_or_name)
    con = connect()
    try:
        row = con.execute("SELECT id FROM documents WHERE path=? OR filename=?", (value, value)).fetchone()
        if not row:
            return False
        with con:
            con.execute("DELETE FROM documents WHERE id=?", (row["id"],))
    finally:
        con.close()
    rebuild_dense_index(encoder)
    return True


def index_folder(folder=DOCUMENTS_DIR, prune: bool = False, ocr: bool | None = None, encoder=None, strategy: str | None = None):
    folder = Path(folder)
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
    if not files:
        if prune:
            con = connect()
            try:
                with con:
                    con.execute("DELETE FROM documents")
            finally:
                con.close()
            rebuild_dense_index(encoder)
        return []
    encoder = encoder or LocalEncoder()
    results = []
    for path in files:
        results.append((path.name, *index_file(path, encoder=encoder, ocr=ocr, strategy=strategy, rebuild=False)))
    # One index rebuild per folder scan. Existing chunk vectors are read from SQLite;
    # only new/changed chunks are embedded.
    rebuild_dense_index(encoder)
    if prune:
        current = {canonical_path(p) for p in files}
        con = connect()
        try:
            known = [r["path"] for r in con.execute("SELECT path FROM documents")]
        finally:
            con.close()
        removed = [p for p in known if p not in current]
        if removed:
            con = connect()
            try:
                with con:
                    for path in removed:
                        con.execute("DELETE FROM documents WHERE path=?", (path,))
            finally:
                con.close()
            rebuild_dense_index(encoder)
    return results


def watch_folder(folder=DOCUMENTS_DIR, interval: float = 5.0, stop_after: float | None = None):
    start = time.monotonic()
    encoder = None
    folder = Path(folder)
    while True:
        has_supported_files = any(
            p.is_file() and p.suffix.lower() in SUPPORTED for p in folder.rglob("*")
        ) if folder.exists() else False
        if has_supported_files and encoder is None:
            encoder = LocalEncoder()
        index_folder(folder, prune=True, encoder=encoder)
        if stop_after is not None and time.monotonic() - start >= stop_after:
            return
        time.sleep(max(0.5, interval))
