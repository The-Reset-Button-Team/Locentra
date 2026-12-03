from pathlib import Path
import streamlit as st
import fitz

from app.config import DOCUMENTS_DIR, MODEL_PATH, TOP_K
from app.indexing import index_file, index_folder, rebuild_dense_index, delete_document
from app.search import search
from app.index.store import connect
from app.retrieval.reranker import LocalReranker

st.set_page_config(page_title="Offline Semantic Search", page_icon="🔎", layout="wide")
st.title("Offline Semantic Search")
st.caption("Local-first hybrid search across PDFs, text files and Markdown notes.")

with st.sidebar:
    st.header("Local processing")
    st.caption(f"Embedding model: `{MODEL_PATH}`")
    ocr_enabled = st.checkbox("OCR low-text PDF pages", value=False,
                              help="Requires local Tesseract and requirements-ocr.txt.")
    rerank_enabled = st.checkbox("Enable local cross-encoder reranking", value=False)
    reranker_path = st.text_input("Reranker folder", "models/reranker") if rerank_enabled else None
    st.divider()
    st.header("Add documents")
    uploads = st.file_uploader("PDF, TXT or Markdown", type=["pdf", "txt", "md", "markdown"],
                               accept_multiple_files=True)
    if st.button("Save and index uploads", type="primary", disabled=not uploads):
        DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
        progress = st.progress(0)
        messages = []
        from app.embeddings.encoder import LocalEncoder
        try:
            batch_encoder = LocalEncoder()
        except Exception as exc:
            st.error(f"Local embedding model is not ready: {exc}")
            st.stop()
        for i, upload in enumerate(uploads):
            target = DOCUMENTS_DIR / Path(upload.name).name
            target.write_bytes(upload.getbuffer())
            try:
                _doc_id, count, status = index_file(target, encoder=batch_encoder, ocr=ocr_enabled, rebuild=False)
                messages.append(f"{upload.name}: {status} ({count} chunks)")
            except Exception as exc:
                messages.append(f"{upload.name}: ERROR — {exc}")
            progress.progress((i + 1) / len(uploads))
        try:
            rebuild_dense_index(batch_encoder)
            st.success("Index updated.")
        except Exception as exc:
            st.error(f"Embedding/index build failed: {exc}")
        for message in messages:
            st.write(message)

    if st.button("Index documents folder"):
        try:
            with st.spinner("Indexing local folder…"):
                results = index_folder(DOCUMENTS_DIR, prune=True, ocr=ocr_enabled)
            st.success(f"Folder scan complete: {len(results)} supported files checked.")
            for item in results:
                st.write(item)
        except Exception as exc:
            st.error(f"Indexing failed: {exc}")

    st.divider()
    st.header("Search filters")
    file_type = st.multiselect("File types", ["pdf", "txt", "md", "markdown"])
    filename_filter = st.text_input("Filename contains")
    chunk_strategy = st.selectbox("Chunking strategy", ["All", "fixed", "sentence", "heading"])
    top_k = st.number_input("Number of results", min_value=1, max_value=50, value=TOP_K)

tab_search, tab_docs, tab_research = st.tabs(["Search", "Documents", "Research & diagnostics"])

with tab_search:
    query = st.text_input("Search your documents", placeholder="e.g. What is the purpose of cache memory?")
    if st.button("Search", type="primary") and query.strip():
        try:
            reranker = LocalReranker(reranker_path) if rerank_enabled else None
            results = search(query, int(top_k), reranker=reranker,
                             file_types=file_type or None,
                             filename_contains=filename_filter or None,
                             strategy=None if chunk_strategy == "All" else chunk_strategy)
            st.session_state["results"] = results
            st.session_state["last_query"] = query
        except Exception as exc:
            st.error(f"Search failed: {exc}")
    if "results" in st.session_state:
        st.subheader(f"Results for: {st.session_state.get('last_query', '')}")
        results = st.session_state["results"]
        if not results:
            st.info("No relevant passages found.")
        for rank, (item, score) in enumerate(results, start=1):
            page = f" · Page {item['page']}" if item.get("page") else ""
            section = f" · {item['section']}" if item.get("section") else ""
            with st.expander(f"{rank}. {item['filename']}{page}{section} · {score:.4f}",
                             expanded=(rank == 1)):
                st.write(item["text"])
                st.caption(f"Chunk {item['chunk_index']} · {item['token_count']} words · "
                           f"{item['source_type']} · {item.get('chunk_strategy', 'fixed')} · "
                           f"extraction: {item.get('extraction', 'text')}")
                if item.get("page") and item["source_type"] == "pdf":
                    if st.button(f"Preview source page {item['page']} — {rank}", key=f"preview_{rank}"):
                        try:
                            with fitz.open(item["path"]) as pdf:
                                pix = pdf[item["page"] - 1].get_pixmap(matrix=fitz.Matrix(1.2, 1.2))
                                st.image(pix.tobytes("png"), caption=f"{item['filename']} · page {item['page']}")
                        except Exception as exc:
                            st.warning(f"Could not render source page: {exc}")

with tab_docs:
    st.subheader("Indexed documents")
    con = connect()
    try:
        docs = con.execute("SELECT id,filename,path,file_type,page_count,modified_at,hash FROM documents ORDER BY filename").fetchall()
        chunk_count = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    finally:
        con.close()
    st.metric("Indexed passages", chunk_count)
    if docs:
        for doc in docs:
            c1, c2 = st.columns([5, 1])
            c1.write(f"**{doc['filename']}** · {doc['file_type']} · {doc['page_count']} pages")
            c1.caption(f"SHA-256: {doc['hash']}")
            if c2.button("Remove", key=f"delete_{doc['id']}"):
                try:
                    delete_document(doc["path"])
                    st.rerun()
                except Exception as exc:
                    st.error(f"Delete failed: {exc}")
    else:
        st.info("No documents indexed yet.")

with tab_research:
    st.subheader("Research workflow")
    st.markdown("""
    1. Export passage IDs with `python -m app.cli export-chunks`.
    2. Annotate relevance grades using `data/evaluation/ANNOTATION_GUIDE.md`.
    3. Run BM25, dense and hybrid evaluation with `python -m app.cli evaluate`.
    4. Add optional reranking and HyDE models for separate ablations.
    5. Run chunking and dimension comparisons using the scripts in `scripts/`.
    """)
    st.code("python -m app.cli doctor\npython -m app.cli evaluate --qrels data/evaluation/qrels.jsonl\npython scripts/benchmark_chunking.py\npython scripts/benchmark_dimensions.py")

st.caption("Privacy: normal search uses local models and local indexes. No cloud embedding API or cloud vector database is configured. Query history is not stored.")
