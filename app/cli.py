import argparse
import importlib.util
import shutil
from pathlib import Path


def build_parser():
    parser = argparse.ArgumentParser(description="Privacy-preserving offline hybrid semantic document search")
    sub = parser.add_subparsers(dest="command", required=True)

    ix = sub.add_parser("index", help="Index PDF, TXT and Markdown files")
    ix.add_argument("--folder", default="data/documents")
    ix.add_argument("--ocr", action="store_true")
    ix.add_argument("--prune", action="store_true", help="Remove index entries for files no longer in the folder")
    ix.add_argument("--strategy", choices=["fixed", "sentence", "heading"], default=None)

    x = sub.add_parser("export-chunks", help="Export chunk IDs and source metadata for human relevance labeling")
    x.add_argument("--output", default="data/evaluation/chunks.jsonl")

    q = sub.add_parser("search", help="Search the local document collection")
    q.add_argument("query")
    q.add_argument("--top-k", type=int, default=10)
    q.add_argument("--file-type", action="append", default=None)
    q.add_argument("--filename-contains", default=None)
    q.add_argument("--strategy", choices=["fixed", "sentence", "heading"], default=None)
    q.add_argument("--reranker-model", default=None)

    e = sub.add_parser("evaluate", help="Evaluate retrieval against manually labeled JSONL qrels")
    e.add_argument("--qrels", default="data/evaluation/qrels.jsonl")
    e.add_argument("--output", default="experiments/evaluation.json")
    e.add_argument("--k", type=int, default=10)
    e.add_argument("--reranker-model", default=None)
    e.add_argument("--hyde-model", default=None)
    e.add_argument("--fusion", choices=["rrf", "weighted"], default="rrf")
    e.add_argument("--alpha", type=float, default=0.5)

    b = sub.add_parser("benchmark", help="Measure retrieval latency and local resource footprint")
    b.add_argument("--queries", default="data/evaluation/benchmark_queries.txt")
    b.add_argument("--output", default="experiments/benchmark.json")
    b.add_argument("--repeats", type=int, default=3)

    w = sub.add_parser("watch", help="Watch a folder and incrementally index changes")
    w.add_argument("--folder", default="data/documents")
    w.add_argument("--interval", type=float, default=5.0)

    d = sub.add_parser("delete", help="Remove a document from the local index")
    d.add_argument("path_or_filename")

    r = sub.add_parser("rag", help="Generate a local source-grounded answer")
    r.add_argument("query")
    r.add_argument("--model", required=True, help="Path to an already downloaded local causal language model")
    r.add_argument("--hyde-model", default=None)
    r.add_argument("--top-k", type=int, default=6)

    sub.add_parser("doctor", help="Check local dependencies, model files and index consistency")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "doctor":
        from app.config import MODEL_PATH, DB_PATH, FAISS_PATH, MAPPING_PATH, INDEX_DIR, LOCAL_ONLY
        checks = {
            "local_only_mode": LOCAL_ONLY,
            "embedding_model_exists": Path(MODEL_PATH).exists(),
            "sqlite_database_exists": Path(DB_PATH).exists(),
            "faiss_installed": importlib.util.find_spec("faiss") is not None,
            "sentence_transformers_installed": importlib.util.find_spec("sentence_transformers") is not None,
            "rank_bm25_installed": importlib.util.find_spec("rank_bm25") is not None,
            "streamlit_installed": importlib.util.find_spec("streamlit") is not None,
            "tesseract_executable": shutil.which("tesseract") is not None,
            "faiss_index_exists": Path(FAISS_PATH).exists(),
            "numpy_vector_cache_exists": (Path(INDEX_DIR) / "dense_vectors.npy").exists(),
            "vector_mapping_exists": Path(MAPPING_PATH).exists(),
            "index_metadata_exists": (Path(INDEX_DIR) / "index_metadata.json").exists()
        }
        if Path(DB_PATH).exists():
            from app.index.store import connect
            con = connect()
            try:
                checks["sqlite_integrity"] = con.execute("PRAGMA integrity_check").fetchone()[0]
                checks["documents"] = con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
                checks["chunks"] = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
                checks["embedded_chunks"] = con.execute("SELECT COUNT(*) FROM embeddings WHERE vector IS NOT NULL").fetchone()[0]
            finally:
                con.close()
        for name, value in checks.items():
            print(f"{name}: {value}")
        ready = (
            checks.get("local_only_mode") and checks.get("embedding_model_exists") and
            checks.get("chunks", 0) > 0 and
            checks.get("embedded_chunks", 0) == checks.get("chunks", -1) and
            (checks.get("faiss_index_exists") or checks.get("numpy_vector_cache_exists")) and
            checks.get("sqlite_integrity", "ok") == "ok"
        )
        print(f"ready_for_search: {bool(ready)}")
        return 0 if ready else 1

    if args.command == "index":
        from app.indexing import index_folder, rebuild_dense_index
        results = index_folder(args.folder, prune=args.prune, ocr=args.ocr, strategy=args.strategy)
        for result in results:
            print(result)
        print(f"Processed {len(results)} supported files.")
    elif args.command == "export-chunks":
        import json
        from app.index.store import connect, all_chunks
        con = connect()
        try:
            rows = all_chunks(con)
        finally:
            con.close()
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps({k: row.get(k) for k in
                    ("id", "filename", "page", "section", "text", "chunk_strategy")}, ensure_ascii=False) + "\n")
        print(f"Exported {len(rows)} chunks to {out}")
    elif args.command == "search":
        from app.search import search
        reranker = None
        if args.reranker_model:
            from app.retrieval.reranker import LocalReranker
            reranker = LocalReranker(args.reranker_model)
        results = search(args.query, args.top_k, reranker=reranker, file_types=args.file_type,
                         filename_contains=args.filename_contains, strategy=args.strategy)
        for i, (chunk, score) in enumerate(results, 1):
            location = f"page {chunk['page']}" if chunk.get("page") else "note"
            section = f", {chunk['section']}" if chunk.get("section") else ""
            print(f"\n{i}. {chunk['filename']} ({location}{section}) — {score:.4f}\n{chunk['text']}")
    elif args.command == "evaluate":
        from app.evaluation.runner import run_evaluation
        reranker = None
        if args.reranker_model:
            from app.retrieval.reranker import LocalReranker
            reranker = LocalReranker(args.reranker_model)
        report = run_evaluation(args.qrels, args.output, args.k, reranker=reranker,
                                hyde_model_path=args.hyde_model, fusion=args.fusion, alpha=args.alpha)
        print(f"Evaluation written to {args.output}")
        for name, metrics in report["systems"].items():
            print(name, metrics)
    elif args.command == "benchmark":
        from app.evaluation.benchmark import run_benchmark
        queries = [line.strip() for line in Path(args.queries).read_text(encoding="utf-8").splitlines() if line.strip()]
        print(run_benchmark(queries, args.output, args.repeats))
    elif args.command == "watch":
        from app.indexing import watch_folder
        try:
            watch_folder(args.folder, args.interval)
        except KeyboardInterrupt:
            print("Watcher stopped.")
    elif args.command == "delete":
        from app.indexing import delete_document
        if not delete_document(args.path_or_filename):
            raise SystemExit(f"Document not found in index: {args.path_or_filename}")
        print(f"Removed {args.path_or_filename}")
    elif args.command == "rag":
        from app.rag import answer_with_sources
        result = answer_with_sources(args.query, args.model, args.top_k, args.hyde_model)
        print(result["answer"])
        print("\nSources:")
        for source in result["sources"]:
            page = f", page {source['page']}" if source["page"] else ""
            print(f"[{source['source_id']}] {source['filename']}{page} — chunk {source['chunk_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
