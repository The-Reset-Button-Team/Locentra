from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

DATA_DIR = ROOT / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = ROOT / "index"
MODELS_DIR = ROOT / "models"
DB_PATH = INDEX_DIR / "metadata.sqlite3"
FAISS_PATH = INDEX_DIR / "dense.faiss"
BM25_PATH = INDEX_DIR / "bm25.json"
MAPPING_PATH = INDEX_DIR / "vector_mapping.json"

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "intfloat/e5-base-v2")
_model_path = Path(os.getenv("EMBEDDING_MODEL_PATH", str(MODELS_DIR / "e5-base-v2")))
MODEL_PATH = _model_path if _model_path.is_absolute() else ROOT / _model_path
LOCAL_ONLY = os.getenv("MODEL_LOCAL_ONLY", "true").lower() == "true"
CHUNK_TOKENS = int(os.getenv("CHUNK_TOKENS", "384"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "64"))
CHUNK_STRATEGY = os.getenv("CHUNK_STRATEGY", "heading")
TOP_K = int(os.getenv("TOP_K", "10"))
RRF_K = int(os.getenv("RRF_K", "60"))
DENSE_CANDIDATES = int(os.getenv("DENSE_CANDIDATES", "50"))
LEXICAL_CANDIDATES = int(os.getenv("LEXICAL_CANDIDATES", "50"))

FAISS_INDEX_TYPE = os.getenv("FAISS_INDEX_TYPE", "hnsw").lower()
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
