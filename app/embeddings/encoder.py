from pathlib import Path
import numpy as np
import hashlib
from app.config import MODEL_NAME, MODEL_PATH, LOCAL_ONLY, EMBEDDING_BATCH_SIZE


class LocalEncoder:
    """E5 encoder loaded from a local model directory by default."""
    def __init__(self, model_path: str | None = None, truncate_dim: int | None = None, device: str | None = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install sentence-transformers from requirements.txt before embedding.") from exc
        path = Path(model_path or MODEL_PATH)
        if LOCAL_ONLY and not path.exists():
            raise FileNotFoundError(
                f"Local embedding model not found at {path}. Run scripts/download_model.py while online, "
                "then normal operation can run offline."
            )
        source = str(path) if path.exists() else MODEL_NAME
        self.model = SentenceTransformer(source, local_files_only=LOCAL_ONLY, device=device)
        model_id = MODEL_NAME if path == Path(MODEL_PATH) else str(path)
        fingerprint = _model_fingerprint(path)
        self.model_name = f"{model_id}|{path}|{fingerprint}" if truncate_dim is None else f"{model_id}|{path}|{fingerprint}:truncate={truncate_dim}"
        self.tokenizer = getattr(self.model, "tokenizer", None)
        if self.tokenizer is None:
            for module in self.model:
                candidate = getattr(module, "tokenizer", None)
                if candidate is not None:
                    self.tokenizer = candidate
                    break
        self.truncate_dim = truncate_dim
        self.dimension = self.model.get_sentence_embedding_dimension()
        self.device = device or str(getattr(self.model, "device", "auto"))
        if truncate_dim is not None and not 1 <= truncate_dim <= self.dimension:
            raise ValueError(f"truncate_dim must be between 1 and model dimension ({self.dimension})")

    def _encode(self, texts, batch_size=EMBEDDING_BATCH_SIZE):
        kwargs = dict(normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False, batch_size=batch_size)
        if self.truncate_dim is not None:
            kwargs["truncate_dim"] = self.truncate_dim
        return self.model.encode(texts, **kwargs).astype("float32")

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"passage: {t}" for t in texts])

    def encode_query(self, query: str) -> np.ndarray:
        return self._encode([f"query: {query}"], batch_size=1)


def _model_fingerprint(path: Path) -> str:
    """Cheap local model revision fingerprint based on config/weight file names, sizes and mtimes."""
    digest = hashlib.sha256()
    if not path.exists():
        return "missing"
    candidates = []
    for pattern in ("config.json", "modules.json", "sentence_bert_config.json",
                    "config_sentence_transformers.json", "*.safetensors", "pytorch_model.bin",
                    "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                    "vocab.txt", "merges.txt"):
        candidates.extend(path.rglob(pattern))
    for item in sorted(set(candidates)):
        try:
            stat = item.stat()
            digest.update(f"{item.relative_to(path)}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8"))
        except OSError:
            continue
    return digest.hexdigest()[:16]
