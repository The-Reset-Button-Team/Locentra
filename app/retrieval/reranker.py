from pathlib import Path
from sentence_transformers import CrossEncoder

class LocalReranker:
    """Cross-encoder reranker. Supply a locally downloaded model directory."""
    def __init__(self, model_path: str):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Reranker model directory not found: {path}. Download it before offline use.")
        self.model = CrossEncoder(str(path), automodel_args={"local_files_only": True}, tokenizer_args={"local_files_only": True})

    def rerank(self, query: str, candidates: list[tuple[dict, float]], top_k: int = 10):
        if not candidates: return []
        pairs = [(query, item["text"]) for item, _ in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(zip((item for item, _ in candidates), scores), key=lambda x: float(x[1]), reverse=True)
        return [(item, float(score)) for item, score in ranked[:top_k]]
