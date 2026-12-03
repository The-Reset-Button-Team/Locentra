"""Run once while online to download a local cross-encoder model snapshot."""
from pathlib import Path
from huggingface_hub import snapshot_download

MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TARGET = Path(__file__).resolve().parents[1] / "models" / "reranker"
TARGET.mkdir(parents=True, exist_ok=True)
snapshot_download(repo_id=MODEL_ID, local_dir=str(TARGET))
print(f"Saved {MODEL_ID} to {TARGET}")
