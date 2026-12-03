"""Run once while online. Normal indexing/search loads this saved local model only."""
from pathlib import Path
from sentence_transformers import SentenceTransformer
from app.config import MODEL_NAME, MODEL_PATH

target = Path(MODEL_PATH)
target.mkdir(parents=True, exist_ok=True)
model = SentenceTransformer(MODEL_NAME)
model.save(str(target))
print(f"Saved {MODEL_NAME} to {target}")
