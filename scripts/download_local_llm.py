"""Download an openly licensed causal LM to a local folder while online."""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

parser = argparse.ArgumentParser()
parser.add_argument("--repo-id", required=True, help="Model repository ID selected by the user")
parser.add_argument("--target", default="models/local-llm")
args = parser.parse_args()
target = Path(args.target)
target.mkdir(parents=True, exist_ok=True)
snapshot_download(repo_id=args.repo_id, local_dir=str(target))
print(f"Downloaded {args.repo_id} to {target}")
