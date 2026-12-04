"""Run ONCE while online: stores the embedding model locally. Afterwards everything is offline."""
from __future__ import annotations

import sys

from rag.config import load_config

import yaml

def main() -> int:
    cfg = load_config()
    target = cfg.path(cfg.embedding.model_path)
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("huggingface_hub is not installed (it comes with sentence-transformers).", file=sys.stderr)
        return 1
    repo = "BAAI/bge-small-en-v1.5"
    print(f"Downloading {repo} -> {target}")
    snapshot_download(repo_id=repo, local_dir=str(target),
                      allow_patterns=["*.json", "*.txt", "*.safetensors", "1_Pooling/*", "modules.json"])
    print("Done. You can now disconnect from the network.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
