"""Standalone ingestion script. Run once before starting the service: `python ingest.py`."""
from __future__ import annotations

import argparse
import sys

from rag.config import load_config
from rag.ingestion.pipeline import run_ingestion


def main() -> int:
    ap = argparse.ArgumentParser(description="Ingest documentation into the local index.")
    ap.add_argument("--config", default=None, help="path to config.yaml (default: ./config.yaml)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    try:
        run_ingestion(cfg)
    except Exception as exc:  # clear one-line failure instead of a stack trace
        print(f"INGESTION FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
