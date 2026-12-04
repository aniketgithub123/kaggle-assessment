"""Start the API: `python serve.py` (requires the local LLM server to be running)."""
from __future__ import annotations

import uvicorn

from rag.api.app import create_app
from rag.config import load_config

if __name__ == "__main__":
    cfg = load_config()
    uvicorn.run(create_app(cfg), host=cfg.api.host, port=cfg.api.port, log_level="info")
