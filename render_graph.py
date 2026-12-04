"""Write the Mermaid rendering of the compiled graph to docs/graph.mmd (no index or model needed)."""
from __future__ import annotations

from types import SimpleNamespace

from rag.config import load_config
from rag.workflow.graph import Workflow


def main() -> None:
    cfg = load_config()
    graph = Workflow(cfg, SimpleNamespace(store=None), llm=None).build()   # structure only
    out = cfg.path(cfg.paths.graph_mermaid)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(graph.get_graph().draw_mermaid(), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
