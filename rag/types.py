"""Plain data types shared by ingestion, retrieval and the workflow."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Block:
    """A structural unit produced by a loader (before chunking)."""

    kind: str          # heading | text | code | table | entry | note
    text: str
    level: int = 0     # heading level
    anchor: str = ""   # id / anchor of the heading or entry


@dataclass
class Chunk:
    chunk_id: str
    document: str
    version: str
    source_file: str
    section: str
    anchor: str
    location: str
    chunk_index: int
    chunk_type: str    # text | code | table | function
    has_version_note: bool
    text: str

    def embed_text(self) -> str:
        """Text that is embedded / indexed: provenance header + body."""
        return f"{self.document} {self.version} | {self.section}\n{self.text}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Hit:
    chunk_id: str
    score: float
    dense_sim: float = 0.0
    bm25: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SearchParams:
    top_k: int
    dense_weight: float = 1.0
    bm25_weight: float = 1.0
    per_doc_k: int = 0          # >0 -> balanced retrieval across documents
    doc_filter: list[str] = field(default_factory=list)
