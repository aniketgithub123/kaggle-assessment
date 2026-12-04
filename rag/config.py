"""Typed configuration loaded from config.yaml (path overridable with RAG_CONFIG)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Paths(BaseModel):
    docs_dir: str
    index_dir: str
    questions: str
    results: str
    evaluation_dir: str
    graph_mermaid: str
    trace_file: str = ""


class DocumentSpec(BaseModel):
    name: str
    path: str
    version: str
    url: str


class IngestionCfg(BaseModel):
    extensions: list[str]
    skip_path_patterns: list[str] = Field(default_factory=list)


class ChunkingCfg(BaseModel):
    max_chars: int
    min_chars: int
    entry_max_chars: int
    table_max_chars: int
    glue_intro_max_chars: int


class EmbeddingCfg(BaseModel):
    provider: Literal["sentence_transformers", "hash"]
    model_path: str
    query_prefix: str = ""
    batch_size: int = 32
    max_seq_length: int = 384
    device: str = "cpu"


class RecoveryStep(BaseModel):
    mode: Literal["keyword", "per_doc", "hybrid"]
    top_k: int
    dense_weight: float = 1.0
    bm25_weight: float = 1.0
    per_doc_k: int = 3


class RetrievalCfg(BaseModel):
    top_k: int
    dense_candidates: int
    bm25_candidates: int
    rrf_k: int
    dense_weight: float
    bm25_weight: float
    doc_mention_boost: float
    recovery: list[RecoveryStep]


class GradingCfg(BaseModel):
    top_n: int
    chunk_min_coverage: float
    max_retained: int
    dense_low: float
    dense_high: float
    coverage_weight: float
    dense_weight: float
    sufficient_above: float
    insufficient_below: float
    use_llm_judge_in_band: bool


class GenerationCfg(BaseModel):
    max_chunks_in_prompt: int
    evidence_chars_total: int
    max_tokens: int
    temperature: float


class VerificationCfg(BaseModel):
    use_llm: bool
    llm_max_tokens: int
    max_unsupported_tokens: int


class LimitsCfg(BaseModel):
    max_recovery_retrievals: int
    max_regenerations: int
    on_verification_failure: Literal["refuse", "disclose"]


class LLMCfg(BaseModel):
    provider: Literal["openai_compat", "stub"]
    base_url: str
    model: str
    timeout_s: float


class ApiCfg(BaseModel):
    host: str
    port: int
    max_question_chars: int
    request_timeout_s: float
    deadline_margin_s: float
    max_concurrent_queries: int


class Config(BaseModel):
    paths: Paths
    documents: list[DocumentSpec]
    ingestion: IngestionCfg
    chunking: ChunkingCfg
    embedding: EmbeddingCfg
    retrieval: RetrievalCfg
    grading: GradingCfg
    generation: GenerationCfg
    verification: VerificationCfg
    limits: LimitsCfg
    llm: LLMCfg
    api: ApiCfg

    root: Path = PROJECT_ROOT

    def path(self, relative: str) -> Path:
        """Resolve a configured path against the project root."""
        p = Path(relative)
        return p if p.is_absolute() else self.root / p

    @property
    def index_dir(self) -> Path:
        return self.path(self.paths.index_dir)

    @property
    def docs_dir(self) -> Path:
        return self.path(self.paths.docs_dir)


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    cfg_path = Path(path or os.environ.get("RAG_CONFIG") or PROJECT_ROOT / "config.yaml")
    raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg = Config.model_validate(raw)
    cfg.root = cfg_path.resolve().parent
    return cfg
