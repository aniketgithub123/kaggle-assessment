"""Pydantic request/response schemas."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(..., description="Natural-language question about the indexed documentation.")

    @field_validator("question")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()


class Citation(BaseModel):
    doc: str
    location: str
    chunk_id: str


class QueryResponse(BaseModel):
    """Same fields as a results.jsonl row, minus `id`, plus `request_id`."""
    request_id: str
    answer: str
    refused: bool
    citations: list[Citation]
    retrieved: list[str]
    retained: list[str]
    verified: Optional[bool]
    retries: int
    termination: str
    latency_s: float


class DocumentInfo(BaseModel):
    name: str
    version: str
    chunk_count: int
    ingested_at: str


class ErrorResponse(BaseModel):
    error: str
    detail: str
    request_id: Optional[str] = None
