"""FastAPI service: POST /query and GET /documents.

Status codes
  200  answered OR refused (a refusal is a normal outcome: refused=true)
  400  empty question / malformed JSON
  413  question longer than api.max_question_chars
  415  content type is not application/json
  422  other schema violations (wrong field types, unknown fields)
  503  index, embedding model or local LLM unavailable (clean JSON, no stack trace)
  504  hard request timeout
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from starlette.exceptions import HTTPException as StarletteHTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from rag.api.schemas import DocumentInfo, ErrorResponse, QueryRequest, QueryResponse
from rag.config import Config, load_config
from rag.llm.base import LLMError, LLMUnavailable
from rag.retrieval.embeddings import EmbeddingError
from rag.retrieval.store import IndexNotFoundError
from rag.workflow.service import RagService

log = logging.getLogger("rag.api")


def _err(status: int, error: str, detail: str, request_id: str | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content=ErrorResponse(error=error, detail=detail,
                                                                    request_id=request_id).model_dump())


def create_app(cfg: Config | None = None, service: RagService | None = None) -> FastAPI:
    cfg = cfg or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service
        app.state.startup_error = None
        if service is None:
            try:
                app.state.service = RagService(cfg)
            except (IndexNotFoundError, EmbeddingError) as exc:
                app.state.startup_error = str(exc)
                log.error("startup failed: %s", exc)
            except Exception as exc:  # pragma: no cover - defensive
                app.state.startup_error = f"unexpected startup failure: {exc}"
                log.exception("startup failed")
        app.state.semaphore = asyncio.Semaphore(cfg.api.max_concurrent_queries)
        yield

    app = FastAPI(title="Offline documentation RAG", version="1.0.0", lifespan=lifespan)

    # ---- error mapping ---------------------------------------------------------
    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        errs = exc.errors()
        first = errs[0] if errs else {}
        kind, msg = str(first.get("type", "")), str(first.get("msg", "invalid request"))
        if kind == "json_invalid":
            return _err(400, "malformed_json", "Request body is not valid JSON.")
        if first.get("loc", [None])[-1] == "question" and kind in {"missing"}:
            return _err(400, "empty_question", "Field 'question' is required.")
        return _err(422, "validation_error", msg)

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _err(exc.status_code, "http_error", str(exc.detail))

    async def require_json(request: Request) -> None:
        ctype = request.headers.get("content-type", "")
        if not ctype.lower().startswith("application/json"):
            raise HTTPException(status_code=415, detail="Content-Type must be application/json.")

    def get_service(request: Request) -> RagService:
        svc: RagService | None = request.app.state.service
        if svc is None:
            raise HTTPException(status_code=503, detail=f"Service not ready: {request.app.state.startup_error}")
        return svc

    # ---- endpoints -------------------------------------------------------------
    @app.post("/query", response_model=QueryResponse, responses={400: {"model": ErrorResponse},
              413: {"model": ErrorResponse}, 415: {"model": ErrorResponse}, 503: {"model": ErrorResponse},
              504: {"model": ErrorResponse}}, dependencies=[Depends(require_json)])
    async def query(body: QueryRequest, request: Request, svc: RagService = Depends(get_service)):
        request_id = uuid.uuid4().hex
        question = body.question
        if not question:
            return _err(400, "empty_question", "Question must not be empty.", request_id)
        if len(question) > cfg.api.max_question_chars:
            return _err(413, "question_too_long",
                        f"Question has {len(question)} characters; limit is {cfg.api.max_question_chars}.", request_id)
        budget = cfg.api.request_timeout_s - cfg.api.deadline_margin_s
        try:
            async with request.app.state.semaphore:
                result: dict[str, Any] = await asyncio.wait_for(
                    asyncio.to_thread(svc.ask, question, budget_s=budget, request_id=request_id),
                    timeout=cfg.api.request_timeout_s,
                )
        except asyncio.TimeoutError:
            return _err(504, "timeout", f"No result within {cfg.api.request_timeout_s:.0f}s.", request_id)
        except LLMUnavailable as exc:
            return _err(503, "llm_unavailable", str(exc), request_id)
        except LLMError as exc:
            return _err(503, "llm_error", str(exc), request_id)
        except Exception:
            log.exception("unhandled error in /query")
            return _err(500, "internal_error", "Unexpected error; see server log.", request_id)
        return QueryResponse(request_id=request_id, **result)

    @app.get("/documents", response_model=list[DocumentInfo])
    async def documents(svc: RagService = Depends(get_service)):
        return [DocumentInfo(name=d["name"], version=d["version"], chunk_count=d["chunk_count"],
                             ingested_at=d["ingested_at"]) for d in svc.store.documents]

    return app


def app_factory() -> FastAPI:
    """Entry point for `uvicorn rag.api.app:app_factory --factory`."""
    return create_app()
