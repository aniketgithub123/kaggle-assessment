import pytest
from fastapi.testclient import TestClient

from rag.api.app import create_app
from rag.llm.base import LLMUnavailable
from rag.llm.stub import StubLLM
from rag.retrieval.embeddings import HashEmbedder
from rag.workflow.service import RagService
from tests.conftest import make_cfg


@pytest.fixture()
def client(cfg, service):
    with TestClient(create_app(cfg, service)) as c:
        yield c


def test_query_ok_and_schema(client):
    r = client.post("/query", json={"question": "What arguments does resource.prlimit take?"})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"request_id", "answer", "refused", "citations", "retrieved", "retained", "verified",
                         "retries", "termination", "latency_s"}


def test_refusal_is_200(client):
    r = client.post("/query", json={"question": "What is the private administrator password for production?"})
    assert r.status_code == 200 and r.json()["refused"] is True


def test_validation_codes(client, cfg):
    assert client.post("/query", json={"question": "   "}).status_code == 400
    assert client.post("/query", json={}).status_code == 400
    assert client.post("/query", json={"question": "x" * (cfg.api.max_question_chars + 1)}).status_code == 413
    assert client.post("/query", content="question=hi", headers={"content-type": "text/plain"}).status_code == 415
    assert client.post("/query", content="{bad", headers={"content-type": "application/json"}).status_code == 400
    assert client.post("/query", json={"question": 5}).status_code == 422
    assert client.post("/query", json={"question": "hi", "category": "x"}).status_code == 422
    assert client.get("/query").status_code == 405


def test_documents(client):
    r = client.get("/documents")
    assert r.status_code == 200
    docs = {d["name"]: d for d in r.json()}
    assert set(docs) == {"python", "pandas", "numpy", "fastapi", "pydantic"}
    assert docs["python"]["chunk_count"] > 0 and docs["python"]["ingested_at"]


def test_llm_down_is_503_not_500(cfg):
    class Down(StubLLM):
        def complete(self, *a, **k):
            raise LLMUnavailable("connection refused")
    svc = RagService(cfg, embedder=HashEmbedder(), llm=Down())
    with TestClient(create_app(cfg, svc)) as c:
        r = c.post("/query", json={"question": "What arguments does resource.prlimit take?"})
        assert r.status_code == 503 and r.json()["error"] == "llm_unavailable"


def test_missing_index_is_503(base_dir, tmp_path):
    bad = make_cfg(base_dir, paths={"index_dir": str(tmp_path / "nope")})
    with TestClient(create_app(bad)) as c:
        assert c.get("/documents").status_code == 503
        assert c.post("/query", json={"question": "hello"}).status_code == 503


def test_hard_timeout_is_504(cfg, base_dir):
    import time
    c2 = make_cfg(base_dir, api={"request_timeout_s": 1.5, "deadline_margin_s": 0.0})
    class Slow(StubLLM):
        def complete(self, *a, **k):
            time.sleep(2.5)
            return "x"
    svc = RagService(cfg, embedder=HashEmbedder(), llm=Slow())
    with TestClient(create_app(c2, svc)) as c:
        r = c.post("/query", json={"question": "What arguments does resource.prlimit take?"})
        assert r.status_code == 504 and r.json()["error"] == "timeout"
