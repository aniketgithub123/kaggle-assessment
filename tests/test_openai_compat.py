"""The real HTTP client against a fake OpenAI-compatible server (stands in for llama-server)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from rag.llm.base import LLMTimeout, LLMUnavailable
from rag.llm.openai_compat import OpenAICompatLLM

SEEN: list[dict] = []


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(body)
        if "SLOW" in body["messages"][-1]["content"]:
            import time; time.sleep(2)
        payload = {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                   "choices": [{"index": 0, "finish_reason": "stop",
                                "message": {"role": "assistant", "content": " hello [1] "}}]}
        data = json.dumps(payload).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def server():
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_request_shape_and_response(server):
    llm = OpenAICompatLLM(server, "local-model", 5)
    assert llm.complete("sys", "usr", max_tokens=7, temperature=0.0) == "hello [1]"
    req = SEEN[-1]
    assert req["model"] == "local-model" and req["max_tokens"] == 7 and req["cache_prompt"] is True
    assert [m["role"] for m in req["messages"]] == ["system", "user"]


def test_timeout_and_unavailable(server):
    with pytest.raises(LLMTimeout):
        OpenAICompatLLM(server, "m", 5).complete("s", "SLOW", max_tokens=5, timeout=0.5)
    with pytest.raises((LLMUnavailable, LLMTimeout)):     # Windows may report a refused port as a timeout
        OpenAICompatLLM("http://127.0.0.1:9/v1", "m", 3).complete("s", "u", max_tokens=5)
