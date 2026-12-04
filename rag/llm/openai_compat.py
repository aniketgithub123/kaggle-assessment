"""Client for any OpenAI-compatible LOCAL server (llama.cpp `llama-server`, Ollama, vLLM)."""
from __future__ import annotations

import openai
from openai import OpenAI

from rag.llm.base import LLM, LLMError, LLMTimeout, LLMUnavailable


class OpenAICompatLLM(LLM):
    def __init__(self, base_url: str, model: str, default_timeout: float) -> None:
        # the key is ignored by local servers; the client never leaves the configured base_url
        self.client = OpenAI(base_url=base_url, api_key="local", max_retries=0, timeout=default_timeout)
        self.model = model
        self.default_timeout = default_timeout

    def complete(self, system: str, user: str, *, max_tokens: int, temperature: float = 0.0,
                 timeout: float | None = None) -> str:
        try:
            resp = self.client.with_options(timeout=timeout or self.default_timeout).chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_tokens=max_tokens,
                temperature=temperature,
                extra_body={"cache_prompt": True},   # llama.cpp: reuse the shared evidence prefix
            )
        except openai.APITimeoutError as exc:
            raise LLMTimeout(str(exc)) from exc
        except openai.APIConnectionError as exc:
            raise LLMUnavailable(f"Local LLM server not reachable: {exc}") from exc
        except openai.APIStatusError as exc:
            if exc.status_code in (502, 503):
                raise LLMUnavailable(f"Local LLM server not ready (HTTP {exc.status_code})") from exc
            raise LLMError(f"LLM server error: HTTP {exc.status_code}") from exc
        return (resp.choices[0].message.content or "").strip()
