"""LLM interface. Swapping models is a config change (llm.provider / base_url / model)."""
from __future__ import annotations

from abc import ABC, abstractmethod

from rag.config import Config


class LLMError(RuntimeError):
    """Generic failure of the language model."""


class LLMUnavailable(LLMError):
    """The model server cannot be reached / is not loaded (-> HTTP 503)."""


class LLMTimeout(LLMError):
    """The model did not answer within the allowed time."""


class LLM(ABC):
    @abstractmethod
    def complete(self, system: str, user: str, *, max_tokens: int, temperature: float = 0.0,
                 timeout: float | None = None) -> str: ...


def make_llm(cfg: Config) -> LLM:
    if cfg.llm.provider == "stub":
        from rag.llm.stub import StubLLM
        return StubLLM()
    from rag.llm.openai_compat import OpenAICompatLLM
    return OpenAICompatLLM(cfg.llm.base_url, cfg.llm.model, cfg.llm.timeout_s)
