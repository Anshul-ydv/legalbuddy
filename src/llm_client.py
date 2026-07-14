"""Provider-agnostic LLM client.

Supports two backends selected via config:
  - "openai": OpenAI API or any OpenAI-compatible endpoint (Ollama, vLLM,
    Together, Groq, ...). Set OPENAI_BASE_URL to target a local/self-hosted server.
  - "local":  A Hugging Face transformers model running on the local machine
    (fully open-source, no API key needed).

Both expose the same ``complete(...)`` interface so the rest of the pipeline is
agnostic to the backend.
"""
from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod

from .config import Settings

logger = logging.getLogger(__name__)


class LLMClient(ABC):
    """Common interface for all LLM backends."""

    @abstractmethod
    def complete(self, system: str, user: str, max_tokens: int = 1024,
                 temperature: float = 0.0) -> str:
        """Return the model's text completion for a system+user prompt."""
        raise NotImplementedError


class OpenAIClient(LLMClient):
    """Client for OpenAI or any OpenAI-compatible chat completions endpoint."""

    def __init__(self, settings: Settings):
        from openai import OpenAI

        if not settings.openai_api_key and not settings.openai_base_url:
            raise ValueError(
                "OPENAI_API_KEY is not set. Add it to .env, or set "
                "LLM_PROVIDER=local to use an open-source model."
            )
        self._client = OpenAI(
            api_key=settings.openai_api_key or "not-needed",
            base_url=settings.openai_base_url,
        )
        self._model = settings.openai_model

    def complete(self, system: str, user: str, max_tokens: int = 1024,
                 temperature: float = 0.0) -> str:
        # Simple retry with backoff for transient rate/network errors.
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                resp = self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                return (resp.choices[0].message.content or "").strip()
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                wait = 2 ** attempt
                logger.warning("LLM call failed (attempt %d): %s; retrying in %ds",
                               attempt + 1, exc, wait)
                time.sleep(wait)
        raise RuntimeError(f"LLM call failed after retries: {last_exc}")


class LocalHFClient(LLMClient):
    """Client backed by a local Hugging Face transformers model."""

    def __init__(self, settings: Settings):
        from transformers import pipeline  # lazy import; heavy dependency

        logger.info("Loading local model %s (first run downloads weights)...",
                    settings.local_model)
        self._pipe = pipeline(
            "text-generation",
            model=settings.local_model,
            device_map="auto",
        )

    def complete(self, system: str, user: str, max_tokens: int = 1024,
                 temperature: float = 0.0) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        out = self._pipe(
            messages,
            max_new_tokens=max_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 0.01),
        )
        # transformers returns the full conversation; grab the assistant reply.
        generated = out[0]["generated_text"]
        if isinstance(generated, list):
            return generated[-1]["content"].strip()
        return str(generated).strip()


def get_llm_client(settings: Settings) -> LLMClient:
    """Factory that returns the configured LLM client."""
    provider = settings.llm_provider.lower()
    if provider == "openai":
        return OpenAIClient(settings)
    if provider == "local":
        return LocalHFClient(settings)
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r} "
                     "(expected 'openai' or 'local').")
