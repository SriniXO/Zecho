"""LLM chat wrapper for any OpenAI-compatible provider (Groq, Nebius, OpenAI, OpenRouter, ...).

- The provider, key and model come from the repo-root .env: see ``app/llm/providers.py``.
- Temperature 0 by default.
- Every response is cached on disk, keyed by model, prompt and settings, so reruns cost no tokens.
- HTTP 429 (rate limit) and 5xx errors are retried with exponential backoff by the OpenAI SDK
  (``max_retries``), which also honours the provider's ``retry-after`` header.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from functools import lru_cache

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app import config
from app.llm.providers import LLMConfigError, LLMSettings, model_name, resolve

__all__ = ["LLMConfigError", "LLMResult", "complete"]


@dataclass
class LLMResult:
    text: str
    model: str
    cached: bool
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None


def _cache_key(model: str, system: str | None, prompt: str, temperature: float, max_tokens: int) -> str:
    payload = json.dumps(
        {"model": model, "system": system, "prompt": prompt, "temperature": temperature, "max_tokens": max_tokens},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@lru_cache(maxsize=8)
def _chat_model(settings: LLMSettings, model: str, temperature: float, max_tokens: int) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=config.LLM_MAX_RETRIES,
        api_key=settings.api_key,
        base_url=settings.base_url,
    )


def complete(
    prompt: str,
    *,
    system: str | None = None,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
    use_cache: bool = True,
) -> LLMResult:
    """Send one prompt to the configured LLM and return the answer, reading and writing the disk cache.

    Cached answers need no key, so eval reruns work offline. The cache key holds the model, not the
    provider: the same open model at temperature 0 gives the same answer wherever it runs.
    """
    model = model_name(model)
    cache_file = config.LLM_CACHE_DIR / f"{_cache_key(model, system, prompt, temperature, max_tokens)}.json"

    if use_cache and cache_file.exists():
        start = time.perf_counter()
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        data.update(cached=True, latency_ms=round((time.perf_counter() - start) * 1000, 1))
        return LLMResult(**data)

    messages = ([SystemMessage(system)] if system else []) + [HumanMessage(prompt)]
    start = time.perf_counter()
    reply = _chat_model(resolve(), model, temperature, max_tokens).invoke(messages)
    latency_ms = round((time.perf_counter() - start) * 1000, 1)

    usage = reply.usage_metadata or {}
    result = LLMResult(
        text=str(reply.content),
        model=model,
        cached=False,
        latency_ms=latency_ms,
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
    )
    config.LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(asdict(result), ensure_ascii=False), encoding="utf-8")
    return result
