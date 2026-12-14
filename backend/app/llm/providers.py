"""Which LLM provider to call, worked out from the repo-root .env.

Every provider below speaks the OpenAI chat-completions API, so one client works for all of them:
only the address, the key and the model names differ. Settings (all optional except a key):

- ``LLM_API_KEY``: the key, from any provider. A provider's own variable also works
  (``GROQ_API_KEY``, ``NEBIUS_API_KEY``, ``OPENAI_API_KEY``, ...), so older .env files keep working.
- ``LLM_PROVIDER``: a name from ``PROVIDERS``. Needed only when the key's prefix is not recognised.
- ``LLM_BASE_URL``: any other OpenAI-compatible server (vLLM, LM Studio, a company gateway, ...).
  Overrides the provider's address.
- ``LLM_MODEL``: the model for every call. Overrides the model pinned in the eval configs, because
  providers name models differently (check yours with ``python -m scripts.llm_models``).

The provider is chosen in this order: ``LLM_PROVIDER``, then the key's prefix (``gsk_`` = Groq, ...),
then the name of the variable the key came from. ``LLM_BASE_URL`` alone needs no provider name.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

DEFAULT_MODEL = "openai/gpt-oss-20b"  # used when neither LLM_MODEL nor the eval config names a model


class LLMConfigError(RuntimeError):
    """The LLM cannot be called because of local setup (no key, unknown provider)."""


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    key_env: str | None  # the provider's own .env variable, if any
    key_prefixes: tuple[str, ...] = ()  # how its keys start, to recognise a bare LLM_API_KEY
    needs_key: bool = True


# Order matters for prefixes: "sk-or-" (OpenRouter) must be tried before "sk-" (OpenAI).
PROVIDERS: dict[str, Provider] = {p.name: p for p in [
    Provider("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", ("gsk_",)),
    Provider("nebius", "https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY", ("v1.",)),
    Provider("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", ("sk-or-",)),
    Provider("openai", "https://api.openai.com/v1", "OPENAI_API_KEY", ("sk-",)),
    Provider("together", "https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    Provider("fireworks", "https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY", ("fw_",)),
    Provider("deepinfra", "https://api.deepinfra.com/v1/openai", "DEEPINFRA_API_KEY"),
    Provider("ollama", "http://localhost:11434/v1", None, needs_key=False),  # local, no key
]}


@dataclass(frozen=True)
class LLMSettings:
    provider: str  # a PROVIDERS name, or "custom" for LLM_BASE_URL alone
    base_url: str
    api_key: str


def _get(env: Mapping[str, str], name: str) -> str:
    return (env.get(name) or "").strip()


def detect_provider(key: str) -> str | None:
    """The provider a key belongs to, from its prefix; None if not recognised."""
    for p in PROVIDERS.values():
        if any(key.startswith(prefix) for prefix in p.key_prefixes):
            return p.name
    return None


def resolve(env: Mapping[str, str] | None = None) -> LLMSettings:
    """Provider, address and key from the environment (.env is loaded by app.config)."""
    env = os.environ if env is None else env
    name = _get(env, "LLM_PROVIDER").lower()
    base_url = _get(env, "LLM_BASE_URL")
    if name and name not in PROVIDERS:
        raise LLMConfigError(f"Unknown LLM_PROVIDER {name!r}. Use one of {', '.join(PROVIDERS)}, "
                             "or set LLM_BASE_URL to any OpenAI-compatible server.")

    key, key_var_provider = _get(env, "LLM_API_KEY"), None
    if not key:  # a provider's own variable: the named provider's first, then any that is set
        named = [PROVIDERS[name]] if name else []
        for p in named + [p for p in PROVIDERS.values() if p not in named]:
            if p.key_env and _get(env, p.key_env):
                key, key_var_provider = _get(env, p.key_env), p.name
                break

    name = name or (detect_provider(key) if key else None) or key_var_provider
    if not name and not base_url:
        if not key:
            raise LLMConfigError("No LLM API key set. Add LLM_API_KEY=<your key> to the repo-root .env "
                                 "(Groq, Nebius, OpenAI, OpenRouter or any OpenAI-compatible provider).")
        raise LLMConfigError("Could not tell which provider this LLM key is for. Set LLM_PROVIDER "
                             f"({', '.join(PROVIDERS)}) or LLM_BASE_URL in the repo-root .env.")

    provider = PROVIDERS.get(name) if name else None
    if not key and (provider is None or provider.needs_key):
        raise LLMConfigError(f"No API key for LLM provider {name or base_url!r}. Add LLM_API_KEY=<your key> "
                             "to the repo-root .env.")
    return LLMSettings(provider=name or "custom",
                       base_url=base_url or provider.base_url,
                       api_key=key or "not-needed")  # the OpenAI client needs a non-empty key


def model_name(model: str | None = None, env: Mapping[str, str] | None = None) -> str:
    """The model to call: LLM_MODEL if set, else the one asked for (eval config), else DEFAULT_MODEL."""
    env = os.environ if env is None else env
    return _get(env, "LLM_MODEL") or model or DEFAULT_MODEL


def describe(env: Mapping[str, str] | None = None) -> tuple[str | None, bool]:
    """(provider name or None, whether a usable key is set), without raising: for /health."""
    try:
        return resolve(env).provider, True
    except LLMConfigError:
        return None, False
