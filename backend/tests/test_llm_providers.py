"""LLM provider selection from .env settings, and the client wiring. No network calls."""

import pytest

from app import config
from app.llm import client
from app.llm.providers import DEFAULT_MODEL, LLMConfigError, PROVIDERS, describe, detect_provider, model_name, resolve


@pytest.mark.parametrize("key, provider", [
    ("gsk_abc", "groq"),
    ("v1.abc", "nebius"),
    ("sk-or-v1-abc", "openrouter"),  # must not be taken for OpenAI's "sk-"
    ("sk-proj-abc", "openai"),
    ("fw_abc", "fireworks"),
    ("no-known-prefix", None),
])
def test_detect_provider_from_key_prefix(key, provider):
    assert detect_provider(key) == provider


def test_bare_llm_api_key_picks_provider_from_prefix():
    s = resolve({"LLM_API_KEY": "gsk_abc"})
    assert (s.provider, s.base_url, s.api_key) == ("groq", PROVIDERS["groq"].base_url, "gsk_abc")


def test_explicit_provider_wins_over_prefix():
    s = resolve({"LLM_API_KEY": "sk-abc", "LLM_PROVIDER": "Together"})
    assert (s.provider, s.base_url) == ("together", PROVIDERS["together"].base_url)


def test_provider_own_variable_still_works():
    assert resolve({"GROQ_API_KEY": "gsk_abc"}).provider == "groq"
    assert resolve({"NEBIUS_API_KEY": "v1.abc"}).provider == "nebius"
    assert resolve({"TOGETHER_API_KEY": "no-prefix"}).provider == "together"  # from the variable's name


def test_key_prefix_beats_the_variable_it_was_put_in():
    # a Nebius key pasted into GROQ_API_KEY still goes to Nebius
    assert resolve({"GROQ_API_KEY": "v1.abc"}).provider == "nebius"


def test_llm_api_key_wins_over_provider_variables():
    s = resolve({"LLM_API_KEY": "v1.new", "GROQ_API_KEY": "gsk_old"})
    assert (s.provider, s.api_key) == ("nebius", "v1.new")


def test_named_provider_uses_its_own_variable_first():
    s = resolve({"LLM_PROVIDER": "nebius", "GROQ_API_KEY": "gsk_a", "NEBIUS_API_KEY": "nb-key"})
    assert (s.provider, s.api_key) == ("nebius", "nb-key")


def test_base_url_alone_is_a_custom_provider():
    s = resolve({"LLM_API_KEY": "anything", "LLM_BASE_URL": "http://my-gateway:8080/v1"})
    assert (s.provider, s.base_url) == ("custom", "http://my-gateway:8080/v1")


def test_base_url_overrides_a_providers_address():
    s = resolve({"LLM_API_KEY": "gsk_abc", "LLM_BASE_URL": "http://proxy/v1"})
    assert (s.provider, s.base_url) == ("groq", "http://proxy/v1")


def test_local_provider_needs_no_key():
    s = resolve({"LLM_PROVIDER": "ollama"})
    assert s.base_url == PROVIDERS["ollama"].base_url and s.api_key


@pytest.mark.parametrize("env, message", [
    ({}, "LLM_API_KEY"),
    ({"LLM_API_KEY": "no-known-prefix"}, "LLM_PROVIDER"),
    ({"LLM_PROVIDER": "nope", "LLM_API_KEY": "x"}, "Unknown LLM_PROVIDER"),
    ({"LLM_PROVIDER": "groq"}, "No API key"),
    ({"LLM_API_KEY": "   "}, "LLM_API_KEY"),  # blank counts as missing
])
def test_setup_errors_say_what_to_set(env, message):
    with pytest.raises(LLMConfigError, match=message):
        resolve(env)


def test_describe_never_raises():
    assert describe({}) == (None, False)
    assert describe({"LLM_API_KEY": "gsk_abc"}) == ("groq", True)


def test_model_name_precedence():
    assert model_name("from-config", {}) == "from-config"
    assert model_name(None, {}) == DEFAULT_MODEL
    assert model_name("from-config", {"LLM_MODEL": "override"}) == "override"


class FakeReply:
    content = "pong"
    usage_metadata = {"input_tokens": 3, "output_tokens": 1}


def test_complete_calls_the_configured_provider_and_caches(tmp_path, monkeypatch):
    calls = []

    class FakeChat:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def invoke(self, messages):
            return FakeReply()

    for name in ["LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL", *(p.key_env for p in PROVIDERS.values() if p.key_env)]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_API_KEY", "v1.test")
    monkeypatch.setattr(config, "LLM_CACHE_DIR", tmp_path)
    monkeypatch.setattr(client, "ChatOpenAI", FakeChat)
    client._chat_model.cache_clear()

    first = client.complete("ping", model="some/model")
    second = client.complete("ping", model="some/model")

    assert len(calls) == 1  # the second answer came from the disk cache
    assert calls[0]["base_url"] == PROVIDERS["nebius"].base_url
    assert calls[0]["api_key"] == "v1.test" and calls[0]["model"] == "some/model"
    assert (first.text, first.cached, first.input_tokens) == ("pong", False, 3)
    assert (second.text, second.cached) == ("pong", True)
    client._chat_model.cache_clear()


def test_cached_answers_need_no_key(tmp_path, monkeypatch):
    for name in ["LLM_API_KEY", "LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL",
                 *(p.key_env for p in PROVIDERS.values() if p.key_env)]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "LLM_CACHE_DIR", tmp_path)
    key = client._cache_key(DEFAULT_MODEL, None, "ping", 0.0, 512)
    (tmp_path / f"{key}.json").write_text(
        '{"text": "pong", "model": "%s", "cached": false, "latency_ms": 1.0}' % DEFAULT_MODEL, encoding="utf-8")
    assert client.complete("ping").text == "pong"
    with pytest.raises(LLMConfigError):
        client.complete("not cached")
