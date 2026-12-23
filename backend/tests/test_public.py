"""What changes when anyone can reach the server (Vercel, or PUBLIC_DEMO=1)."""

import json
import os
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app import config
from app.api import main, usage

Q = {"question": "What was revenue in 2022?"}


@pytest.fixture
def public(monkeypatch):
    monkeypatch.setattr(config, "PUBLIC", True)
    return TestClient(main.app)


def test_public_server_hides_the_llm_test(public, monkeypatch):
    monkeypatch.setattr(main, "complete", lambda *a, **k: pytest.fail("called the LLM"))
    assert public.get("/llm/test").status_code == 404
    assert public.get("/api/llm/test").status_code == 404


@pytest.mark.parametrize("path", ["/ask", "/ask/stream"])
def test_public_server_refuses_other_configs(public, monkeypatch, path):
    monkeypatch.setattr(main, "retrieve", lambda *a, **k: pytest.fail("searched"))
    r = public.post(path, json=Q | {"config": "06_contextual_prefix"})
    assert r.status_code == 400
    assert main.load_ask_config(main.ASK_CONFIG)["retrieval"]["reranker"] is False


def test_questions_are_counted_per_day_and_old_days_forgotten():
    client = QdrantClient(":memory:")
    assert [usage.add_question("2026-01-01", client) for _ in range(3)] == [1, 2, 3]
    assert usage.add_question("2026-01-02", client) == 1
    assert client.count(usage.COLLECTION).count == 1


def test_limit_uses_the_shared_count(monkeypatch):
    counts = iter([80, 81])
    monkeypatch.setattr(config, "QDRANT_CLOUD_URL", "https://cluster")
    monkeypatch.setattr(usage, "add_question", lambda day: next(counts))
    main.count_question(80)  # the 80th question is still answered
    with pytest.raises(main.HTTPException) as err:
        main.count_question(80)
    assert err.value.status_code == 429


def test_vercel_settings():
    code = ("import json; from app import config; from app.api import main; print(json.dumps([config.PUBLIC, "
            "main.DAILY_QUESTION_LIMIT, config.DATA_DIR == config.BACKEND_DIR / 'data', "
            "config.REPO_ROOT in config.LLM_CACHE_DIR.parents, main.CONFIGS_DIR.exists()]))")
    env = {**os.environ, "VERCEL": "1", "DAILY_QUESTION_LIMIT": ""}
    out = subprocess.run([sys.executable, "-c", code], cwd=config.BACKEND_DIR, env=env, capture_output=True, text=True)
    assert json.loads(out.stdout) == [True, 80, True, False, True], out.stderr
