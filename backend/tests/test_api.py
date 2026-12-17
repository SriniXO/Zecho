"""API tests. No real LLM calls: the LLM wrapper is replaced with a fake."""

import pytest
from fastapi.testclient import TestClient

from app.api import main
from app.llm.client import LLMConfigError, LLMResult


@pytest.fixture
def client():
    return TestClient(main.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert isinstance(body["llm_key_set"], bool)
    assert "llm_provider" in body


def test_llm_test_reachable(client, monkeypatch):
    seen = {}

    def fake_complete(prompt, *, use_cache=True):
        seen.update(prompt=prompt, use_cache=use_cache)
        return LLMResult(text="pong", model="fake-model", cached=False, latency_ms=12.3)

    monkeypatch.setattr(main, "complete", fake_complete)
    r = client.get("/llm/test")
    assert r.status_code == 200
    assert r.json() == {"reachable": True, "model": "fake-model", "reply": "pong", "latency_ms": 12.3}
    assert seen == {"prompt": main.PING_PROMPT, "use_cache": False}  # must really call the LLM


def test_llm_test_without_key_is_503(client, monkeypatch):
    def no_key(*args, **kwargs):
        raise LLMConfigError("No LLM API key set. Add LLM_API_KEY=<your key> to the repo-root .env.")

    monkeypatch.setattr(main, "complete", no_key)
    r = client.get("/llm/test")
    assert r.status_code == 503
    assert "LLM_API_KEY" in r.json()["detail"]


def test_llm_test_is_get_only(client):
    assert client.post("/llm/test").status_code == 405


# --- POST /ask (B6.1): retrieval, answer and agent replaced with fakes ---

from app.agent import AgentAnswer  # noqa: E402
from app.llm.answer import Answer  # noqa: E402

CHUNKS = [{"chunk_id": "3M_2018_10K::x::1", "doc_name": "3M_2018_10K", "page": 59, "section": "Item 8. Financial",
           "chunk_type": "table", "score": 0.9, "text": "Purchases of PP&E | (1,577)"}]


@pytest.fixture
def fake_pipeline(monkeypatch):
    seen = {}

    def fake_retrieve(question, cfg):
        seen["retrieval_cfg"] = cfg
        return CHUNKS

    def fake_answer(question, chunks, **kw):
        return Answer(text="$1,577 million [1].", abstained=False, citations=[{"doc_name": "3M_2018_10K", "page": 59}],
                      model="m", cached=True)

    monkeypatch.setattr(main, "retrieve", fake_retrieve)
    monkeypatch.setattr(main, "answer", fake_answer)
    return seen


def test_ask_returns_answer_citations_and_sources(client, fake_pipeline):
    r = client.post("/ask", json={"question": "What was 3M's FY2018 capex?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "$1,577 million [1]." and body["abstained"] is False
    assert body["citations"] == [{"doc_name": "3M_2018_10K", "page": 59, "page_label": 60,
                                  "company": "3M", "form": "Form 10-K", "date": "FY 2018"}]
    assert body["sources"][0]["n"] == 1 and body["sources"][0]["text"].startswith("Purchases")
    assert body["config"] == main.ASK_CONFIG and body["agent"] is False and body["route"] is None
    # default config is the fast one: row 6's chunks, dense + filter, no reranker
    rc = fake_pipeline["retrieval_cfg"]
    assert rc["reranker"] is False and rc["dense"] is True and rc["metadata_filter"] is True and rc["contextual_prefix"] is True


def test_ask_with_agent(client, monkeypatch):
    def fake_agent(question, cfg):
        return AgentAnswer(text="Cannot answer.", abstained=True, chunks=CHUNKS, kind="numeric")

    monkeypatch.setattr(main, "run_agent", fake_agent)
    body = client.post("/ask", json={"question": "What was 3M's FY2018 capex?", "agent": True}).json()
    assert body["abstained"] is True and body["route"] == "numeric" and body["citations"] == []


def test_ask_picks_another_config(client, fake_pipeline):
    r = client.post("/ask", json={"question": "What was 3M's FY2018 capex?", "config": "01_dense_fixed"})
    assert r.status_code == 200 and fake_pipeline["retrieval_cfg"]["bm25"] is False


@pytest.mark.parametrize("cfg", ["nope", "../../.env", "00_gold_stub"])
def test_ask_rejects_bad_configs(client, fake_pipeline, cfg):
    assert client.post("/ask", json={"question": "What was capex?", "config": cfg}).status_code == 400


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "x" * 1001}])
def test_ask_validates_question(client, payload):
    assert client.post("/ask", json=payload).status_code == 422


def test_ask_when_qdrant_is_down_is_503(client, monkeypatch):
    from qdrant_client.http.exceptions import ResponseHandlingException

    def down(*a, **k):
        raise ResponseHandlingException(ConnectionError("refused"))

    monkeypatch.setattr(main, "retrieve", down)
    r = client.post("/ask", json={"question": "What was 3M's FY2018 capex?"})
    assert r.status_code == 503 and "Qdrant" in r.json()["detail"]


def test_ask_is_post_only(client):
    assert client.get("/ask").status_code == 405


def test_warm_up_loads_the_embedding_model_only_for_the_fast_default(monkeypatch):
    from app.retrieval import embed, rerank

    loaded = []
    monkeypatch.setattr(embed, "load_model", lambda: loaded.append("bge-m3"))
    monkeypatch.setattr(rerank, "load_model", lambda: loaded.append("reranker"))
    main.warm_up("08_fast_dense_filter")
    assert loaded == ["bge-m3"]
    main.warm_up("06_contextual_prefix")
    assert loaded == ["bge-m3", "bge-m3", "reranker"]


def test_health_reports_ready_only_after_the_warm_up(monkeypatch):
    import threading

    from app.retrieval import embed

    release = threading.Event()
    monkeypatch.setattr(embed, "load_model", lambda: release.wait(5))  # a model load that we finish by hand
    main.start_warm_up()
    try:
        assert main.models_ready() is False
        assert TestClient(main.app).get("/health").json()["ready"] is False
        release.set()
        assert main._models_ready.wait(5)
        assert TestClient(main.app).get("/health").json()["ready"] is True
    finally:
        release.set()
        main._models_ready.set()
        monkeypatch.setattr(main, "_warming_up", False)


def test_daily_question_limit(client, fake_pipeline, monkeypatch):
    monkeypatch.setattr(main, "DAILY_QUESTION_LIMIT", 2)
    monkeypatch.setattr(main, "_daily", {"day": None, "count": 0})
    q = {"question": "What was revenue in 2022?"}
    assert client.post("/ask", json=q).status_code == 200
    assert client.post("/ask/stream", json=q).status_code == 200
    blocked = client.post("/ask", json=q)
    assert blocked.status_code == 429
    assert "2 questions a day" in blocked.json()["detail"]
    assert client.post("/ask/stream", json=q).status_code == 429
    main._daily["day"] = "2000-01-01"  # a new day starts the count again
    assert client.post("/ask", json=q).status_code == 200


def test_no_daily_limit_by_default(client, fake_pipeline, monkeypatch):
    monkeypatch.setattr(main, "_daily", {"day": None, "count": 0})
    assert main.DAILY_QUESTION_LIMIT == 0
    for _ in range(3):
        assert client.post("/ask", json={"question": "What was revenue in 2022?"}).status_code == 200


def test_routes_also_answer_under_the_api_prefix(client, fake_pipeline):
    # Hosts like Vercel services forward /api/ask as is; the Vite dev proxy strips /api. Both must work.
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/health").json()["status"] == "ok"
    assert client.post("/api/ask", json={"question": "What was revenue in 2022?"}).status_code == 200
    assert client.get("/apix/health").status_code == 404  # only the exact /api prefix
