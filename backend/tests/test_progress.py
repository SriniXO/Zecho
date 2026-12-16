"""Live progress (Research activity): events from retrieve() and the /ask/stream endpoint. No Qdrant, no LLM."""

import json

import pytest
from fastapi.testclient import TestClient

from app import progress
from app.api import main
from app.llm.answer import Answer
from app.retrieval import search

Q = "What is the amount of the gain accruing to JnJ from the Consumer Health separation, as of August 30, 2023?"
JNJ = "JOHNSON_JOHNSON_2023_8K_dated-2023-08-30"


def chunk(i, doc=JNJ):
    return {"chunk_id": f"{doc}::c::{i}", "doc_name": doc, "page": i, "text": f"text {i}", "score": 1 / (i + 1)}


@pytest.fixture
def fake_search(monkeypatch):
    dense = [chunk(i) for i in range(12)]
    keyword = [chunk(i) for i in range(6, 18)]  # 6 overlap with dense -> 18 unique
    monkeypatch.setattr(search, "_query_vector", lambda q: (0.0,) * 4)
    monkeypatch.setattr(search.bm25, "query_vector", lambda q: None)
    monkeypatch.setattr(search, "_search", lambda coll, using, query, limit, flt, client=None:
                        dense if using == search.DENSE else keyword)
    monkeypatch.setattr(search.rerank, "rerank", lambda q, hits, k: hits[:k])
    monkeypatch.setattr(search, "doc_names", lambda q, rc, explicit: [JNJ])


def collect(fn):
    events = []
    with progress.listening(events.append):
        fn()
    return events


CFG = {"chunking": "section_800_100", "dense": True, "bm25": True, "reranker": True, "metadata_filter": True,
       "contextual_prefix": True, "top_k": 5}


def test_retrieve_reports_every_stage_in_order(fake_search):
    events = collect(lambda: search.retrieve(Q, CFG))
    stages = [(e["stage"], e["status"]) for e in events]
    assert stages[0] == ("scope", "active") and ("scope", "done") in stages
    order = [s for s, _ in stages]
    assert order.index("scope") < order.index("search") < order.index("merge") < order.index("rerank")

    text = {(e["stage"], e["status"]): e for e in events}
    assert text[("scope", "active")]["message"] == "Looking for Johnson & Johnson filings relevant to August 2023."
    assert text[("scope", "done")]["data"]["filings"] == [JNJ]
    details = [e.get("detail") for e in events if e["stage"] == "search"]
    assert "Search by meaning: 12 matches." in details and "Search by keyword: 12 matches." in details
    assert text[("merge", "done")]["detail"] == "18 unique passages."
    assert text[("rerank", "active")]["message"] == "Comparing 18 passages with your question."
    assert text[("rerank", "done")]["detail"] == "Selected 5 passages for the answer."


def test_dense_only_config_has_no_merge_or_rerank(fake_search):
    cfg = {**CFG, "bm25": False, "reranker": False}
    events = collect(lambda: search.retrieve(Q, cfg))
    assert {e["stage"] for e in events} == {"scope", "search"}
    assert events[-1]["detail"] == "Kept the 5 best passages for the answer."
    assert progress.plan(cfg) == ["scope", "search", "compose", "answer"]
    assert progress.plan(CFG) == list(progress.STAGES)


def test_no_listener_means_no_events(fake_search):
    assert search.retrieve(Q, CFG)  # emit() is a no-op: nothing to collect, nothing breaks


def test_threads_keep_reporting_with_run_in_context():
    from concurrent.futures import ThreadPoolExecutor
    events = []
    with progress.listening(events.append), ThreadPoolExecutor(2) as pool:
        jobs = [progress.run_in_context(progress.emit, "search", "active", detail=str(i)) for i in range(2)]
        list(pool.map(lambda job: job(), jobs))
    assert sorted(e["detail"] for e in events) == ["0", "1"]


# --- POST /ask/stream ---

@pytest.fixture
def fake_pipeline(monkeypatch):
    def fake_retrieve(question, cfg):
        progress.emit("search", "active", "Searching passages by meaning.")
        progress.emit("search", "done", detail="Kept the 1 best passages for the answer.")
        return [chunk(3)]

    monkeypatch.setattr(main, "retrieve", fake_retrieve)
    monkeypatch.setattr(main, "answer", lambda q, chunks, **kw: Answer(
        text="Approximately $20 billion. [1]", abstained=False, citations=[{"doc_name": JNJ, "page": 3}],
        model="m", cached=True))


def stream(client, **body):
    r = client.post("/ask/stream", json={"question": Q, **body})
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/x-ndjson")
    return [json.loads(line) for line in r.text.splitlines()]


def test_stream_sends_plan_progress_then_answer(fake_pipeline):
    events = stream(TestClient(main.app))
    assert events[0]["event"] == "plan" and events[0]["stages"][-2:] == ["compose", "answer"]
    stages = [(e["stage"], e["status"]) for e in events if e["event"] == "stage"]
    assert stages == [("search", "active"), ("search", "done"), ("compose", "active"), ("compose", "done"),
                      ("answer", "done")]
    compose = next(e for e in events if e.get("stage") == "compose")
    assert compose["message"] == "Using the 1 selected passages to draft an answer with page citations."
    last = events[-1]
    assert last["event"] == "answer" and last["data"]["answer"] == "Approximately $20 billion. [1]"
    assert last["data"]["citations"][0]["form"] == "Form 8-K"


def test_stream_reports_errors_as_a_last_line(monkeypatch):
    def broken(question, cfg):
        raise main.HTTPException(status_code=503, detail="Qdrant is not reachable")

    monkeypatch.setattr(main, "retrieve", broken)
    events = stream(TestClient(main.app))
    assert events[-1] == {"event": "error", "status": 503, "detail": "Qdrant is not reachable"}


def test_stream_unknown_config_is_400():
    assert TestClient(main.app).post("/ask/stream", json={"question": Q, "config": "nope"}).status_code == 400
