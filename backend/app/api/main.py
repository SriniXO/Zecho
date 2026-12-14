"""Zecho FastAPI app.

Run from backend/:  uvicorn app.api.main:app --reload
Interactive docs:   http://localhost:8000/docs
"""

from __future__ import annotations

import os
import re
import time
from contextlib import contextmanager

import groq
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app import config
from app.agent import run_agent
from app.llm.answer import answer
from app.llm.client import LLMConfigError, complete
from app.retrieval.search import retrieve

app = FastAPI(title="Zecho API", version="0.1.0")

PING_PROMPT = "Reply with exactly one word: pong"
CONFIGS_DIR = config.REPO_ROOT / "backend" / "eval" / "configs"
ASK_CONFIG = os.getenv("ASK_CONFIG", "04_hybrid_rerank_filter")  # retrieval + LLM settings /ask uses by default
_CONFIG_NAME = re.compile(r"^[\w-]+$")


class HealthResponse(BaseModel):
    status: str
    llm_model: str
    llm_key_set: bool


class LLMTestResponse(BaseModel):
    reachable: bool
    model: str
    reply: str
    latency_ms: float


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    agent: bool = False  # True: LangGraph agent (router, calculator, self-check, abstention)
    config: str | None = None  # an eval config name (eval/configs/*.yaml); default ASK_CONFIG


class Citation(BaseModel):
    doc_name: str
    page: int  # zero-based, like FinanceBench
    page_label: int  # page + 1, for people


class Source(BaseModel):
    n: int  # the [n] the answer cites
    doc_name: str
    page: int
    section: str | None = None
    chunk_type: str | None = None
    score: float | None = None
    text: str


class AskResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    citations: list[Citation]
    sources: list[Source]
    config: str
    agent: bool
    route: str | None = None  # agent only: numeric / narrative / multi-part
    model: str
    cached: bool
    latency_ms: float


@contextmanager
def upstream_errors():
    """Turn Groq and Qdrant failures into clear HTTP errors."""
    try:
        yield
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except groq.RateLimitError as exc:
        raise HTTPException(status_code=429, detail="Groq rate limit hit after retries; try again later.") from exc
    except groq.APIStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Groq API error {exc.status_code}: {exc.message}") from exc
    except groq.APIConnectionError as exc:
        raise HTTPException(status_code=502, detail="Could not reach the Groq API.") from exc
    except (ResponseHandlingException, UnexpectedResponse) as exc:
        raise HTTPException(status_code=503, detail="Qdrant is not reachable or the index is missing; "
                                                    "run `docker compose up -d qdrant` and build the index.") from exc


def load_ask_config(name: str) -> dict:
    path = CONFIGS_DIR / f"{name}.yaml"
    if not _CONFIG_NAME.match(name) or not path.exists():
        available = sorted(p.stem for p in CONFIGS_DIR.glob("*.yaml"))
        raise HTTPException(status_code=400, detail=f"unknown config {name!r}; available: {available}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg.get("retriever") != "real":
        raise HTTPException(status_code=400, detail=f"config {name!r} does not use real retrieval")
    return cfg


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Server is up. Makes no LLM call."""
    return HealthResponse(status="ok", llm_model=config.GROQ_MODEL, llm_key_set=bool(config.GROQ_API_KEY))


@app.get("/llm/test", response_model=LLMTestResponse)
def llm_test() -> LLMTestResponse:
    """Check the AI (Groq LLM) is reachable: sends one tiny prompt to Groq, never from the cache."""
    with upstream_errors():
        result = complete(PING_PROMPT, use_cache=False)
    return LLMTestResponse(reachable=True, model=result.model, reply=result.text, latency_ms=result.latency_ms)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    """Answer a question about the filings, with page citations; "Cannot answer." when the evidence is missing."""
    name = req.config or ASK_CONFIG
    cfg = load_ask_config(name)
    llm = cfg.get("llm", {})
    start = time.perf_counter()
    route = None
    with upstream_errors():
        if req.agent:
            a = run_agent(req.question, cfg)
            chunks, route = a.chunks, a.kind
        else:
            chunks = retrieve(req.question, cfg["retrieval"])
            a = answer(req.question, chunks, model=llm.get("model"), max_tokens=llm.get("max_tokens", 2048))
    return AskResponse(
        question=req.question,
        answer=a.text,
        abstained=a.abstained,
        citations=[Citation(doc_name=c["doc_name"], page=c["page"], page_label=c["page"] + 1) for c in a.citations],
        sources=[Source(n=i, doc_name=c["doc_name"], page=c["page"], section=c.get("section"),
                        chunk_type=c.get("chunk_type"), score=c.get("score"), text=c["text"])
                 for i, c in enumerate(chunks, 1)],
        config=name,
        agent=req.agent,
        route=route,
        model=llm.get("model") or config.GROQ_MODEL,
        cached=a.cached,
        latency_ms=round((time.perf_counter() - start) * 1000, 1),
    )
