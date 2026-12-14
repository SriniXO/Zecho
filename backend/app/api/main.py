"""Zecho FastAPI app.

Run from backend/:  uvicorn app.api.main:app --reload
Interactive docs:   http://localhost:8000/docs
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from contextlib import asynccontextmanager, contextmanager

import openai
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app import config
from app.agent import run_agent
from app.llm.answer import answer
from app.llm.client import LLMConfigError, complete
from app.llm.providers import describe, model_name
from app.retrieval.search import retrieve

PING_PROMPT = "Reply with exactly one word: pong"
CONFIGS_DIR = config.REPO_ROOT / "backend" / "eval" / "configs"
# Retrieval + LLM settings /ask uses by default. 08 = row 6's chunks with dense search + filter, no reranker:
# retrieval ~0.2 s instead of ~20-45 s on a laptop CPU, tune Recall@5 0.47 (row 4: 0.43, row 6: 0.49).
# Pass "config": "06_contextual_prefix" in a request (or set ASK_CONFIG) for the reranked setting.
ASK_CONFIG = os.getenv("ASK_CONFIG", "08_fast_dense_filter")
_CONFIG_NAME = re.compile(r"^[\w-]+$")
log = logging.getLogger(__name__)
WARMUP_WAIT_S = 180  # longest a question waits for the warm-up before loading the models itself

# Set when the warm-up has finished (or failed). A question that arrives earlier waits for it, instead of
# loading a second copy of the models in parallel (twice the memory, slower for both).
_models_ready = threading.Event()
_warming_up = False


def models_ready() -> bool:
    return not _warming_up or _models_ready.is_set()


def warm_up(name: str = ASK_CONFIG) -> None:
    """Load the models the default config needs, so the first question is not ~20 s slower than the rest."""
    try:
        from app.retrieval import rerank
        from app.retrieval.embed import load_model

        load_model()
        cfg = yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
        if cfg.get("retrieval", {}).get("reranker"):
            rerank.load_model()
        log.info("models loaded for %s", name)
    except Exception:  # noqa: BLE001 - a failed warm-up only means the first question loads them
        log.exception("warm-up failed; models load on the first question instead")
    finally:
        _models_ready.set()


def start_warm_up() -> None:
    """Load the models in the background: /health answers at once and reports ``ready`` when done."""
    global _warming_up
    _warming_up = True
    _models_ready.clear()
    threading.Thread(target=warm_up, daemon=True).start()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("ASK_WARMUP", "1") != "0":  # ASK_WARMUP=0 turns it off (TestClient without `with` skips it)
        start_warm_up()
    yield


app = FastAPI(title="Zecho API", version="0.1.0", lifespan=lifespan)


class HealthResponse(BaseModel):
    status: str
    llm_provider: str | None  # groq, nebius, openai, ...; None when no usable key is set
    llm_model: str
    llm_key_set: bool
    ready: bool = True  # False while the models are still loading after startup (~20 s)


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


def _provider() -> str:
    return describe()[0] or "LLM"


@contextmanager
def upstream_errors():
    """Turn LLM provider and Qdrant failures into clear HTTP errors."""
    try:
        yield
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except openai.RateLimitError as exc:
        raise HTTPException(status_code=429, detail=f"{_provider()} rate limit hit after retries; try again later.") from exc
    except openai.APIStatusError as exc:
        raise HTTPException(status_code=502, detail=f"{_provider()} API error {exc.status_code}: {exc.message}") from exc
    except openai.APIConnectionError as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach the {_provider()} API.") from exc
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
    provider, key_set = describe()
    return HealthResponse(status="ok", llm_provider=provider, llm_model=model_name(), llm_key_set=key_set,
                          ready=models_ready())


@app.get("/llm/test", response_model=LLMTestResponse)
def llm_test() -> LLMTestResponse:
    """Check the LLM is reachable: sends one tiny prompt to the configured provider, never from the cache."""
    with upstream_errors():
        result = complete(PING_PROMPT, use_cache=False)
    return LLMTestResponse(reachable=True, model=result.model, reply=result.text, latency_ms=result.latency_ms)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    """Answer a question about the filings, with page citations; "Cannot answer." when the evidence is missing."""
    name = req.config or ASK_CONFIG
    cfg = load_ask_config(name)
    llm = cfg.get("llm", {})
    start = time.perf_counter()  # latency includes any wait for the warm-up
    if not models_ready():
        _models_ready.wait(WARMUP_WAIT_S)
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
        model=model_name(llm.get("model")),
        cached=a.cached,
        latency_ms=round((time.perf_counter() - start) * 1000, 1),
    )
