"""Zecho FastAPI app.

Run from backend/:  uvicorn app.api.main:app --reload
Interactive docs:   http://localhost:8000/docs
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import threading
import time
from contextlib import asynccontextmanager, contextmanager

import openai
import yaml
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, RedirectResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app import config, progress
from app.agent import run_agent
from app.api import filings, usage
from app.llm.answer import answer
from app.llm.client import LLMConfigError, complete
from app.llm.providers import describe, model_name
from app.retrieval.embed import EmbeddingServiceError
from app.retrieval.search import retrieve

PING_PROMPT = "Reply with exactly one word: pong"
CONFIGS_DIR = config.BACKEND_DIR / "eval" / "configs"
# Retrieval + LLM settings /ask uses by default. 08 = row 6's chunks with dense search + filter, no reranker:
# retrieval ~0.2 s instead of ~20-45 s on a laptop CPU, tune Recall@5 0.47 (row 4: 0.43, row 6: 0.49).
# Pass "config": "06_contextual_prefix" in a request (or set ASK_CONFIG) for the reranked setting.
ASK_CONFIG = os.getenv("ASK_CONFIG", "08_fast_dense_filter")
_CONFIG_NAME = re.compile(r"^[\w-]+$")
log = logging.getLogger(__name__)
WARMUP_WAIT_S = 180  # longest a question waits for the warm-up before loading the models itself
# Most questions a day (UTC) the server answers, for a public deployment on one free LLM key.
# 0 = no limit, the default except on a public server (80). Counted per question, before any LLM call;
# agent mode counts as one.
DAILY_QUESTION_LIMIT = int(os.getenv("DAILY_QUESTION_LIMIT") or ("80" if config.PUBLIC else "0"))
_daily = {"day": None, "count": 0}
_daily_lock = threading.Lock()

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
        from app.retrieval.embed import load_query_model

        load_query_model()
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

API_PREFIX = "/api"


class StripApiPrefix:
    """Serve every route under /api too: /api/ask -> /ask.

    The page always calls /api/...; the Vite dev proxy strips the prefix, but a host that forwards the
    original path (Vercel services, a plain reverse proxy) does not. Paths without /api work as before.
    """

    def __init__(self, asgi_app):
        self.app = asgi_app

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] in ("http", "websocket") and (path == API_PREFIX or path.startswith(API_PREFIX + "/")):
            scope = {**scope, "path": path[len(API_PREFIX):] or "/",
                     "raw_path": (path[len(API_PREFIX):] or "/").encode()}
        await self.app(scope, receive, send)


app.add_middleware(StripApiPrefix)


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
    company: str | None = None  # "Johnson & Johnson"
    form: str | None = None  # "Form 8-K"
    date: str | None = None  # "Aug 30, 2023", "Q2 2024" or "FY 2018"


class Source(BaseModel):
    n: int  # the [n] the answer cites
    doc_name: str
    page: int
    company: str | None = None
    form: str | None = None
    date: str | None = None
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


def _labels(doc_name: str) -> dict:
    info = filings.filing_info(doc_name, with_pages=False)
    return {"company": info["company"], "form": info["form"], "date": info["date_short"]}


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
        raise HTTPException(status_code=503, detail="Qdrant is not reachable or the index is missing. "
                                                    "Local: run `docker compose up -d qdrant` and build the index. "
                                                    "Qdrant Cloud: check that the cluster is running.") from exc
    except EmbeddingServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


def count_question(limit: int | None = None) -> None:
    """Count one question against today's limit; HTTP 429 when the limit is reached."""
    limit = DAILY_QUESTION_LIMIT if limit is None else limit
    if limit <= 0:
        return
    today = time.strftime("%Y-%m-%d", time.gmtime())
    if config.QDRANT_CLOUD_URL:  # several servers can run at once, so they share one count
        with upstream_errors():
            count = usage.add_question(today)
    else:
        with _daily_lock:
            if _daily["day"] != today:
                _daily["day"], _daily["count"] = today, 0
            _daily["count"] += 1
            count = _daily["count"]
    if count > limit:
        raise HTTPException(status_code=429, detail=f"This demo answers {limit} questions a day and has "
                                                    "reached that limit. Try again tomorrow (UTC).")


def load_ask_config(name: str) -> dict:
    if config.PUBLIC and name != ASK_CONFIG:  # other configs load a 2.3 GB reranker or need the local index
        raise HTTPException(status_code=400, detail="This server only answers with its default config.")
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
    if config.PUBLIC:  # every call costs tokens, outside the daily limit
        raise HTTPException(status_code=404, detail="Not Found")
    with upstream_errors():
        result = complete(PING_PROMPT, use_cache=False)
    return LLMTestResponse(reachable=True, model=result.model, reply=result.text, latency_ms=result.latency_ms)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    """Answer a question about the filings, with page citations; "Cannot answer." when the evidence is missing."""
    name = req.config or ASK_CONFIG
    cfg = load_ask_config(name)
    count_question()
    return _answer(req, name, cfg)


def _answer(req: AskRequest, name: str, cfg: dict) -> AskResponse:
    llm = cfg.get("llm", {})
    start = time.perf_counter()  # latency includes any wait for the warm-up
    if not models_ready():
        progress.emit("scope", "active", "Loading the search models (only after the server starts)…")
        _models_ready.wait(WARMUP_WAIT_S)
    route = None
    with upstream_errors():
        if req.agent:
            a = run_agent(req.question, cfg)
            chunks, route = a.chunks, a.kind
        else:
            chunks = retrieve(req.question, cfg["retrieval"])
            progress.emit("compose", "active",
                          f"Using the {len(chunks)} selected passages to draft an answer with page citations.")
            a = answer(req.question, chunks, model=llm.get("model"), max_tokens=llm.get("max_tokens", 2048))
    progress.emit("compose", "done")
    return AskResponse(
        question=req.question,
        answer=a.text,
        abstained=a.abstained,
        citations=[Citation(doc_name=c["doc_name"], page=c["page"], page_label=c["page"] + 1,
                            **_labels(c["doc_name"])) for c in a.citations],
        sources=[Source(n=i, doc_name=c["doc_name"], page=c["page"], **_labels(c["doc_name"]),
                        section=c.get("section"), chunk_type=c.get("chunk_type"), score=c.get("score"),
                        text=c["text"])
                 for i, c in enumerate(chunks, 1)],
        config=name,
        agent=req.agent,
        route=route,
        model=model_name(llm.get("model")),
        cached=a.cached,
        latency_ms=round((time.perf_counter() - start) * 1000, 1),
    )


STREAM_END = object()


@app.post("/ask/stream")
def ask_stream(req: AskRequest) -> StreamingResponse:
    """/ask with live progress, as newline-delimited JSON (one event per line):

        {"event": "plan", "stages": ["scope", "search", ..., "answer"]}       the stages this config runs
        {"event": "stage", "stage": "search", "status": "active"|"done", "message"?, "detail"?, "data"?}
        {"event": "answer", "data": <the /ask response>}                      last line on success
        {"event": "error", "status": 503, "detail": "..."}                     last line on failure
    """
    name = req.config or ASK_CONFIG
    cfg = load_ask_config(name)  # a bad config is still a plain HTTP 400
    count_question()  # so is the daily limit (429)
    events: queue.Queue = queue.Queue()

    def listener(event: dict) -> None:
        files = event.get("data", {}).get("filings")
        if files:  # readable labels for the filings searched: "Form 8-K · Aug 30, 2023"
            labels = []
            for doc in files:
                info = filings.filing_info(doc, with_pages=False)
                labels.append({"doc_name": doc, "company": info["company"],
                               "label": f"{info['form']} · {info['date_short']}"})
            event = {**event, "data": {**event["data"], "filings": labels}}
        events.put(event)

    def work() -> None:
        try:
            with progress.listening(listener):
                result = _answer(req, name, cfg)
            events.put({"event": "stage", "stage": "answer", "status": "done"})
            events.put({"event": "answer", "data": result.model_dump()})
        except HTTPException as exc:
            events.put({"event": "error", "status": exc.status_code, "detail": exc.detail})
        except Exception as exc:  # noqa: BLE001 - the client must always get a last line
            log.exception("/ask/stream failed")
            events.put({"event": "error", "status": 500, "detail": f"Internal error: {exc}"})
        finally:
            events.put(STREAM_END)

    def lines():
        yield json.dumps({"event": "plan", "stages": progress.plan(cfg["retrieval"])}) + "\n"
        threading.Thread(target=work, daemon=True).start()
        while (event := events.get()) is not STREAM_END:
            yield json.dumps(event) + "\n"

    # X-Accel-Buffering: no proxy (nginx) should hold the lines back.
    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# --- filings for the citation viewer ---

class FilingResponse(BaseModel):
    doc_name: str
    company: str
    form: str  # "Form 8-K"
    date: str  # "August 30, 2023", "Q2 2024" or "FY 2018"
    date_short: str  # "Aug 30, 2023"
    n_pages: int


class PassageRequest(BaseModel):
    claim: str = Field(max_length=4000)  # the answer sentence that cites this page
    question: str = Field(default="", max_length=1000)


class PassageResponse(BaseModel):
    width: float  # page size in PDF points; boxes are in the same units, origin top left
    height: float
    boxes: list[list[float]]  # [x0, y0, x1, y1] per highlighted line; [] when no passage matches
    text: str


@contextmanager
def filing_errors():
    try:
        yield
    except filings.FilingNotFound as exc:
        raise HTTPException(status_code=404, detail=f"filing or page not found: {exc}") from exc
    except filings.FilingUnavailable as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/filings/{doc_name}", response_model=FilingResponse)
def filing(doc_name: str) -> FilingResponse:
    """Readable labels and page count of a filing."""
    with filing_errors():
        filings.pdf_path(doc_name)
        return FilingResponse(doc_name=doc_name, **filings.filing_info(doc_name))


@app.get("/filings/{doc_name}/pdf")
def filing_pdf(doc_name: str) -> Response:
    """The filing's PDF, shown in the browser (open it at a page with #page=N)."""
    with filing_errors():
        if config.ON_VERCEL and (link := filings.pdf_link(doc_name)):
            return RedirectResponse(link, status_code=302, headers={"Cache-Control": "no-store"})
        path = filings.pdf_path(doc_name)
    return FileResponse(path, media_type="application/pdf", content_disposition_type="inline",
                        filename=path.name)


@app.get("/filings/{doc_name}/pages/{page}/image")
def filing_page_image(doc_name: str, page: int, scale: float = Query(2.0, ge=0.5, le=4.0)) -> Response:
    """One page (zero-based) as a PNG."""
    with filing_errors():
        png = filings.render_page(doc_name, page, round(scale, 1))
    return Response(png, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.post("/filings/{doc_name}/pages/{page}/passage", response_model=PassageResponse)
def filing_passage(doc_name: str, page: int, req: PassageRequest) -> PassageResponse:
    """Where on the page the cited passage is: the text that best supports ``claim``."""
    with filing_errors():
        return PassageResponse(**filings.find_passage(doc_name, page, req.claim, req.question))
