"""Progress events for the live "Research activity" view (POST /ask/stream).

Pipeline code calls ``emit(stage, status, ...)`` as it works; nothing happens unless a listener is set
with ``listening(fn)``, so the eval and plain /ask pay nothing. The listener lives in a context variable:
code that starts threads must run them in a copy of the context (``run_in_context``) to keep reporting.

Stages, in order (a config shows only those it runs; see ``plan``):
    scope    which filings are searched (company + period from the question)
    search   dense (by meaning) and BM25 (by keyword) search
    merge    RRF fusion of the two result lists
    rerank   the cross-encoder picks the final passages
    compose  the LLM drafts the answer with page citations (agent: calculator + number check)
    answer   the answer is ready
"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from typing import Callable

STAGES = ("scope", "search", "merge", "rerank", "compose", "answer")

_listener: contextvars.ContextVar[Callable[[dict], None] | None] = contextvars.ContextVar("progress", default=None)


def emit(stage: str, status: str, message: str | None = None, detail: str | None = None, **data) -> None:
    """Report progress: ``status`` is "active" (started or still working) or "done"."""
    fn = _listener.get()
    if fn is None:
        return
    event = {"event": "stage", "stage": stage, "status": status}
    if message:
        event["message"] = message
    if detail:
        event["detail"] = detail
    if data:
        event["data"] = data
    fn(event)


def active() -> bool:
    return _listener.get() is not None


@contextmanager
def listening(fn: Callable[[dict], None]):
    token = _listener.set(fn)
    try:
        yield
    finally:
        _listener.reset(token)


def run_in_context(fn: Callable, *args, **kwargs):
    """``fn(*args, **kwargs)`` bound to a copy of the current context, for a worker thread."""
    ctx = contextvars.copy_context()
    return lambda: ctx.run(fn, *args, **kwargs)


def plan(retrieval_cfg: dict) -> list[str]:
    """The stages a retrieval config runs."""
    stages = ["scope", "search"]
    if retrieval_cfg.get("dense", True) and retrieval_cfg.get("bm25"):
        stages.append("merge")
    if retrieval_cfg.get("reranker"):
        stages.append("rerank")
    return stages + ["compose", "answer"]
