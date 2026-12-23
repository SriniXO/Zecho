"""Retrieval: question -> top-k chunks from Qdrant, best first (A2.4, A3.1-A3.4, A5.1).

The interface agreed in docs/TODO.md:

    retrieve(question, cfg) -> list[chunk]       # chunk = every payload field (doc_name, page, text, ...) + score, rank
    retrieve_batch([question, ...], cfg)         # eval: question vectors embedded together, cached on disk

For the agent (A5.1):

    retrieve(question, cfg, filters={...}, exclude=[chunk_id, ...])
    retrieve_many([sub_query, ...], cfg, filters={...})     # multi-part questions

``filters`` (from the router) replaces the filters read from the question text, so it works even
when ``metadata_filter`` is off. Keys, all optional: ``doc_names`` (exact filings), or ``company``
(name or list, as in documents.jsonl, e.g. "Johnson & Johnson"), ``years`` (list of int) and
``quarter`` (1-4), resolved like the question filters (latest year, nearest later filing).
``exclude`` skips chunks already used (for the self-check retry, see rewrite.py).

``cfg`` is either an eval config (keys under ``retrieval:``) or just that section; each ablation
row switches one key on:

    chunking: fixed_800_100   which collection (chunks_{chunking}); section_800_100 = tables + sections (row 5)
    contextual_prefix: false  use the chunks that start with "[company | type | period | section]" (row 6)
    dense: true               bge-m3 vector search
    bm25: false               BM25 keyword search; with dense, fused by RRF (row 2)
    reranker: false           bge-reranker-v2-m3 over the top ``rerank_candidates`` (row 3)
    metadata_filter: false    search only the filings of the company/period in the question (row 4)
    top_k: 5
    candidates: 50            per search list, before fusion / reranking
    rerank_candidates: 30

Unknown keys (typos), a config with neither dense nor bm25, or top_k < 1 raise instead of silently
running another pipeline, so an ablation row can never report numbers for a component it did not run.
"""

import re
from functools import lru_cache
from itertools import zip_longest

import numpy as np
from qdrant_client import QdrantClient, models

from app import config, progress
from app.retrieval import bm25, rerank
from app.retrieval import filters as qfilters
from app.retrieval.embed import embed_queries, load_query_model, normalize
from app.retrieval.index import BM25, DENSE, collection_name, get_client, get_cloud_client, point_id

RRF_K = 60
DEFAULTS = {"chunking": "fixed_800_100", "top_k": 5, "dense": True, "bm25": False, "reranker": False,
            "metadata_filter": False, "contextual_prefix": False, "candidates": 50, "rerank_candidates": 30}


def retrieval_config(cfg: dict | None) -> dict:
    """Defaults overlaid with ``cfg['retrieval']`` (or ``cfg`` itself if it is the section)."""
    cfg = cfg or {}
    section = cfg.get("retrieval", cfg) or {}
    unknown = set(section) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown retrieval option(s): {sorted(unknown)}; known: {sorted(DEFAULTS)}")
    out = DEFAULTS | section
    if not (out["dense"] or out["bm25"]):
        raise ValueError("retrieval needs dense or bm25 (or both)")
    if int(out["top_k"]) < 1:
        raise ValueError("retrieval.top_k must be at least 1")
    return out


@lru_cache(maxsize=16)
def _client(collection: str) -> QdrantClient:
    """Qdrant Cloud if it is set up and holds the collection, else the local Qdrant (the other ablation rows)."""
    if config.QDRANT_CLOUD_URL:
        cloud = get_cloud_client()
        if cloud.collection_exists(collection):
            return cloud
    return get_client()


@lru_cache(maxsize=1024)
def _query_vector(question: str) -> tuple[float, ...]:
    """Same model and settings as the chunks (embed.py); kept in memory, not in the shared shard folder."""
    vec = np.array(load_query_model().embed_documents([question]), dtype=np.float32)
    return tuple(normalize(vec)[0].tolist())


def _search(collection: str, using: str, query, limit: int, flt, client: QdrantClient | None = None) -> list[dict]:
    hits = (client or _client(collection)).query_points(collection, query=query, using=using, limit=limit,
                                              query_filter=flt, with_payload=True).points
    return [{**h.payload, "score": h.score} for h in hits]


def rrf(lists: list[list[dict]], k: int = RRF_K) -> list[dict]:
    """Reciprocal Rank Fusion: score = sum of 1 / (k + rank) over the lists a chunk appears in."""
    fused: dict[str, dict] = {}
    for hits in lists:
        for rank, c in enumerate(hits, start=1):
            entry = fused.setdefault(c["chunk_id"], {**c, "score": 0.0})
            entry["score"] += 1.0 / (k + rank)
    return sorted(fused.values(), key=lambda c: -c["score"])


def doc_names(question: str, cfg: dict, explicit: dict | None) -> list[str] | None:
    """Filings to search: the router's explicit filters if given, else the question's (row 4 on), else all."""
    if explicit:
        if explicit.get("doc_names"):
            return list(explicit["doc_names"])
        return qfilters.docs_for(explicit.get("company"), explicit.get("years") or (), explicit.get("quarter"))
    return qfilters.filter_docs(question) if cfg.get("metadata_filter") else None


def build_filter(docs: list[str] | None, exclude: list[str] | None) -> models.Filter | None:
    must = [models.FieldCondition(key="doc_name", match=models.MatchAny(any=docs))] if docs else []
    must_not = [models.HasIdCondition(has_id=[point_id(c) for c in exclude])] if exclude else []
    return models.Filter(must=must, must_not=must_not) if must or must_not else None


def retrieve_many(queries: list[str], cfg: dict | None = None, *, filters: dict | None = None,
                  exclude: list[str] | None = None) -> list[dict]:
    """One search per sub-query; results interleaved (best of each first), duplicates dropped.
    Up to ``top_k`` per sub-query, so every part of a multi-part question keeps its evidence."""
    lists = [retrieve(q, cfg, filters=filters, exclude=exclude) for q in queries]
    out, seen = [], set()
    for rank in zip_longest(*lists):
        for c in rank:
            if c and c["chunk_id"] not in seen:
                seen.add(c["chunk_id"])
                out.append(c)
    return out


def retrieve_batch(questions: list[str], cfg: dict | None = None, client: QdrantClient | None = None,
                   query_cache=None) -> list[list[dict]]:
    """``retrieve`` for many questions; question vectors are embedded together and cached on disk."""
    retrieval_config(cfg)  # fail on a bad config before embedding anything
    vecs = embed_queries(questions, query_cache)
    return [retrieve(q, cfg, client, query_vector=v) for q, v in zip(questions, vecs)]


_MONTH_YEAR = re.compile(r"\b(January|February|March|April|May|June|July|August|September|October|November|"
                         r"December)\b(?:\s+\d{1,2},?)?\s+((?:19|20)\d{2})\b", re.IGNORECASE)


def _scope_message(question: str, rc: dict, explicit: dict | None) -> str:
    """'Looking for Johnson & Johnson filings relevant to August 2023.' (progress view)."""
    if not (explicit or rc.get("metadata_filter")):
        return "Searching every filing: this setting does not narrow by company or period."
    names = qfilters.companies(question)
    if explicit and explicit.get("company"):
        names = [explicit["company"]] if isinstance(explicit["company"], str) else list(explicit["company"])
    who = " and ".join(names) if names else "the company's"
    m = _MONTH_YEAR.search(question)
    yrs, qtr = qfilters.years(question), qfilters.quarter(question)
    when = (f"{m.group(1).capitalize()} {m.group(2)}" if m else
            f"Q{qtr} {max(yrs)}" if qtr and yrs else f"fiscal {max(yrs)}" if yrs else "")
    return f"Looking for {who} filings" + (f" relevant to {when}." if when else ".")


def _report_scope(question: str, rc: dict, explicit: dict | None, docs: list[str] | None) -> None:
    progress.emit("scope", "active", _scope_message(question, rc, explicit))
    if docs:
        detail = f"Searching {len(docs)} filing{'s' if len(docs) != 1 else ''}."
    elif rc.get("metadata_filter") or explicit:
        detail = "No company recognised in the question: searching every filing."
    else:
        detail = "Searching every filing."
    progress.emit("scope", "done", detail=detail, filings=docs or [])


def retrieve(question: str, cfg: dict | None = None, client: QdrantClient | None = None,
             query_vector=None, *, filters: dict | None = None, exclude: list[str] | None = None) -> list[dict]:
    """Top ``top_k`` chunks for one question, best first, each with ``score`` and ``rank`` (1 = best).

    While a progress listener is set (app.progress), reports each stage: scope, search, merge, rerank.
    """
    rc = retrieval_config(cfg)
    top_k = int(rc["top_k"])
    several = rc["reranker"] or (rc["dense"] and rc["bm25"])
    limit = int(rc["candidates"]) if several else top_k
    collection = collection_name(rc["chunking"] + ("_prefix" if rc["contextual_prefix"] else ""))
    docs = doc_names(question, rc, filters)
    if progress.active():
        _report_scope(question, rc, filters, docs)
    flt = build_filter(docs, exclude)

    ways = " and ".join(w for w, on in (("by meaning", rc["dense"]), ("by keyword", rc["bm25"])) if on)
    progress.emit("search", "active", f"Searching passages {ways}.")
    lists = []
    if rc["dense"]:
        vec = [float(x) for x in query_vector] if query_vector is not None else list(_query_vector(question))
        lists.append(_search(collection, DENSE, vec, limit, flt, client))
        progress.emit("search", "active", detail=f"Search by meaning: {len(lists[-1])} matches.")
    if rc["bm25"]:
        lists.append(_search(collection, BM25, bm25.query_vector(question), limit, flt, client))
        progress.emit("search", "active", detail=f"Search by keyword: {len(lists[-1])} matches.")
    progress.emit("search", "done")
    if len(lists) == 1:
        hits = lists[0]
    else:
        progress.emit("merge", "active", "Combining both result lists. Passages found by both searches appear once.")
        hits = rrf(lists)
        progress.emit("merge", "done", detail=f"{len(hits)} unique passages.")

    if rc["reranker"]:
        n = min(len(hits), int(rc["rerank_candidates"]))
        progress.emit("rerank", "active", f"Comparing {n} passages with your question.")
        hits = rerank.rerank(question, hits[:n], top_k)
        progress.emit("rerank", "done", detail=f"Selected {min(len(hits), top_k)} passages for the answer.")
    elif hits:
        last = "merge" if len(lists) > 1 else "search"
        progress.emit(last, "done", detail=f"Kept the {min(len(hits), top_k)} best passages for the answer.")
    return [c | {"rank": i} for i, c in enumerate(hits[:top_k], start=1)]
