"""Qdrant collection and indexing (A2.3).

One collection per chunking (``chunks_{chunker}``, e.g. ``chunks_fixed_800_100``), so each ablation
row picks its index by config. Each point is one chunk:

- id: UUID5 of ``chunk_id`` (stable, so re-indexing overwrites instead of duplicating)
- vector ``dense``: bge-m3, 1,024-dim, cosine (vectors are already normalized; see embed.py)
- payload: every chunk field (doc_name, company, period, year, quarter, filing_type, sector,
  section, page, chunk_type, chunker, n_tokens, text, access_groups, chunk_id)

Payload indexes on the filter fields make metadata filters (A3.4) fast. A second named vector,
sparse ``bm25`` (A3.1, see bm25.py), holds each chunk's BM25 term weights; Qdrant adds the IDF.
"""

import uuid
from collections.abc import Callable, Iterable

import numpy as np
from qdrant_client import QdrantClient, models

from app.config import QDRANT_API_KEY, QDRANT_CLOUD_URL, QDRANT_URL
from app.retrieval import bm25
from app.retrieval.embed import DIM, EmbeddingCache

DENSE = "dense"
BM25 = "bm25"
_ID_NAMESPACE = uuid.UUID("6f1c2b0e-8a7d-4c1e-9b8f-1d2e3f4a5b6c")  # fixed: ids must never change

KEYWORD_FIELDS = ["doc_name", "company", "period", "filing_type", "sector", "section", "chunk_type", "chunker",
                  "access_groups"]
INTEGER_FIELDS = ["year", "quarter", "page"]


def get_client(url: str = QDRANT_URL) -> QdrantClient:
    return QdrantClient(url=url, timeout=60)


def get_cloud_client(**kwargs) -> QdrantClient:
    """The Qdrant Cloud cluster in .env. Its server is newer than our pinned client, which only uses calls that
    both support, so the version warning is switched off."""
    if not QDRANT_CLOUD_URL or not QDRANT_API_KEY:
        raise RuntimeError("Set QDRANT_CLOUD_URL and QDRANT_API_KEY in the repo-root .env")
    return QdrantClient(url=QDRANT_CLOUD_URL, api_key=QDRANT_API_KEY, timeout=60, check_compatibility=False, **kwargs)


def collection_name(chunker: str) -> str:
    return f"chunks_{chunker}"


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_ID_NAMESPACE, chunk_id))


def create_collection(client: QdrantClient, name: str, recreate: bool = False) -> None:
    if client.collection_exists(name):
        if not recreate:
            return
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={DENSE: models.VectorParams(size=DIM, distance=models.Distance.COSINE)},
        sparse_vectors_config={BM25: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    for field in KEYWORD_FIELDS:
        client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)
    for field in INTEGER_FIELDS:
        client.create_payload_index(name, field, models.PayloadSchemaType.INTEGER)


def index_chunks(client: QdrantClient, name: str, chunks: list[dict], cache: EmbeddingCache | None = None,
                 batch_size: int = 256, progress: Callable[[int, int], None] | None = None) -> int:
    """Upsert every chunk with its cached dense vector and its BM25 vector. Fails if any chunk has no
    dense vector yet. Pass all chunks of the collection in one call: BM25 uses their average length."""
    cache = cache if cache is not None else EmbeddingCache()
    missing = sum(not cache.has(c["text"]) for c in chunks)
    if missing:
        raise ValueError(f"{missing} chunks have no cached vector; run `python -m scripts.embed_chunks` first")
    avg_len = bm25.avg_length([c["text"] for c in chunks])
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        client.upsert(name, points=list(_points(batch, cache, avg_len)), wait=True)
        if progress:
            progress(start + len(batch), len(chunks))
    return len(chunks)


def check_collection(client: QdrantClient, name: str, chunks: list[dict], cache: EmbeddingCache,
                     sample: int = 50) -> str | None:
    """Why the collection needs (re)building, or None if it is complete and its vectors are intact.

    Compares the point count, then ``sample`` stored dense vectors with the cache: a Qdrant storage
    folder bind-mounted from Windows came back from every restart with all vectors zeroed (payloads
    intact), which makes search silently random, so the count alone is not enough.
    """
    if not client.collection_exists(name):
        return "missing"
    count = client.count(name, exact=True).count
    if count != len(chunks):
        return f"{count} points, expected {len(chunks)}"
    step = max(1, len(chunks) // sample)
    picked = chunks[::step][:sample]
    points = client.retrieve(name, ids=[point_id(c["chunk_id"]) for c in picked], with_vectors=[DENSE])
    stored = {p.id: p.vector[DENSE] for p in points}
    for c in picked:
        vec = stored.get(point_id(c["chunk_id"]))
        if vec is None:
            return f"chunk {c['chunk_id']} missing"
        if float(np.dot(vec, cache.get(c["text"]))) < 0.999:
            return "stored vectors differ from the cache (zeroed after a restart?)"
    return None


def _points(chunks: Iterable[dict], cache: EmbeddingCache, avg_len: float):
    for c in chunks:
        yield models.PointStruct(
            id=point_id(c["chunk_id"]),
            vector={DENSE: cache.get(c["text"]).tolist(), BM25: bm25.doc_vector(c["text"], avg_len)},
            payload=c,
        )
