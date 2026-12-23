"""bge-m3 dense embeddings (A2.2), with an on-disk cache so nothing is embedded twice.

Vectors are 1,024-dim float32, normalized to length 1 (use cosine distance in Qdrant).
Chunks and questions use the same model with no instruction prefix.

Cache
-----
``data/processed/embeddings/{model}/shard_*.npz``; each shard holds ``keys`` (one hex string
per text) and ``vectors`` (float32, n x 1024). The key is ``cache_key(model, text)``: a hash of
the model id, its revision and the exact text, so a changed chunk is re-embedded, an unchanged
one never is, and identical text in two chunkings shares one vector.

Shards can come from anywhere that uses the same key: this module (local CPU) or
``backend/notebooks/embed_chunks_colab.ipynb`` (free GPU). Drop a shard into the folder and it
is picked up.
"""

import hashlib
import time
import uuid
from functools import lru_cache
from pathlib import Path

import httpx
import numpy as np

from app import config
from app.config import PROCESSED_DIR  # also loads .env (HF_HOME) before any Hugging Face import

MODEL_NAME = "BAAI/bge-m3"
MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"  # pinned: same weights locally and on Colab
DIM = 1024
EMBEDDINGS_DIR = PROCESSED_DIR / "embeddings"


def cache_key(text: str, model: str = MODEL_NAME, revision: str = MODEL_REVISION) -> str:
    """Must stay identical to the copy in notebooks/embed_chunks_colab.ipynb."""
    return hashlib.sha256(f"{model}@{revision}\x00{text}".encode("utf-8")).hexdigest()


class EmbeddingCache:
    def __init__(self, model: str = MODEL_NAME, revision: str = MODEL_REVISION, root: Path = EMBEDDINGS_DIR):
        self.model, self.revision = model, revision
        self.dir = root / model.replace("/", "__")
        self._index: dict[str, tuple[int, int]] = {}  # key -> (shard number, row)
        self._shards: list[np.ndarray] = []
        if self.dir.exists():
            for path in sorted(self.dir.glob("shard_*.npz")):
                self._load(path)

    def _load(self, path: Path) -> None:
        with np.load(path) as z:
            keys, vecs = z["keys"], z["vectors"].astype(np.float32)
        if vecs.ndim != 2 or vecs.shape[1] != DIM or len(keys) != len(vecs):
            raise ValueError(f"bad shard {path}: keys {keys.shape}, vectors {vecs.shape}")
        n = len(self._shards)
        self._shards.append(vecs)
        for row, k in enumerate(keys):
            self._index.setdefault(str(k), (n, row))

    def __len__(self) -> int:
        return len(self._index)

    def key(self, text: str) -> str:
        return cache_key(text, self.model, self.revision)

    def has(self, text: str) -> bool:
        return self.key(text) in self._index

    def get(self, text: str) -> np.ndarray | None:
        hit = self._index.get(self.key(text))
        return None if hit is None else self._shards[hit[0]][hit[1]]

    def add(self, texts: list[str], vectors: np.ndarray) -> None:
        """Save one shard to disk (so an interrupted run keeps every finished batch)."""
        if not texts:
            return
        vectors = np.asarray(vectors, dtype=np.float32)
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"shard_{time.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:8]}.npz"
        tmp = path.with_suffix(".part.npz")
        np.savez(tmp, keys=np.array([self.key(t) for t in texts]), vectors=vectors)
        tmp.replace(path)
        self._load(path)


@lru_cache(maxsize=2)
def load_model(model: str = MODEL_NAME, revision: str = MODEL_REVISION):
    """LangChain wrapper around sentence-transformers, on CPU, normalized output."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model,
        model_kwargs={"device": "cpu", "revision": revision},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 8},
    )


class EmbeddingServiceError(RuntimeError):
    """The hosted embedding service failed; the message is safe to show (no account id or token)."""


class CloudflareEmbeddings:
    """bge-m3 on Cloudflare Workers AI, for live questions: nothing to load, about 0.5 s a call.

    Checked against the local model on the 50 tuning questions: cosine >= 0.99998, same top 5 for all of them.
    """

    URL = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/@cf/baai/bge-m3"
    RETRY_WAITS_S = (1, 3)  # after a timeout, HTTP 429 or 5xx

    def __init__(self, account: str, token: str, transport: httpx.BaseTransport | None = None):
        self._url = self.URL.format(account=account)
        self._http = httpx.Client(headers={"Authorization": f"Bearer {token}"}, timeout=20, transport=transport)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        for wait in (*self.RETRY_WAITS_S, None):
            try:
                resp = self._http.post(self._url, json={"text": texts})
                problem = f"HTTP {resp.status_code}"
                if resp.status_code == 200:
                    vectors = resp.json()["result"]["data"]
                    if len(vectors) != len(texts) or any(len(v) != DIM for v in vectors):
                        raise EmbeddingServiceError("Cloudflare returned embeddings of an unexpected shape.")
                    return vectors
                if resp.status_code != 429 and resp.status_code < 500:
                    break  # a wrong account id or token does not fix itself
            except httpx.TransportError as exc:
                problem = type(exc).__name__
            if wait is not None:
                time.sleep(wait)
        raise EmbeddingServiceError(f"Cloudflare could not embed the question ({problem}). Check CLOUDFLARE_ACCOUNT_ID "
                                    "and CLOUDFLARE_API_TOKEN, or the free daily limit; without them the local "
                                    "model is used.")


@lru_cache(maxsize=1)
def _cloudflare(account: str, token: str) -> CloudflareEmbeddings:
    return CloudflareEmbeddings(account, token)


def load_query_model():
    """The model for live questions: Cloudflare's bge-m3 when it is set up in .env, else the local one."""
    if config.CLOUDFLARE_ACCOUNT_ID and config.CLOUDFLARE_API_TOKEN:
        return _cloudflare(config.CLOUDFLARE_ACCOUNT_ID, config.CLOUDFLARE_API_TOKEN)
    return load_model()


def embed_texts(texts: list[str], cache: EmbeddingCache | None = None, model=None,
                save_every: int = 64, progress=None) -> np.ndarray:
    """Vectors for ``texts`` (n x 1024), from the cache where possible.

    Missing texts are embedded with the local model and saved every ``save_every`` texts.
    ``progress(done, total)`` is called after each save.
    """
    cache = cache if cache is not None else EmbeddingCache()
    missing = list(dict.fromkeys(t for t in texts if not cache.has(t)))  # unique, in order
    if missing:
        model = model or load_model(cache.model, cache.revision)
        for i in range(0, len(missing), save_every):
            batch = missing[i : i + save_every]
            cache.add(batch, normalize(np.array(model.embed_documents(batch), dtype=np.float32)))
            if progress:
                progress(i + len(batch), len(missing))
    return np.stack([cache.get(t) for t in texts]) if texts else np.zeros((0, DIM), np.float32)


QUERIES_DIR = EMBEDDINGS_DIR / "queries"  # question vectors, kept apart from chunk vectors


def embed_query(question: str, cache: EmbeddingCache | None = None, model=None) -> np.ndarray:
    """One question vector (1024,), same model and settings as chunks.

    Without ``cache`` nothing is written to disk (an API would otherwise add a file per question);
    use ``embed_queries`` to embed and cache a whole question set in one shard.
    """
    if cache is not None:
        return embed_texts([question], cache, model)[0]
    model = model or load_model()
    return normalize(np.array([model.embed_query(question)], dtype=np.float32))[0]


def embed_queries(questions: list[str], cache: EmbeddingCache | None = None, model=None) -> np.ndarray:
    """Question vectors (n x 1024), cached under ``QUERIES_DIR`` (one shard per new batch)."""
    cache = cache if cache is not None else EmbeddingCache(root=QUERIES_DIR)
    return embed_texts(questions, cache, model, save_every=max(len(questions), 1))


def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)
