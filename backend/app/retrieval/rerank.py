"""Cross-encoder reranking with bge-reranker-v2-m3 (A3.3).

The reranker reads the question and each candidate chunk together and scores how well the chunk
answers it: much better than vector or keyword similarity, but slow on CPU, so only the top
30-50 fused candidates are reranked and the best ``top_k`` kept.

Runs through sentence-transformers' ``CrossEncoder`` (the class LangChain's
``HuggingFaceCrossEncoder`` wraps; that wrapper lives in ``langchain-community``, which is being
retired). Scores are cached on disk per (model, question, chunk text), so reruns are instant.
"""

import hashlib
import json
from functools import lru_cache

from app import config

MODEL_NAME = "BAAI/bge-reranker-v2-m3"
MODEL_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"  # pinned
MAX_LENGTH = 1024  # question + an 800-token chunk fit
CACHE_DIR = config.CACHE_DIR / "rerank"


def _hash(*parts: str) -> str:
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def load_model():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(MODEL_NAME, revision=MODEL_REVISION, max_length=MAX_LENGTH, device="cpu")


def scores(question: str, texts: list[str], model=None) -> list[float]:
    """Relevance score per text (higher = better), from the cache where possible."""
    path = CACHE_DIR / f"{_hash(MODEL_NAME, MODEL_REVISION, question)}.json"
    cached = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    keys = [_hash(t) for t in texts]
    missing = [i for i, k in enumerate(keys) if k not in cached]
    if missing:
        model = model or load_model()
        new = model.predict([(question, texts[i]) for i in missing], batch_size=4)
        cached.update({keys[i]: float(s) for i, s in zip(missing, new)})
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cached), encoding="utf-8")
    return [cached[k] for k in keys]


def rerank(question: str, chunks: list[dict], top_k: int, model=None) -> list[dict]:
    s = scores(question, [c["text"] for c in chunks], model)
    ranked = sorted(zip(s, range(len(chunks))), key=lambda x: -x[0])
    return [{**chunks[i], "score": score} for score, i in ranked[:top_k]]
