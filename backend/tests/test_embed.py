import json
import os
from pathlib import Path

import numpy as np
import pytest

from app.retrieval.embed import DIM, EmbeddingCache, cache_key, embed_query, embed_texts

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "embed_chunks_colab.ipynb"


class FakeModel:
    """Stand-in for bge-m3: deterministic unnormalized vectors, counts texts it embeds."""

    def __init__(self):
        self.seen = []

    def embed_documents(self, texts):
        self.seen.extend(texts)
        return [np.random.default_rng(abs(hash(t)) % 2**32).normal(size=DIM) * 3 for t in texts]


def test_notebook_uses_the_same_cache_key():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    src = next("".join(c["source"]) for c in cells if "def cache_key" in "".join(c["source"]))
    ns = {}
    exec(src.split("with open(")[0], ns)  # constants + cache_key, without reading the chunk file
    for text in ["Revenue was $5 million.", "", "ünïcode — 3M\n\ttable"]:
        assert ns["cache_key"](text) == cache_key(text)


def test_key_depends_on_text_model_and_revision():
    assert cache_key("a") != cache_key("b")
    assert cache_key("a") != cache_key("a", model="other/model")
    assert cache_key("a") != cache_key("a", revision="abc")


def test_embed_caches_to_disk_and_never_embeds_twice(tmp_path):
    model = FakeModel()
    cache = EmbeddingCache(root=tmp_path)
    texts = ["alpha", "beta", "alpha", "gamma"]
    vecs = embed_texts(texts, cache, model, save_every=2)

    assert vecs.shape == (4, DIM) and vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)
    assert np.array_equal(vecs[0], vecs[2])
    assert model.seen == ["alpha", "beta", "gamma"]  # duplicates embedded once
    assert len(list(cache.dir.glob("shard_*.npz"))) == 2  # saved every 2 texts

    reloaded = EmbeddingCache(root=tmp_path)  # a new run reads the shards from disk
    again = embed_texts(texts + ["delta"], reloaded, model)
    assert model.seen[3:] == ["delta"]
    assert np.allclose(again[:4], vecs)
    assert embed_query("beta", reloaded, model).shape == (DIM,)


def test_bad_shard_rejected(tmp_path):
    cache = EmbeddingCache(root=tmp_path)
    cache.dir.mkdir(parents=True)
    np.savez(cache.dir / "shard_bad.npz", keys=np.array(["k"]), vectors=np.zeros((1, 384), np.float32))
    with pytest.raises(ValueError):
        EmbeddingCache(root=tmp_path)


@pytest.mark.skipif(not os.getenv("Zecho_MODEL_TESTS"), reason="loads bge-m3 (~2 min on CPU); set Zecho_MODEL_TESTS=1")
def test_real_bge_m3(tmp_path):
    cache = EmbeddingCache(root=tmp_path)
    revenue = "Net sales increased 3.5% to $32.8 billion in 2018, driven by organic growth."
    other = "The company's headquarters is located in St. Paul, Minnesota."
    q = embed_query("What was 3M's revenue in 2018?", cache)
    docs = embed_texts([revenue, other], cache)
    assert q.shape == (DIM,) and np.isclose(np.linalg.norm(q), 1.0, atol=1e-4)
    assert q @ docs[0] > q @ docs[1]
