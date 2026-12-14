import numpy as np
from qdrant_client import QdrantClient, models

from app.retrieval.embed import DIM, EmbeddingCache, normalize
from app.retrieval.index import DENSE, collection_name, create_collection, index_chunks, point_id


def make_chunks(n):
    return [{"chunk_id": f"TEST_2020_10K::fixed_800_100::{i:04d}", "doc_name": "TEST_2020_10K" if i % 2 else "OTHER_2021_10K",
             "company": "TEST" if i % 2 else "OTHER", "period": "FY2020" if i % 2 else "FY2021", "year": 2020 + (i % 2 == 0),
             "quarter": None, "filing_type": "10-K", "sector": None, "section": None, "page": i, "chunk_type": "text",
             "chunker": "fixed_800_100", "n_tokens": 3, "text": f"chunk text number {i}", "access_groups": []}
            for i in range(n)]


def filled_cache(tmp_path, chunks):
    cache = EmbeddingCache(root=tmp_path)
    vecs = normalize(np.random.default_rng(0).normal(size=(len(chunks), DIM)).astype(np.float32))
    cache.add([c["text"] for c in chunks], vecs)
    return cache, vecs


def test_index_and_search_in_memory(tmp_path):
    client = QdrantClient(":memory:")
    chunks = make_chunks(10)
    cache, vecs = filled_cache(tmp_path, chunks)
    name = collection_name("fixed_800_100")
    create_collection(client, name)
    assert index_chunks(client, name, chunks, cache, batch_size=4) == 10
    assert client.count(name, exact=True).count == 10

    hit = client.query_points(name, query=vecs[3].tolist(), using=DENSE, limit=1, with_payload=True).points[0]
    assert hit.id == point_id(chunks[3]["chunk_id"]) and hit.payload == chunks[3]
    assert abs(hit.score - 1.0) < 1e-4  # cosine of a vector with itself

    only_other = models.Filter(must=[models.FieldCondition(key="company", match=models.MatchValue(value="OTHER"))])
    res = client.query_points(name, query=vecs[3].tolist(), using=DENSE, query_filter=only_other, limit=10).points
    assert res and all(p.payload["company"] == "OTHER" for p in res)


def test_reindexing_overwrites_instead_of_duplicating(tmp_path):
    client = QdrantClient(":memory:")
    chunks = make_chunks(5)
    cache, _ = filled_cache(tmp_path, chunks)
    create_collection(client, "c")
    index_chunks(client, "c", chunks, cache)
    index_chunks(client, "c", chunks, cache)
    assert client.count("c", exact=True).count == 5
    assert point_id("a") == point_id("a") != point_id("b")


def test_missing_vectors_fail_loudly(tmp_path):
    client = QdrantClient(":memory:")
    create_collection(client, "c")
    try:
        index_chunks(client, "c", make_chunks(2), EmbeddingCache(root=tmp_path))
    except ValueError as e:
        assert "no cached vector" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_check_collection_finds_missing_short_and_zeroed(tmp_path):
    from app.retrieval.index import check_collection

    client = QdrantClient(":memory:")
    chunks = make_chunks(12)
    cache, _ = filled_cache(tmp_path, chunks)
    assert check_collection(client, "c", chunks, cache) == "missing"

    create_collection(client, "c")
    index_chunks(client, "c", chunks[:10], cache)
    assert check_collection(client, "c", chunks, cache) == "10 points, expected 12"

    index_chunks(client, "c", chunks, cache)
    assert check_collection(client, "c", chunks, cache, sample=5) is None

    # what a Windows bind mount did after a Qdrant restart: points and payloads kept, vectors zeroed
    client.update_vectors("c", points=[models.PointVectors(id=point_id(c["chunk_id"]), vector={DENSE: [0.0] * DIM})
                                       for c in chunks])
    assert "differ from the cache" in check_collection(client, "c", chunks, cache)
