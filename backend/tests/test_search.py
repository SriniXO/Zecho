import numpy as np
import pytest
from qdrant_client import QdrantClient

from app.retrieval import bm25, filters, rerank, search
from app.retrieval.embed import DIM, EmbeddingCache, normalize
from app.retrieval.index import collection_name, create_collection, index_chunks
from app.retrieval.search import retrieval_config, retrieve, retrieve_batch
from tests.test_index import filled_cache, make_chunks


@pytest.fixture
def indexed(tmp_path, monkeypatch):
    client = QdrantClient(":memory:")
    chunks = make_chunks(10)
    chunks[7]["text"] = "capital expenditure purchases of property plant and equipment"
    cache, vecs = filled_cache(tmp_path, chunks)
    create_collection(client, collection_name("fixed_800_100"))
    index_chunks(client, collection_name("fixed_800_100"), chunks, cache)
    monkeypatch.setattr(search, "_client", lambda _collection: client)
    # question "3 ..." -> chunk 3's vector, so dense search puts chunk 3 first
    monkeypatch.setattr(search, "_query_vector", lambda q: tuple(vecs[int(q.split()[0])].tolist()))
    return chunks


def test_dense_returns_payload_and_score_best_first(indexed):
    out = search.retrieve("3", {"chunking": "fixed_800_100", "dense": True, "top_k": 5})
    assert len(out) == 5
    assert out[0]["chunk_id"] == indexed[3]["chunk_id"] and out[0]["page"] == 3 and out[0]["text"]
    assert abs(out[0]["score"] - 1.0) < 1e-4
    assert [c["score"] for c in out] == sorted((c["score"] for c in out), reverse=True)


def test_top_k_and_defaults(indexed):
    assert len(search.retrieve("1", {"top_k": 2})) == 2
    assert len(search.retrieve("1")) == 5


def test_bm25_alone_finds_the_keyword_chunk(indexed):
    out = search.retrieve("1 capital expenditure", {"dense": False, "bm25": True, "top_k": 3})
    assert out[0]["chunk_id"] == indexed[7]["chunk_id"]


def test_hybrid_fuses_both_lists(indexed):
    out = search.retrieve("3 capital expenditure", {"dense": True, "bm25": True, "top_k": 2})
    assert {c["chunk_id"] for c in out} == {indexed[3]["chunk_id"], indexed[7]["chunk_id"]}


def test_metadata_filter_limits_docs(indexed, monkeypatch):
    monkeypatch.setattr(search.qfilters, "filter_docs", lambda q: ["OTHER_2021_10K"])
    out = search.retrieve("3", {"metadata_filter": True, "top_k": 10})
    assert out and all(c["doc_name"] == "OTHER_2021_10K" for c in out)


def test_reranker_reorders_candidates(indexed, monkeypatch, tmp_path):
    class FakeModel:  # prefers the keyword chunk
        def predict(self, pairs, batch_size=4):
            return [1.0 if "capital" in text else 0.0 for _, text in pairs]

    monkeypatch.setattr(rerank, "CACHE_DIR", tmp_path / "rerank")
    monkeypatch.setattr(rerank, "load_model", lambda: FakeModel())
    out = search.retrieve("3", {"reranker": True, "top_k": 2, "rerank_candidates": 10})
    assert out[0]["chunk_id"] == indexed[7]["chunk_id"] and out[0]["score"] == 1.0
    # second call comes from the disk cache (a model that raises is never used)
    monkeypatch.setattr(rerank, "load_model", lambda: (_ for _ in ()).throw(AssertionError("cache missed")))
    assert search.retrieve("3", {"reranker": True, "top_k": 2, "rerank_candidates": 10}) == out


def test_no_search_list_raises(indexed):
    with pytest.raises(ValueError):
        search.retrieve("1", {"dense": False})


def test_contextual_prefix_picks_the_prefix_collection(indexed, monkeypatch):
    seen = []
    monkeypatch.setattr(search, "_search", lambda collection, *a: seen.append(collection) or [])
    search.retrieve("1", {"chunking": "section_800_100", "contextual_prefix": True})
    assert seen == ["chunks_section_800_100_prefix"]


def test_rrf():
    a = [{"chunk_id": "x"}, {"chunk_id": "y"}]
    b = [{"chunk_id": "y"}, {"chunk_id": "z"}]
    out = search.rrf([a, b])
    assert [c["chunk_id"] for c in out] == ["y", "x", "z"]
    assert out[0]["score"] == pytest.approx(1 / 62 + 1 / 61)


def test_bm25_vectors():
    assert bm25.tokenize("What is the FY2018 CapEx of 3M?") == ["2018", "capex", "3m"]
    q = bm25.query_vector("capex capex 3m")
    assert len(q.indices) == 2 and q.values == [1.0, 1.0]
    short, long = bm25.doc_vector("capex", 1.0), bm25.doc_vector("capex " + "word " * 9, 1.0)
    w_short = dict(zip(short.indices, short.values))[bm25.term_id("capex")]
    w_long = dict(zip(long.indices, long.values))[bm25.term_id("capex")]
    assert w_short > w_long  # same term count, longer chunk -> lower weight


DOCS = [
    {"doc_name": "3M_2018_10K", "company": "3M", "year": 2018, "quarter": None},
    {"doc_name": "3M_2022_10K", "company": "3M", "year": 2022, "quarter": None},
    {"doc_name": "3M_2023Q2_10Q", "company": "3M", "year": 2023, "quarter": 2},
    {"doc_name": "PFIZER_2021_10K", "company": "Pfizer", "year": 2021, "quarter": None},
    {"doc_name": "JOHNSON_JOHNSON_2022_10K", "company": "Johnson & Johnson", "year": 2022, "quarter": None},
    {"doc_name": "BLOCK_2022_10K", "company": "Block", "year": 2022, "quarter": None},
]


@pytest.mark.parametrize("question,expected", [
    ("What is the FY2018 capex for 3M?", ["3M_2018_10K"]),
    ("Is 3M capital-intensive based on FY22 data?", ["3M_2022_10K"]),
    ("Does 3M have a healthy quick ratio for Q2 of FY2023?", ["3M_2023Q2_10Q"]),
    ("3M 3 year average capex FY2016 - FY2018", ["3M_2018_10K"]),           # latest year mentioned
    ("Did Pfizer's net income jump in 2019?", ["PFIZER_2021_10K"]),          # no 2019 filing: next later one
    ("How much has JnJ grown in FY2022?", ["JOHNSON_JOHNSON_2022_10K"]),     # alias
    ("Who are 3M's main customers?", ["3M_2018_10K", "3M_2022_10K", "3M_2023Q2_10Q"]),  # no period
    ("What was Block's revenue in FY2022?", ["BLOCK_2022_10K"]),
    ("Which block of shares was sold?", None),                              # ordinary word, no company
    ("What is the revenue in FY2022?", None),                               # no company: no filter
])
def test_filter_docs(monkeypatch, question, expected):
    monkeypatch.setattr(filters, "_documents", lambda: DOCS)
    assert filters.filter_docs(question) == expected


def test_aliases_do_not_match_inside_words():
    assert filters.companies("Sales and AMD-like margins") == ["AMD"]  # "aes" inside "sales" is not AES


# --- agent support (A5.1, A5.2) ---

def test_explicit_filters_work_without_metadata_filter(indexed):
    out = search.retrieve("3", {"top_k": 10}, filters={"doc_names": ["OTHER_2021_10K"]})
    assert out and all(c["doc_name"] == "OTHER_2021_10K" for c in out)


def test_router_filters_by_company_and_year(indexed, monkeypatch):
    monkeypatch.setattr(filters, "_documents", lambda: [
        {"doc_name": "OTHER_2021_10K", "company": "OTHER", "year": 2021, "quarter": None},
        {"doc_name": "TEST_2020_10K", "company": "TEST", "year": 2020, "quarter": None}])
    out = search.retrieve("3", {"top_k": 10}, filters={"company": "TEST", "years": [2020]})
    assert out and all(c["doc_name"] == "TEST_2020_10K" for c in out)


def test_exclude_skips_seen_chunks(indexed):
    first = search.retrieve("3", {"top_k": 3})
    again = search.retrieve("3", {"top_k": 3}, exclude=[c["chunk_id"] for c in first])
    assert len(again) == 3 and not {c["chunk_id"] for c in first} & {c["chunk_id"] for c in again}


def test_retrieve_many_interleaves_and_dedupes(indexed):
    out = search.retrieve_many(["3", "5", "3"], {"top_k": 2})
    ids = [c["chunk_id"] for c in out]
    assert ids[:2] == [indexed[3]["chunk_id"], indexed[5]["chunk_id"]]  # best of each sub-query first
    assert len(ids) == len(set(ids)) <= 6


def test_retry_rewrites_keeps_filter_and_skips_seen(indexed, monkeypatch):
    from app.retrieval import rewrite

    class Result:
        text = '\n"5 capital expenditure"\n'

    monkeypatch.setattr(rewrite, "complete", lambda *a, **k: Result())
    assert rewrite.rewrite_query("anything") == "5 capital expenditure"
    out = rewrite.retrieve_retry("3", {"top_k": 3}, seen=[indexed[5]["chunk_id"]],
                                 filters={"doc_names": ["TEST_2020_10K"]})
    assert out and all(c["doc_name"] == "TEST_2020_10K" for c in out)  # chunk 5 is TEST
    assert indexed[5]["chunk_id"] not in {c["chunk_id"] for c in out}


def test_failed_rewrite_falls_back_to_question(monkeypatch):
    from app.retrieval import rewrite

    def boom(*a, **k):
        raise RuntimeError("no key")

    monkeypatch.setattr(rewrite, "complete", boom)
    assert rewrite.rewrite_query("What is 3M's FY2018 capex?") == "What is 3M's FY2018 capex?"


# --- shared interface (A2.4): retrieve(question, cfg, client, query_vector), retrieve_batch, retrieval_config ---

INTERFACE = ["doc_name", "company", "period", "filing_type", "section", "page", "chunk_type", "text", "access_groups"]


class FakeEmbedModel:
    """Maps a question to a known chunk vector: 'q3' -> chunk 3's vector."""

    def __init__(self, vecs):
        self.vecs = vecs

    def embed_documents(self, texts):
        return [self.vecs[int(t[1:])] for t in texts]


@pytest.fixture
def setup(tmp_path):
    client = QdrantClient(":memory:")
    chunks = make_chunks(12)
    vecs = normalize(np.random.default_rng(1).normal(size=(12, DIM)).astype(np.float32))
    cache = EmbeddingCache(root=tmp_path / "chunks")
    cache.add([c["text"] for c in chunks], vecs)
    create_collection(client, collection_name("fixed_800_100"))
    index_chunks(client, collection_name("fixed_800_100"), chunks, cache)
    return client, chunks, vecs, tmp_path


def test_retrieve_returns_top_k_best_first_with_interface_fields(setup):
    client, chunks, vecs, _ = setup
    res = retrieve("ignored", {"retrieval": {"top_k": 5}}, client, query_vector=vecs[7])
    assert len(res) == 5
    assert res[0]["chunk_id"] == chunks[7]["chunk_id"] and res[0]["rank"] == 1
    assert abs(res[0]["score"] - 1.0) < 1e-4
    assert [r["rank"] for r in res] == [1, 2, 3, 4, 5]
    assert all(a["score"] >= b["score"] for a, b in zip(res, res[1:]))
    for field in INTERFACE:
        assert field in res[0]


def test_top_k_and_section_only_config(setup):
    client, _, vecs, _ = setup
    assert len(retrieve("x", {"top_k": 3}, client, query_vector=vecs[0])) == 3
    assert len(retrieve("x", None, client, query_vector=vecs[0])) == 5  # defaults


def test_retrieve_batch_embeds_and_caches_questions(setup, monkeypatch):
    client, chunks, vecs, tmp_path = setup
    import app.retrieval.embed as embed

    monkeypatch.setattr(embed, "load_model", lambda *a, **k: FakeEmbedModel(vecs))
    qcache = EmbeddingCache(root=tmp_path / "queries")
    res = retrieve_batch(["q2", "q9"], {"retrieval": {}}, client, query_cache=qcache)
    assert [r[0]["chunk_id"] for r in res] == [chunks[2]["chunk_id"], chunks[9]["chunk_id"]]
    assert len(list(qcache.dir.glob("shard_*.npz"))) == 1  # one shard for the whole batch
    assert qcache.has("q2") and qcache.has("q9")


@pytest.mark.parametrize("bad", [
    {"dense": False},  # no search list left (bm25 is off by default)
    {"top_k": 0},
    {"topk": 5},       # typo must not be silently ignored
])
def test_config_rejects_wrong_options(bad):
    with pytest.raises(ValueError):
        retrieval_config({"retrieval": bad})


@pytest.mark.parametrize("built", ["bm25", "reranker", "metadata_filter", "contextual_prefix"])
def test_config_accepts_built_options(built):
    assert retrieval_config({"retrieval": {built: True}})[built] is True


def test_config_defaults():
    rc = retrieval_config({"llm": {"model": "x"}, "retrieval": {"chunking": "fixed_800_100"}})
    assert rc["top_k"] == 5 and rc["dense"] and not rc["bm25"]


def test_every_eval_config_is_accepted():
    import yaml
    from pathlib import Path
    for path in sorted((Path(__file__).resolve().parents[1] / "eval/configs").glob("0[1-9]_*.yaml")):
        cfg = yaml.safe_load(path.read_text())
        rc = retrieval_config(cfg["retrieval"])  # run_eval passes the retrieval section
        assert rc["top_k"] == 5, path.name


def test_package_level_import():
    from app.retrieval import retrieve as r
    assert r is retrieve
