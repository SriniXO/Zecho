"""Qdrant Cloud and Cloudflare are chosen by .env settings; both are faked here."""

import httpx
import pytest

from app import config
from app.retrieval import embed, search
from app.retrieval.embed import DIM, CloudflareEmbeddings, EmbeddingServiceError


def cloudflare(monkeypatch, *responses):
    """A client whose calls get ``responses`` in turn (an exception is raised), and the requests it made."""
    monkeypatch.setattr(CloudflareEmbeddings, "RETRY_WAITS_S", (0, 0))
    seen, queue = [], list(responses)

    def handler(request):
        seen.append(request)
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    return CloudflareEmbeddings("acc-id", "secret-token", transport=httpx.MockTransport(handler)), seen


def ok(n=1, dim=DIM):
    return httpx.Response(200, json={"result": {"data": [[0.5] * dim] * n}})


def test_cloudflare_embeds(monkeypatch):
    model, seen = cloudflare(monkeypatch, ok(2))
    assert [len(v) for v in model.embed_documents(["a", "b"])] == [DIM, DIM]
    assert seen[0].headers["Authorization"] == "Bearer secret-token"
    assert str(seen[0].url).endswith("/accounts/acc-id/ai/run/@cf/baai/bge-m3")


def test_cloudflare_retries_rate_limits_and_timeouts(monkeypatch):
    model, seen = cloudflare(monkeypatch, httpx.Response(429), httpx.ConnectTimeout("slow"), ok())
    assert len(model.embed_documents(["a"])) == 1 and len(seen) == 3


@pytest.mark.parametrize("replies, calls", [([httpx.Response(401)], 1), ([httpx.Response(503)] * 3, 3), ([ok(dim=8)], 1)])
def test_cloudflare_failure_is_clear_and_hides_credentials(monkeypatch, replies, calls):
    model, seen = cloudflare(monkeypatch, *replies)
    with pytest.raises(EmbeddingServiceError) as err:
        model.embed_documents(["a"])
    assert len(seen) == calls
    assert "secret-token" not in str(err.value) and "acc-id" not in str(err.value)


def test_query_model_follows_the_settings(monkeypatch):
    monkeypatch.setattr(embed, "load_model", lambda: "local")
    assert embed.load_query_model() == "local"
    monkeypatch.setattr(config, "CLOUDFLARE_ACCOUNT_ID", "acc-id")
    assert embed.load_query_model() == "local"  # both settings are needed
    monkeypatch.setattr(config, "CLOUDFLARE_API_TOKEN", "secret-token")
    assert isinstance(embed.load_query_model(), CloudflareEmbeddings)


def test_search_uses_the_cloud_only_for_collections_it_holds(monkeypatch):
    class Cloud:
        def collection_exists(self, name):
            return name == "chunks_in_cloud"

    cloud = Cloud()
    monkeypatch.setattr(search, "get_client", lambda: "local")
    monkeypatch.setattr(search, "get_cloud_client", lambda: cloud)
    pick = search._client.__wrapped__  # without the cache
    assert pick("chunks_in_cloud") == "local"
    monkeypatch.setattr(config, "QDRANT_CLOUD_URL", "https://cluster")
    assert pick("chunks_in_cloud") is cloud
    assert pick("chunks_other") == "local"
