"""Questions answered today, counted in Qdrant Cloud so every running copy of the server shares one number.

One empty point per question, tagged with its UTC day. Adding first and counting after means two questions at the
same moment can never both slip under the limit.
"""

import uuid

from qdrant_client import QdrantClient, models

from app.retrieval.index import get_cloud_client

COLLECTION = "zecho_usage"


def _on(day: str) -> models.FieldCondition:
    return models.FieldCondition(key="day", match=models.MatchValue(value=day))


def add_question(day: str, client: QdrantClient | None = None) -> int:
    """Record one question; returns how many there are on ``day`` (UTC, YYYY-MM-DD), this one included."""
    client = client or get_cloud_client()
    if not client.collection_exists(COLLECTION):
        client.create_collection(COLLECTION, vectors_config={})
        client.create_payload_index(COLLECTION, "day", models.PayloadSchemaType.KEYWORD)
    client.upsert(COLLECTION, [models.PointStruct(id=str(uuid.uuid4()), vector={}, payload={"day": day})], wait=True)
    count = client.count(COLLECTION, count_filter=models.Filter(must=[_on(day)]), exact=True).count
    if count == 1:  # first question of the day: forget the earlier days
        client.delete(COLLECTION, models.FilterSelector(filter=models.Filter(must_not=[_on(day)])), wait=False)
    return count
