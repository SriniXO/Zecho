"""Copy a collection from the local Qdrant (QDRANT_URL) to Qdrant Cloud (QDRANT_CLOUD_URL), then check it.

Run from backend/ with the local Qdrant running:

    python -m scripts.push_to_cloud                 # the collection /ask uses
    python -m scripts.push_to_cloud --check-only    # compare only, copy nothing

Vectors are copied as stored, so nothing is embedded again. Safe to stop and rerun: chunks already in the
cloud are skipped. The local collection is only read.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from qdrant_client import QdrantClient, models

from app.retrieval.index import BM25, DENSE, create_collection, get_client, get_cloud_client

DEFAULT_COLLECTION = "chunks_section_800_100_prefix"  # what ASK_CONFIG 06 and 08 search
BATCH = 128
WORKERS = 4


def copy_batch(src: QdrantClient, dst: QdrantClient, name: str, ids: list) -> int:
    """Copy the chunks in ``ids`` that the cloud does not have yet; returns how many were sent."""
    have = {p.id for p in dst.retrieve(name, ids=ids, with_payload=False, with_vectors=False)}
    todo = [i for i in ids if i not in have]
    if todo:
        points = src.retrieve(name, ids=todo, with_payload=True, with_vectors=True)
        dst.upsert(name, wait=True,
                   points=[models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in points])
    return len(todo)


def all_ids(client: QdrantClient, name: str) -> list:
    ids, offset = [], None
    while True:
        points, offset = client.scroll(name, limit=5000, offset=offset, with_payload=False, with_vectors=False)
        ids += [p.id for p in points]
        if offset is None:
            return ids


def differences(src: QdrantClient, dst: QdrantClient, name: str, ids: list, sample: int = 200) -> list[str]:
    """What differs between the two copies: the count, then vectors and payload of ``sample`` chunks."""
    count = dst.count(name, exact=True).count
    out = [] if count == len(ids) else [f"{count} chunks in the cloud, {len(ids)} locally"]
    picked = ids[:: max(1, len(ids) // sample)][:sample]
    a, b = ({p.id: p for p in c.retrieve(name, ids=picked, with_payload=True, with_vectors=True)} for c in (src, dst))
    for i in picked:
        if i not in b:
            out.append(f"{i}: missing")
        elif a[i].payload != b[i].payload:
            out.append(f"{i}: payload differs")
        elif float(np.dot(a[i].vector[DENSE], b[i].vector[DENSE])) < 0.9999:
            out.append(f"{i}: dense vector differs")
        elif not same_sparse(a[i].vector[BM25], b[i].vector[BM25]):
            out.append(f"{i}: bm25 vector differs")
    return out


def same_sparse(a: models.SparseVector, b: models.SparseVector) -> bool:
    x, y = (dict(zip(v.indices, v.values)) for v in (a, b))
    return x.keys() == y.keys() and all(abs(x[k] - y[k]) < 1e-4 for k in x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    name = args.collection

    src, dst = get_client(), get_cloud_client()
    ids = all_ids(src, name)
    print(f"{name}: {len(ids)} chunks locally", flush=True)
    if not args.check_only:
        create_collection(dst, name)
        batches = [ids[i : i + BATCH] for i in range(0, len(ids), BATCH)]
        start, seen, sent = time.perf_counter(), 0, 0
        with ThreadPoolExecutor(WORKERS) as pool:
            for n, (batch, copied) in enumerate(
                    zip(batches, pool.map(lambda b: copy_batch(src, dst, name, b), batches)), start=1):
                seen, sent = seen + len(batch), sent + copied
                if n % 10 == 0 or n == len(batches):
                    print(f"  {seen}/{len(ids)} done, {sent} sent, {time.perf_counter() - start:.0f}s", flush=True)
    problems = differences(src, dst, name, ids)
    if problems:
        raise SystemExit("Cloud copy does NOT match:\n  " + "\n  ".join(problems[:20]))
    print("Cloud copy matches: same count, and sampled vectors and payloads are identical.")


if __name__ == "__main__":
    main()
