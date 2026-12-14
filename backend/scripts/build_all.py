"""Build everything retrieval needs in one command (A6.3): data -> pages -> tables -> chunks -> vectors -> Qdrant.

Every step is skipped when its output is already there, so the command is safe to rerun after a crash
or a pull. Each step runs as its own process, so memory is returned between steps.

  1. download_data    FinanceBench files + the 84 filings          (skips files already downloaded)
  2. parse_pdfs       page text -> data/processed/pages/            (skips parsed filings)
  3. extract_tables   tables -> data/processed/tables/              (skips extracted filings)
  4. chunk_docs       one chunk file per chunking (rows 1-4, 5, 6)  (skips existing files)
  5. vectors          every chunk text must be in the bge-m3 cache. Missing ones are written to
                      data/processed/chunks/to_embed.jsonl for the free-GPU notebook
                      (backend/notebooks/embed_chunks_colab.ipynb) and the build stops there,
                      or, with --cpu-embed, embedded on this machine (slow: ~0.6 chunk/s)
  6. build_index      one Qdrant collection per chunking; rebuilt only if it is missing, has the
                      wrong point count, or its stored vectors differ from the cache

Usage (from backend/, Qdrant running: `docker compose up -d qdrant` from the repo root):
  python -m scripts.build_all               # build what is missing
  python -m scripts.build_all --status      # report each step, change nothing
  python -m scripts.build_all --cpu-embed   # embed missing chunks on CPU instead of stopping
  python -m scripts.build_all --only fixed_800_100   # one chunking only (repeatable)
Exit code: 0 all built, 2 waiting for vectors (see step 5), 1 a step failed.
"""

import argparse
import subprocess
import sys
import time

from app.config import DOCUMENTS_FILE, PAGES_DIR, PDF_DIR, PROCESSED_DIR, QUESTIONS_FILE
from app.dataset import load_questions, read_jsonl, required_doc_names
from app.retrieval.embed import EmbeddingCache
from app.retrieval.index import check_collection, collection_name, get_client
from scripts.chunk_docs import CHUNKS_DIR
from scripts.extract_tables import TABLES_DIR

# chunking name -> chunk_docs arguments (the ablation rows that use it)
CHUNKINGS = {
    "fixed_800_100": [],                                    # rows 1-4
    "section_800_100": ["--kind", "section"],               # row 5
    "section_800_100_prefix": ["--kind", "section", "--prefix"],  # row 6
}
WAITING_FOR_VECTORS = 2


def run(module: str, *args: str) -> None:
    cmd = [sys.executable, "-m", module, *args]
    print(f"  $ python -m {module} {' '.join(args)}".rstrip(), flush=True)
    start = time.time()
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise SystemExit(f"step failed: python -m {module} {' '.join(args)} (exit {result.returncode})")
    print(f"  done in {time.time() - start:.0f}s", flush=True)


def step(n: int, title: str, todo: str | None, status: bool) -> bool:
    """Print the step's state; True if it should run now."""
    state = "done" if todo is None else todo
    print(f"[{n}/6] {title}: {state}", flush=True)
    return todo is not None and not status


def missing_pdfs() -> list[str]:
    if not (QUESTIONS_FILE.exists() and DOCUMENTS_FILE.exists()):
        return ["FinanceBench question/document files"]
    return [n for n in sorted(required_doc_names(load_questions())) if not (PDF_DIR / f"{n}.pdf").exists()]


def unparsed() -> list[str]:
    names = sorted(required_doc_names(load_questions()))
    todo = [n for n in names if not (PAGES_DIR / f"{n}.jsonl").exists()]
    return todo if todo or (PROCESSED_DIR / "documents.jsonl").exists() else ["documents.jsonl"]


def doc_names() -> list[str]:
    return [d["doc_name"] for d in read_jsonl(PROCESSED_DIR / "documents.jsonl")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true", help="report each step and change nothing")
    ap.add_argument("--cpu-embed", action="store_true", help="embed missing chunks on CPU (hours) instead of stopping")
    ap.add_argument("--only", action="append", choices=list(CHUNKINGS), help="chunkings to build (default: all)")
    args = ap.parse_args()
    chunkings = args.only or list(CHUNKINGS)

    # 1-3: data, page text, tables
    pdfs = [] if not QUESTIONS_FILE.exists() else missing_pdfs()
    if step(1, "download FinanceBench + filings",
            "FinanceBench files missing" if not QUESTIONS_FILE.exists() else (f"{len(pdfs)} filings missing" if pdfs else None),
            args.status):
        run("scripts.download_data")
    if args.status and not QUESTIONS_FILE.exists():
        print("  (later steps need the data first)")
        return 1
    todo = unparsed()
    if step(2, "parse page text", f"{len(todo)} to parse" if todo else None, args.status):
        run("scripts.parse_pdfs")
    if not (PROCESSED_DIR / "documents.jsonl").exists():
        print("  (later steps need parsed filings first)")
        return 1
    docs = doc_names()
    no_tables = [d for d in docs if not (TABLES_DIR / f"{d}.jsonl").exists()]
    if step(3, "extract tables", f"{len(no_tables)} of {len(docs)} filings to extract (~0.6 s/page, 1 worker)" if no_tables else None,
            args.status):
        run("scripts.extract_tables")

    # 4: chunk files
    no_chunks = [c for c in chunkings if not (CHUNKS_DIR / f"{c}.jsonl").exists()]
    if step(4, "chunk files", f"to build: {', '.join(no_chunks)}" if no_chunks else None, args.status):
        for c in no_chunks:
            run("scripts.chunk_docs", *CHUNKINGS[c])

    # 5: vectors
    cache = EmbeddingCache()
    chunks = {c: read_jsonl(CHUNKS_DIR / f"{c}.jsonl") for c in chunkings if (CHUNKS_DIR / f"{c}.jsonl").exists()}
    missing = {c: len({x["text"] for x in ch if not cache.has(x["text"])}) for c, ch in chunks.items()}
    todo = ", ".join(f"{c} {n} texts" for c, n in missing.items() if n) or None
    if step(5, f"vectors (cache: {len(cache)})", f"missing: {todo}" if todo else None, args.status):
        lacking = [c for c, n in missing.items() if n]
        if args.cpu_embed:
            for c in lacking:
                run("scripts.embed_chunks", "--chunks", c, "--embed")
            cache = EmbeddingCache()
        else:
            run("scripts.embed_chunks", "--chunks", *lacking, "--export")
            print("  Embed them on a free GPU: upload data/processed/chunks/to_embed.jsonl to\n"
                  "  backend/notebooks/embed_chunks_colab.ipynb (Kaggle/Colab, T4), put the shard it makes in\n"
                  "  data/processed/embeddings/BAAI__bge-m3/, then rerun this command. Or rerun with --cpu-embed.")
    ready = [c for c in chunks if not any(not cache.has(x["text"]) for x in chunks[c])]

    # 6: Qdrant collections (those whose vectors are complete)
    try:
        client = get_client()
        client.get_collections()
    except Exception as e:  # noqa: BLE001 - any connection failure
        print(f"[6/6] Qdrant collections: cannot reach Qdrant ({type(e).__name__}); "
              "run `docker compose up -d qdrant` from the repo root")
        return 1
    rebuild = {}
    for c in chunkings:
        if c not in ready:
            rebuild[c] = "waiting for vectors"
            continue
        reason = check_collection(client, collection_name(c), chunks[c], cache)
        if reason:
            rebuild[c] = reason
    todo = "; ".join(f"{collection_name(c)}: {r}" for c, r in rebuild.items()) or None
    if step(6, "Qdrant collections", todo, args.status):
        for c, reason in rebuild.items():
            if c in ready:
                run("scripts.build_index", "--chunks", c, "--recreate")
        for c in [c for c in ready if c in rebuild]:
            reason = check_collection(client, collection_name(c), chunks[c], cache)
            if reason:
                print(f"  {collection_name(c)} still not right after rebuilding: {reason}")
                return 1

    if args.status:
        return 0 if todo is None else 1
    if len(ready) < len(chunkings):
        print(f"waiting for vectors: {', '.join(c for c in chunkings if c not in ready)} (see step 5)")
        return WAITING_FOR_VECTORS
    print("all built: " + ", ".join(collection_name(c) for c in chunkings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
