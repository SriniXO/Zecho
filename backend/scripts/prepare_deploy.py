"""Assemble (and optionally upload) the hosted backend: a Hugging Face Docker Space plus a private dataset.

    python -m scripts.prepare_deploy --out D:/ledgertrace/deploy
    python -m scripts.prepare_deploy --out D:/ledgertrace/deploy --upload-data --data NAME/zecho-data
    python -m scripts.prepare_deploy --out D:/ledgertrace/deploy --upload --space NAME/zecho --data NAME/zecho-data

Writes two folders under --out:

    space/   what the Space builds: deploy/hf_space/* (Dockerfile, start.sh, ...), backend/app and
             backend/eval/configs. Code only.
    data/    what the Space downloads at startup (start.sh): data/pdfs/*.pdf, data/processed/documents.jsonl,
             data/raw/financebench_document_information.jsonl and qdrant/<collection>.snapshot, the one
             Qdrant collection the live /ask config searches (taken from the running Qdrant).

--upload-data creates the dataset (private) if needed and uploads data/ only: what the AWS server
(deploy/aws) downloads. --upload also creates the Space (Docker) and the dataset (private) if needed and uploads both, with the token in
HF_TOKEN (.env or environment; it needs write access). It also sets the Space variables DATA_REPO and
DAILY_QUESTION_LIMIT. The secrets LLM_API_KEY and HF_TOKEN are never sent from here: add them in the Space
settings yourself.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import requests
import yaml

from app import config
from app.retrieval.index import collection_name

DEPLOY_DIR = config.REPO_ROOT / "deploy" / "hf_space"
BACKEND = config.REPO_ROOT / "backend"
CONFIGS_DIR = BACKEND / "eval" / "configs"
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc")


def live_collection(name: str) -> str:
    """The Qdrant collection an eval config searches, e.g. chunks_section_800_100_prefix."""
    rc = yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))["retrieval"]
    return collection_name(rc["chunking"] + ("_prefix" if rc.get("contextual_prefix") else ""))


def build_space(out: Path) -> Path:
    space = out / "space"
    if space.exists():
        shutil.rmtree(space)
    shutil.copytree(DEPLOY_DIR, space, ignore=IGNORE)
    start = space / "start.sh"  # bash in the container needs LF line endings, whatever git checked out
    start.write_bytes(start.read_bytes().replace(b"\r\n", b"\n"))
    shutil.copytree(BACKEND / "app", space / "backend" / "app", ignore=IGNORE)
    shutil.copytree(CONFIGS_DIR, space / "backend" / "eval" / "configs", ignore=IGNORE)
    return space


def snapshot(collection: str, dest: Path, url: str = config.QDRANT_URL) -> Path:
    """Create a snapshot of ``collection`` in the running Qdrant, download it to ``dest``, delete it there."""
    r = requests.post(f"{url}/collections/{collection}/snapshots", params={"wait": "true"}, timeout=1800)
    r.raise_for_status()
    snap = r.json()["result"]["name"]
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(f"{url}/collections/{collection}/snapshots/{snap}", stream=True, timeout=1800) as g:
            g.raise_for_status()
            with open(dest, "wb") as f:
                for block in g.iter_content(1 << 20):
                    f.write(block)
    finally:
        requests.delete(f"{url}/collections/{collection}/snapshots/{snap}", timeout=300)
    return dest


def build_data(out: Path, collection: str) -> Path:
    data = out / "data"
    (data / "pdfs").mkdir(parents=True, exist_ok=True)
    pdfs = sorted(config.PDF_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"no PDFs in {config.PDF_DIR}: run python -m scripts.download_data first")
    for pdf in pdfs:
        target = data / "pdfs" / pdf.name
        if not target.exists() or target.stat().st_size != pdf.stat().st_size:
            shutil.copy2(pdf, target)
    for src, rel in ((config.PROCESSED_DIR / "documents.jsonl", "processed/documents.jsonl"),
                     (config.DOCUMENTS_FILE, f"raw/{config.DOCUMENTS_FILE.name}")):
        (data / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, data / rel)
    snapshot(collection, data / "qdrant" / f"{collection}.snapshot")
    return data


def hf_api():
    from huggingface_hub import HfApi

    token = os.getenv("HF_TOKEN")
    if not token:
        raise SystemExit("set HF_TOKEN (a Hugging Face token with write access) in .env to upload")
    return HfApi(token=token)


def upload_data(data_dir: Path, data_repo: str) -> None:
    api = hf_api()
    api.create_repo(data_repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=data_repo, repo_type="dataset", folder_path=data_dir,
                      commit_message="Zecho data: PDFs, filing metadata, Qdrant snapshot")
    print(f"Data:    https://huggingface.co/datasets/{data_repo} (private)")


def upload(space_dir: Path, data_dir: Path, space: str, data_repo: str, daily_limit: int) -> None:
    upload_data(data_dir, data_repo)
    api = hf_api()
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    api.add_space_variable(space, "DATA_REPO", data_repo)
    api.add_space_variable(space, "DAILY_QUESTION_LIMIT", str(daily_limit))
    api.upload_folder(repo_id=space, repo_type="space", folder_path=space_dir, commit_message="Zecho backend")
    owner, name = space.split("/")
    print(f"Space:   https://huggingface.co/spaces/{space}")
    print(f"API URL: https://{owner}-{name}.hf.space".lower().replace("_", "-"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="folder for space/ and data/ (put it on a big drive)")
    ap.add_argument("--config", default=os.getenv("ASK_CONFIG", "08_fast_dense_filter"),
                    help="the /ask config whose Qdrant collection is shipped")
    ap.add_argument("--skip-data", action="store_true", help="only rebuild space/ (code changes)")
    ap.add_argument("--upload-data", action="store_true", help="upload data/ only (needs --data); for deploy/aws")
    ap.add_argument("--upload", action="store_true", help="upload to Hugging Face (needs --space and --data)")
    ap.add_argument("--space", help="Space id, e.g. your-name/zecho")
    ap.add_argument("--data", help="dataset id for the data, e.g. your-name/zecho-data (created private)")
    ap.add_argument("--daily-limit", type=int, default=80, help="DAILY_QUESTION_LIMIT for the Space")
    args = ap.parse_args()

    collection = live_collection(args.config)
    space_dir = build_space(args.out)
    print(f"space/ -> {space_dir}")
    data_dir = args.out / "data"
    if not args.skip_data:
        build_data(args.out, collection)
        size = sum(f.stat().st_size for f in data_dir.rglob("*") if f.is_file()) / 1e6
        print(f"data/  -> {data_dir} ({size:.0f} MB; collection {collection})")
    if args.upload_data and not args.upload:
        if not args.data:
            raise SystemExit("--upload-data needs --data")
        upload_data(data_dir, args.data)
    if args.upload:
        if not (args.space and args.data):
            raise SystemExit("--upload needs --space and --data")
        upload(space_dir, data_dir, args.space, args.data, args.daily_limit)


if __name__ == "__main__":
    main()
