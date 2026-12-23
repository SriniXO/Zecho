"""Put the filing metadata (git-ignored) in backend/data from the private dataset DATA_REPO.

Vercel runs this while building (backend/vercel.json), with DATA_REPO and HF_TOKEN from the project's settings.
Standard library only, so it does not depend on which Python the build uses.
"""

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

OUT = Path(__file__).resolve().parents[1] / "data"
FILES = ("processed/documents.jsonl", "raw/financebench_document_information.jsonl")


class KeepTokenOnSameHost(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new and urlsplit(newurl).netloc != urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


def main() -> None:
    repo, token = os.getenv("DATA_REPO", "").strip(), os.getenv("HF_TOKEN", "").strip()
    if not repo or not token:
        sys.exit("Set DATA_REPO and HF_TOKEN in the Vercel project's environment variables.")
    opener = urllib.request.build_opener(KeepTokenOnSameHost)
    for name in FILES:
        req = urllib.request.Request(f"https://huggingface.co/datasets/{repo}/resolve/main/{name}",
                                     headers={"Authorization": f"Bearer {token}"})
        try:
            data = opener.open(req, timeout=30).read()
        except urllib.error.URLError as exc:
            sys.exit(f"Could not download {name}: {getattr(exc, 'code', '') or exc.reason}")
        rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
        if not rows:
            sys.exit(f"{name} is empty")
        (OUT / name).parent.mkdir(parents=True, exist_ok=True)
        (OUT / name).write_bytes(data)
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
