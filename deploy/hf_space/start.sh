#!/usr/bin/env bash
# Start the Zecho backend in a Hugging Face Space: data -> Qdrant -> API on port 7860.
set -euo pipefail
ROOT=/home/user/zecho
DATA=$ROOT/data
COLLECTION=${COLLECTION:-chunks_section_800_100_prefix}

# 1. PDFs, filing metadata and the Qdrant snapshot, from the private dataset named in DATA_REPO.
if [ ! -f "$DATA/.downloaded" ]; then
  echo "Downloading data from ${DATA_REPO:?set the DATA_REPO variable in the Space settings}"
  python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(repo_id=os.environ["DATA_REPO"], repo_type="dataset", local_dir="/home/user/zecho/data",
                  token=os.environ.get("HF_TOKEN"))
PY
  touch "$DATA/.downloaded"
fi

# 2. Qdrant, with the collection restored from its snapshot on first start.
(cd /home/user/qdrant && qdrant > /home/user/qdrant.log 2>&1) &
until curl -sf localhost:6333/readyz > /dev/null; do sleep 1; done
if ! curl -sf "localhost:6333/collections/$COLLECTION" > /dev/null; then
  echo "Restoring Qdrant collection $COLLECTION"
  curl -sf -X POST "localhost:6333/collections/$COLLECTION/snapshots/upload?priority=snapshot" \
       -F "snapshot=@$DATA/qdrant/$COLLECTION.snapshot" > /dev/null
fi

# 3. The API (the Space's public port).
cd "$ROOT/backend"
exec uvicorn app.api.main:app --host 0.0.0.0 --port 7860
