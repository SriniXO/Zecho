# Zecho backend for a Hugging Face Docker Space: FastAPI + Qdrant + bge-m3 in one container.
# Assembled and uploaded by backend/scripts/prepare_deploy.py; the data (PDFs, Qdrant snapshot) comes from
# a private Hugging Face dataset at startup (start.sh), so none of it is in this image or the Space repo.
FROM qdrant/qdrant:v1.13.4 AS qdrant

FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates libunwind8 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=qdrant /qdrant/qdrant /usr/local/bin/qdrant

# Spaces run the container as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/hf_cache \
    PYTHONUNBUFFERED=1 \
    QDRANT__SERVICE__HOST=127.0.0.1 \
    QDRANT__STORAGE__STORAGE_PATH=/home/user/qdrant/storage \
    QDRANT__STORAGE__SNAPSHOTS_PATH=/home/user/qdrant/snapshots \
    QDRANT__TELEMETRY_DISABLED=true
COPY --from=qdrant --chown=user /qdrant/config /home/user/qdrant/config

WORKDIR /home/user/zecho
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user backend backend
# Bake the pinned bge-m3 weights into the image, so a restart does not download 2.3 GB again.
RUN cd backend && python -c "from app.retrieval.embed import load_model; load_model()"

COPY --chown=user start.sh .
EXPOSE 7860
CMD ["bash", "start.sh"]
