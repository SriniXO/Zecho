# Zecho backend for a server (AWS EC2): FastAPI + Qdrant + bge-m3 in one container. Build context: repo root
# (see docker-compose.yml). The data (PDFs, Qdrant snapshot) comes from the private Hugging Face dataset
# named in DATA_REPO at first start (deploy/hf_space/start.sh) and is kept in volumes after that.
FROM qdrant/qdrant:v1.13.4 AS qdrant

FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates libunwind8 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=qdrant /qdrant/qdrant /usr/local/bin/qdrant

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
# Created here so the named volumes mounted on them belong to `user`.
RUN mkdir -p /home/user/zecho/data /home/user/qdrant/storage

WORKDIR /home/user/zecho
COPY --chown=user deploy/hf_space/requirements.txt requirements.txt
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user backend/app backend/app
COPY --chown=user backend/eval/configs backend/eval/configs
# Bake the pinned bge-m3 weights into the image, so a restart does not download 2.3 GB again.
RUN cd backend && python -c "from app.retrieval.embed import load_model; load_model()"

COPY --chown=user deploy/hf_space/start.sh start.sh
RUN sed -i 's/\r$//' start.sh
EXPOSE 7860
CMD ["bash", "start.sh"]
