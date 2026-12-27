# syntax=docker/dockerfile:1
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY requirements.txt ./
RUN pip install --prefix=/install -r requirements.txt

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AETHER_HOST=0.0.0.0 \
    PORT=8000 \
    AETHER_DB_PATH=/data/aether_kuzu_db \
    AETHER_HITL_DB_PATH=/data/aether_hitl.sqlite3 \
    AETHER_AUTH_REQUIRED=true

RUN groupadd --system --gid 1000 aether && useradd --system --uid 1000 --gid aether --create-home aether \
    && mkdir -p /app /data && chown -R aether:aether /app /data

COPY --from=builder /install /usr/local
WORKDIR /app

COPY --chown=aether:aether src/ ./src/
COPY --chown=aether:aether serve_model.py main.py pyproject.toml ./

USER aether
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import os, urllib.request; port = os.getenv('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)"

CMD ["sh", "-c", "exec uvicorn src.api:get_default_app --factory --host 0.0.0.0 --port ${PORT:-8000}"]
