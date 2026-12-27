# syntax=docker/dockerfile:1
# Hugging Face Spaces Free CPU Basic Dockerfile (port 7860, UID 1000, zero secrets)
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY requirements.txt ./
RUN pip install --prefix=/install -r requirements.txt

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AETHER_ENVIRONMENT=production \
    AETHER_HOST=0.0.0.0 \
    PORT=7860 \
    AETHER_DB_PATH=/tmp/aether_kuzu_db \
    AETHER_HITL_DB_PATH=/tmp/aether_hitl.sqlite3 \
    AETHER_DEMO_MODE=true \
    AETHER_DEMO_RATE_LIMIT_PER_MINUTE=30 \
    AETHER_DEMO_RATE_LIMIT_BURST=10 \
    AETHER_INFERENCE_BACKEND=stub \
    AETHER_ALLOW_FALLBACK=true \
    AETHER_AUTH_REQUIRED=true \
    AETHER_RATE_LIMIT_PER_MINUTE=60 \
    AETHER_RATE_LIMIT_BURST=20 \
    AETHER_CORS_ORIGINS=https://rajsurya-r.github.io

RUN groupadd --system --gid 1000 user && useradd --system --uid 1000 --gid user --create-home user \
    && mkdir -p /app && chown -R user:user /app

COPY --from=builder /install /usr/local
WORKDIR /app

COPY --chown=user:user src/ ./src/
COPY --chown=user:user serve_model.py main.py pyproject.toml ./

USER user
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import os, urllib.request; port = os.getenv('PORT', '7860'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)"

CMD ["sh", "-c", "exec uvicorn src.api:get_default_app --factory --host 0.0.0.0 --port ${PORT:-7860}"]
