# API image: FastAPI + LangGraph agent + retrieval (CPU-only torch).
# Build:  docker compose build api      Run: docker compose up -d
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.9.9 /uv /uvx /bin/

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_DEV=1 \
    HF_HOME=/app/.hf \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1. Dependencies only: this layer is reused until pyproject.toml / uv.lock change.
#    (Plain COPY rather than BuildKit cache mounts, so any builder works.)
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-cache

# 2. Bake the embedding model into the image so startup needs no download.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# 3. Application code plus the local dataset and prebuilt indexes
#    (data/ and cache/ are gitignored but present in the build context).
COPY src ./src
COPY cli ./cli
COPY data ./data
COPY cache ./cache
RUN uv sync --locked --no-cache

# Run unprivileged. Files stay root-owned (read-only for the app), which avoids
# a `chown -R` layer that would duplicate the whole venv.
RUN useradd --create-home app
USER app

# Model is baked in; never contact the Hugging Face Hub at runtime.
ENV PORT=8000 QDRANT_URL=http://qdrant:6333 HF_HUB_OFFLINE=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health')"
CMD ["sh", "-c", "exec uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT}"]
