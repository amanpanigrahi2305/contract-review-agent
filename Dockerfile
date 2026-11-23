# syntax=docker/dockerfile:1

# ---- 1. build the React UI ----
FROM node:22-alpine AS ui
WORKDIR /ui
COPY ui/package.json ui/package-lock.json ./
RUN npm ci
COPY ui/ ./
RUN npm run build

# ---- 2. Python dependencies ----
FROM python:3.12-slim AS deps
COPY --from=ghcr.io/astral-sh/uv:0.12.22 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
# tiktoken downloads its encoding on first use; fetch it at build time
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken
RUN /opt/venv/bin/python -c "import tiktoken; tiktoken.get_encoding('o200k_base')"

# ---- 3. runtime (API or worker, same image) ----
FROM python:3.12-slim AS runtime
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken
COPY --from=deps /opt/venv /opt/venv
COPY --from=deps /opt/tiktoken /opt/tiktoken
WORKDIR /app
COPY alembic.ini ./
COPY app ./app
COPY --from=ui /ui/dist ./ui/dist
RUN useradd --uid 10001 --create-home appuser && mkdir -p /app/var && chown appuser /app/var
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
