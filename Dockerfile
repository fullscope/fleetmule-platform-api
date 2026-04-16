# syntax=docker/dockerfile:1.6
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
  UV_COMPILE_BYTECODE=1 \
  UV_LINK_MODE=copy \
  UV_HTTP_TIMEOUT=60 \
  PATH="/application/.venv/bin:$PATH"

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Install build dependencies:
# - pycairo build stack (required by xhtml2pdf -> svglib -> rlpycairo -> pycairo)
# - WeasyPrint runtime (Pango/GObject for HTML+CSS→PDF rendering)
# - git: required at build time for uv sync to clone fleetmule-agents and
#   fleetmule-core from their GitHub repositories (pinned via [tool.uv.sources]).
RUN apt-get update && apt-get install -y --no-install-recommends \
  gcc \
  git \
  pkg-config \
  libcairo2-dev \
  libffi-dev \
  libpango-1.0-0 \
  libpangocairo-1.0-0 \
  libpangoft2-1.0-0 \
  libgdk-pixbuf-2.0-0 \
  libglib2.0-0 \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /application

# Pin GitHub's SSH host key so uv-cloned private repos are verified, not silently
# accepted via StrictHostKeyChecking=no. Run once; cached across uv.lock changes.
RUN mkdir -p ~/.ssh && \
    ssh-keyscan -t ed25519,rsa github.com >> ~/.ssh/known_hosts && \
    chmod 600 ~/.ssh/known_hosts

RUN --mount=type=ssh,id=github \
    --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --frozen --no-dev --no-install-project --extra db-all

COPY pyproject.toml uv.lock ./

COPY src/ ./src

RUN --mount=type=ssh,id=github \
    --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --extra db-all

RUN mkdir -p /application/data/logs

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health').read()" || exit 1

CMD ["fastapi", "run", "src/main.py", "--host", "0.0.0.0", "--port", "8000"]