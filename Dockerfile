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

# `uv sync` clones private github.com repos (fleetmule-agents, fleetmule-core)
# via HTTPS. A short-lived GitHub App installation token is forwarded via
# BuildKit's `--mount=type=secret,id=gh_token` (set by docker/build-push-action
# `secrets:` in deploy.yml). The token is injected into the git config URL
# rewrite for the duration of the RUN only, then unset so it never lands in
# the final image layer.
RUN --mount=type=secret,id=gh_token \
    --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    TOKEN="$(cat /run/secrets/gh_token)" \
    && git config --global url."https://x-access-token:${TOKEN}@github.com/".insteadOf "ssh://git@github.com/" \
    && uv sync --frozen --no-dev --no-install-project --extra db-all \
    && git config --global --remove-section "url.https://x-access-token:${TOKEN}@github.com/"

COPY pyproject.toml uv.lock ./

COPY src/ ./src

RUN --mount=type=secret,id=gh_token \
    --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    TOKEN="$(cat /run/secrets/gh_token)" \
    && git config --global url."https://x-access-token:${TOKEN}@github.com/".insteadOf "ssh://git@github.com/" \
    && uv sync --frozen --no-dev --extra db-all \
    && git config --global --remove-section "url.https://x-access-token:${TOKEN}@github.com/"

RUN mkdir -p /application/data/logs

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health').read()" || exit 1

CMD ["fastapi", "run", "src/main.py", "--host", "0.0.0.0", "--port", "8000"]