FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
  PYTHONUTF8=1 \
  PYTHONIOENCODING=utf-8 \
  LANG=C.UTF-8 \
  LC_ALL=C.UTF-8 \
  UV_COMPILE_BYTECODE=1 \
  UV_LINK_MODE=copy \
  UV_HTTP_TIMEOUT=60 \
  PATH="/application/.venv/bin:$PATH"

# Pin uv to a specific version for reproducible builds.
COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /usr/local/bin/uv

# Install build + runtime dependencies:
# Build-only (removed after uv sync): gcc, git, pkg-config, libcairo2-dev, libffi-dev
# Runtime (kept): Pango/GObject libs for WeasyPrint HTML+CSS→PDF rendering
# git: required at build time for uv sync to clone fleetmule-agents and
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

# Remove build-only packages (gcc, git, pkg-config, dev headers) to reduce
# attack surface and image size. Runtime libs (libpango, libgdk-pixbuf, etc.)
# are kept for WeasyPrint PDF rendering.
RUN apt-get purge -y --auto-remove gcc git pkg-config libcairo2-dev libffi-dev \
    && rm -rf /var/lib/apt/lists/* /root/.gitconfig

# Create non-root user. We chown the /application directory itself (so the app
# can write CWD files at runtime, e.g. celery beat's celerybeat-schedule) plus
# the data/ runtime dir, but NOT recursively into the venv/src. The venv and src
# stay root-owned (world-readable) and are read-only at runtime. A recursive
# `chown -R app:app /application` would force an overlayfs copy-up of the entire
# venv into a new ~1-2GB layer, which exhausts the build runner's disk and gets
# the job killed ("operation was canceled"); chowning just the two dir inodes is
# cheap and avoids that.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /application/data/logs \
    && chown app:app /application \
    && chown -R app:app /application/data

USER app

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health').read()" || exit 1

# Kept at one worker, but no longer because of MCP: the endpoint is served
# statelessly (see src/main.py), so a request no longer has to reach the worker
# that served the previous one. Two reasons remain before raising it — no audit
# has been done of the other per-process state for multi-worker safety, and the
# throughput pressure that originally motivated two workers has not been
# re-measured since.
CMD ["fastapi", "run", "src/main.py", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]