FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
  PYTHONDONTWRITEBYTECODE=1 \
  UV_HTTP_TIMEOUT=60 \
  PATH="/application/.venv/bin:$PATH"

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /application

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-cache --extra db-all

COPY src/ ./src
COPY alembic/ ./alembic
COPY alembic.ini ./

RUN mkdir -p /application/data/logs

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health').read()" || exit 1

CMD ["fastapi", "run", "src/main.py", "--host", "0.0.0.0", "--port", "8000"]