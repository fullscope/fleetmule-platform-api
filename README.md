<!--
Notes: 8

-->

# fleetmule-api

FastAPI backend for the Fleetmule platform — AI-powered trucking safety and compliance. Manages driver hiring pipelines, DOT compliance monitoring, fleet maintenance, document management, and multi-tenant carrier operations.

See `CLAUDE.md` for the full architecture, code conventions, and testing guide.

## SSH Key Prerequisites

`fleetmule-api` depends on two private GitHub packages (`fleetmule-agents` and
`fleetmule-core`). `uv sync` fetches them over SSH. Before running `uv sync`:

1. You must have a GitHub SSH key added to `ssh-agent`:

   ```bash
   eval "$(ssh-agent -s)"
   ssh-add ~/.ssh/id_ed25519          # path to your GitHub key
   ssh -T git@github.com              # should print "Hi <user>! You've successfully authenticated..."
   ```

2. Your GitHub account must have **read access** to both
   `fleetmule/fleetmule-agents` and `fleetmule/fleetmule-core`.

3. `SSH_AUTH_SOCK` must be set in the shell where you run `uv sync`. On macOS
   the agent socket is automatic; on Linux/WSL you may need to start it
   manually (see step 1).

4. Reference: [GitHub SSH key setup docs](https://docs.github.com/en/authentication/connecting-to-github-with-ssh)

## Quick Start

```bash
uv sync
cp .env.example .env          # fill in APP_DATABASE_URL, APP_SECRET_KEY, etc.
alembic upgrade head          # apply migrations
uvicorn src.main:app --reload # dev server on :8000
```

## Commands

```bash
uv sync                                          # Install dependencies
uvicorn src.main:app --reload                    # Dev server on :8000
pytest tests/                                     # All tests
pytest -v --cov=src tests/                       # Verbose + coverage
ruff check src/ && ruff format --check src/      # CI-style lint check
alembic revision --autogenerate -m "description" # New migration
alembic upgrade head                             # Apply migrations
```

## Docker

```bash
docker compose up    # API + Redis + Celery worker/beat
```

## Configuration

All settings use the `APP_` prefix (Pydantic Settings, `APP__` nested
delimiter). Copy `.env.example` to `.env` and fill in your values. Required
fields: `APP_DATABASE_URL`, `APP_SECRET_KEY`, `APP_GOOGLE_CLIENT_ID`,
`APP_GOOGLE_CLIENT_SECRET`.

## Pre-commit hooks

This repo uses [pre-commit](https://pre-commit.com). Install once per clone:

```bash
uv tool install pre-commit   # or: pipx install pre-commit
pre-commit install           # installs the pre-commit AND commit-msg hooks
```

The commit-msg hook rejects AI co-author trailers (`Co-authored-by: Claude …`, Cursor,
Copilot, etc.) — commits are authored by people. Run `pre-commit run --all-files` to
check everything manually.
