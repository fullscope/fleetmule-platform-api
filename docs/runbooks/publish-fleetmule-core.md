# Runbook: Publish fleetmule-core and switch consumers to git+tag source

**Audience:** Platform engineer with GitHub admin access on the `fleetmule` org.
**Tracks task:** #31 (P1.7 follow-up)
**Blocking:** Phase 1 cannot ship to production until this is complete. Docker
builds for `fleetmule-api`, `fleetmule-agents`, and `fleetmule-agent-tgbot` will
fail in CI environments that do not have the `fleetmule-platform/` parent
directory mounted (i.e. anywhere outside the developer's local workspace).

---

## Why this runbook exists

During Phase 1 of the migration we extracted the `fleetmule-core` library from
`fleetmule-api`. To keep the migration shippable in small steps, every consumer
points at the local path:

```toml
# worktrees/fleetmule-api/pyproject.toml
[tool.uv.sources]
fleetmule-core = { path = "../fleetmule-core", editable = true }
```

This works inside the monorepo workspace but breaks Docker / CI / any clean
checkout. Before the `migration/mcp-to-core` branch can merge to `main`, every
consumer's source must be flipped to a stable git tag — mirroring the existing
pattern used for `fleetmule-agents` (which already lives in its own GitHub
repo).

A separate task (#42) shipped the GitHub Actions workflow that auto-tags
`fleetmule-core` versions on every `pyproject.toml` bump. That workflow is
ready to run as soon as the repo exists.

---

## Pre-flight checklist

- [ ] All Phase 1 acceptance gates green (`P1.11` — `pytest fleetmule-api/tests/`
      passes against the workspace install).
- [ ] All Phase 2 services migrated (`P2.99` — `fleetmule-api/src/services/` is
      empty).
- [ ] You have GitHub admin on the `fleetmule` org (or an equivalent destination
      org you've coordinated with the team).
- [ ] You have an SSH key configured for the destination org.
- [ ] No uncommitted changes in `worktrees/fleetmule-core` (`git status` clean).

---

## Step 1 — Create the GitHub repo

```bash
gh repo create fleetmule/fleetmule-core \
  --private \
  --description "Shared core library for Fleetmule platform — models, services, integrations." \
  --add-readme=false
```

(Use `--public` if your team has decided to open-source the library. The
`fleetmule-agents` repo's visibility setting is the reference.)

## Step 2 — Push the existing local repo

The `fleetmule-platform/fleetmule-core/` working copy is already a standalone
git repo with a full commit history from Phases 1–2. Wire it up to the new
remote and push:

```bash
cd /c/D/dev/c/w/w4/flm/fleetmule-platform/fleetmule-core
git remote add origin git@github.com:fleetmule/fleetmule-core.git
git push -u origin master
```

If the local default branch is named `master` but the team standardises on
`main`, run `git branch -m master main` first and adjust the push command.

## Step 3 — Tag v0.1.0

```bash
cd /c/D/dev/c/w/w4/flm/fleetmule-platform/fleetmule-core
# confirm pyproject says 0.1.0
grep '^version' pyproject.toml
# tag and push
git tag fleetmule-core/v0.1.0
git push origin fleetmule-core/v0.1.0
```

The tag prefix `fleetmule-core/` matches the convention enforced by the
`fleetmule-core-release.yml` workflow. Future bumps will be tagged automatically
on every push to `main` that changes `pyproject.toml`.

## Step 4 — Switch fleetmule-api source

In **`worktrees/fleetmule-api/pyproject.toml`**, replace the `[tool.uv.sources]`
block:

```toml
# REMOVE
fleetmule-core = { path = "../fleetmule-core", editable = true }

# ADD
fleetmule-core = { git = "ssh://git@github.com/fleetmule/fleetmule-core.git", tag = "fleetmule-core/v0.1.0" }
```

Also remove the TEMPORARY comment block above it (added by P1.7) and the
`extraPaths = ["../../fleetmule-core/src"]` block in the same file (added for
Pyright workaround during the workspace phase).

```bash
cd worktrees/fleetmule-api
uv lock           # regenerate lock with the new source
uv sync           # verify install
uv run pytest tests/unit/ -q
```

Commit:

```bash
git add pyproject.toml uv.lock
git commit -m "🔧 chore: switch fleetmule-core source to git+tag v0.1.0 (P1.7 follow-up)"
```

## Step 5 — Smoke-test the Docker build

The whole point of this runbook is restoring CI/Docker buildability. Verify
in a clean checkout:

```bash
# fresh clone — IMPORTANT: outside the fleetmule-platform monorepo
mkdir /tmp/clean-build && cd /tmp/clean-build
git clone -b migration/mcp-to-core git@github.com:fleetmule/fleetmule-platform-api.git
cd fleetmule-platform-api
docker build -f Dockerfile -t fleetmule-api:p1-test .
```

Build must complete without `path source` errors. If it fails, the most likely
cause is the SSH key not being available inside the build context — use
BuildKit's `--ssh default` or pre-populate `~/.ssh/known_hosts` with GitHub's
fingerprint.

## Step 6 — Repeat for fleetmule-agents and fleetmule-agent-tgbot

Both currently consume `fleetmule-core` via path source as well (added during
Phase 3 and Phase 4 respectively). Apply the same `[tool.uv.sources]` swap and
`uv lock` in each:

```bash
for repo in worktrees/fleetmule-agents worktrees/fleetmule-agent-tgbot; do
  cd /c/D/dev/c/w/w4/flm/fleetmule-platform/$repo
  # edit pyproject.toml — swap path → git+tag
  uv lock
  uv run ruff check .
  uv run pytest -q
  git add pyproject.toml uv.lock
  git commit -m "🔧 chore: switch fleetmule-core source to git+tag v0.1.0 (P1.7 follow-up)"
done
```

The new Phase 6 surfaces (`fleetmule-agent-whatsapp`, `fleetmule-agent-slack`)
should also be updated if they were scaffolded with path sources. Check their
pyproject before tagging their first releases.

## Step 7 — Verify CI builds across the matrix

Push the migration branch and watch the GitHub Actions runs across all consumer
repos:

- `fleetmule-platform-api` — backend test + Docker build
- `fleetmule-agents` — lint + test
- `fleetmule-agent-tgbot` — lint + test + Docker build

All three should now succeed in clean CI checkouts. Once green, the
`migration/mcp-to-core` branch is merge-ready.

## Step 8 — Mark task #31 complete

```bash
# from any worktree
TaskUpdate 31 status=completed
```

And bump `fleetmule-core/v0.1.0` → `v0.1.1` in its `pyproject.toml`, push to
main, watch the auto-tag workflow run successfully (this is the final
acceptance gate proving the release CI works end-to-end).

---

## Rollback

If a consumer breaks after the source swap:

1. Revert the consumer's pyproject + uv.lock to the path source.
2. The local workspace continues to work for development.
3. Diagnose the build issue (most often: SSH key missing in CI, or tag not
   pushed). Fix and re-attempt the swap on the affected consumer only.

The git+tag source is the **only** change in this runbook — no code changes,
no schema changes, no rollouts. A botched swap is purely a build-system
problem and can be unstuck without touching production.

---

## After this runbook

- Future fleetmule-core changes follow the standard flow: branch → PR → merge
  to main → release workflow auto-bumps tag → consumer repos pin the new tag
  in their pyproject as needed.
- The `extraPaths` Pyright workaround in `fleetmule-api/pyproject.toml` is
  obsolete and was removed in step 4. Pyright will resolve the package via
  the normal site-packages install once `uv sync` runs.
- Task #31's blocker on Docker/CI builds is resolved.
