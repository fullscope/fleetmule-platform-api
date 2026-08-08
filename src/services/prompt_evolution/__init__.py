"""Prompt evolution — the daily analysis pass behind Molly's evolving prompt.

Reads the turn notes Molly's surfaces already write, distils them into
signal clusters, files bug-candidate issues for code-shaped failures, and
— when the evidence clears its thresholds — drafts a pull request that
edits the machine-curated fence of the global prompt. Nothing here writes
to the prompt at runtime: git is the only store, a human review is the
only gate.

Module map:
- ``signals``          — deterministic tallies over ``usage_records`` turn notes
- ``deferred_signals`` — cross-user memory clusters + correction-turn counts
- ``github_client``    — minimal async GitHub App client (contents, PRs, issues)
- ``logfire_client``   — read-only trace enrichment for bug candidates
- ``pipeline``         — the orchestration the Celery beat task runs
"""
