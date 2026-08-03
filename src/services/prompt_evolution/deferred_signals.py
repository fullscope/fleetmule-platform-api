"""Deferred signals: correction turns and cross-user memory clusters.

These catch the turns where nothing errored but Molly still behaved wrong
— a user re-correcting the assistant, or many users independently storing
the same fact. Both are *context* for the reflector, never nominees on
their own, and both are reduced to counts and redacted fragments before
they leave this module: raw chat and memory content stays in the
database.
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime

import structlog
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.services.prompt_evolution.signals import redact

logger = structlog.get_logger(__name__)

# Correction-shaped openers, as prefix patterns. Deliberately narrow:
# precision beats recall for a statistic that only ever adds context.
# Matched in SQL rather than in Python so the whole window is counted
# without loading a single message body into this process — the bodies are
# conversation content, and this module's contract is that none of it
# leaves the database.
_CORRECTION_PREFIXES = (
    "no, %",
    "no. %",
    "no! %",
    "no i %",
    "that's not%",
    "thats not%",
    "that's wrong%",
    "that is wrong%",
    "wrong, %",
    "not what i asked%",
    "not what i meant%",
    "not what i wanted%",
    "i said %",
    "i meant %",
    "i asked for %",
    "again, %",
    "still not %",
    "still wrong%",
)

# Above this estimated row count, the correction scan is skipped rather than
# run. Half a million rows of one ILIKE sweep is a few seconds on a daily
# batch; ten million is not, and the signal is context only — never a
# nominee, never graded — so it is the first thing that should give way.
_CORRECTION_SCAN_MAX_ROWS = 500_000

_MIN_CLUSTER_USERS = 3
_MAX_CLUSTERS = 10
_MAX_MEMORY_ROWS = 20_000
_REPRESENTATIVE_CHARS = 160


async def _estimated_rows(db: AsyncSession, table: str) -> int | None:
    """Planner's row estimate for ``table``, or ``None`` if unavailable.

    Read from ``pg_class`` rather than counted: the estimate is free, and
    the caller only needs an order of magnitude to decide whether a scan is
    affordable. Returns ``None`` on any backend without ``pg_class`` (the
    SQLite test database), where the caller's fallback is safe anyway.
    """
    from sqlalchemy import text

    try:
        result = await db.exec(
            text(
                "SELECT reltuples::bigint FROM pg_class WHERE relname = :t"
            ).bindparams(t=table)
        )
        row = result.first()
    except Exception:
        logger.debug("row_estimate_unavailable", table=table, exc_info=True)
        return None
    if row is None or row[0] is None or row[0] < 0:
        return None
    return int(row[0])


async def count_correction_turns(db: AsyncSession, *, cutoff: datetime) -> int | None:
    """Count user turns in the window that open like a re-correction.

    One aggregate query, so no message content crosses the process
    boundary. ``ilike`` is case-insensitive on both backends (native on
    Postgres, lowered on SQLite), which matters because users type "No,"
    and "no,".

    ``chat_messages`` carries no index on ``role`` or ``created_at``, so
    this is a sequential scan by construction — verified with EXPLAIN,
    which reports no index alternative even with ``enable_seqscan=off``.
    That is affordable on a daily batch over a web-chat table today and
    stops being affordable as it grows, so the scan is skipped past
    ``_CORRECTION_SCAN_MAX_ROWS`` rather than quietly becoming the slowest
    thing the pass does.

    Returns ``None`` when the count was not taken, which the report must
    render differently from zero: "no corrections" and "we did not look"
    are opposite pieces of evidence.
    """
    from fleetmule_core.models.chat import ChatMessage
    from sqlalchemy import func, or_
    from sqlalchemy import select as sa_select

    estimate = await _estimated_rows(db, "chat_messages")
    if estimate is not None and estimate > _CORRECTION_SCAN_MAX_ROWS:
        logger.warning(
            "prompt_evolution_correction_scan_skipped",
            estimated_rows=estimate,
            threshold=_CORRECTION_SCAN_MAX_ROWS,
            remedy="add an index on chat_messages (role, created_at) in fleetmule-core",
        )
        return None

    stmt = sa_select(func.count()).where(
        ChatMessage.role == "user",
        ChatMessage.created_at >= cutoff,
        or_(*(ChatMessage.content.ilike(p) for p in _CORRECTION_PREFIXES)),  # type: ignore[union-attr]
    )
    # ``scalar_one``, not ``one``: SQLModel's ``exec`` only unwraps single
    # columns for its own ``SelectOfScalar``. A plain SQLAlchemy aggregate
    # like this one stays a ``Row``, so ``one()`` hands back ``(4,)`` and
    # anything treating it as a number fails.
    return int((await db.exec(stmt)).scalar_one() or 0)


async def cluster_user_memories(db: AsyncSession, *, cutoff: datetime) -> list[str]:
    """Find facts many users stored independently, as redacted one-liners.

    Grouping is by normalised leading tokens — coarse on purpose. The
    output line carries only user/instance counts and a redacted
    representative; it exists to tell the reflector "N users keep having
    to teach Molly this", not to carry the teaching itself.
    """
    from fleetmule_core.models.user_memory import UserMemory

    # Clustering needs the text, so rows do come into memory here — bounded
    # by the cap, newest first (the PK is a monotonic int, so id order is
    # insertion order) and logged when it bites, since a silent truncation
    # would quietly under-report how many users share a gap.
    stmt = (
        select(UserMemory.user_id, UserMemory.content)
        .where(UserMemory.created_at >= cutoff)
        .order_by(UserMemory.id.desc())  # type: ignore[union-attr]
        .limit(_MAX_MEMORY_ROWS)
    )
    rows = (await db.exec(stmt)).all()
    if len(rows) == _MAX_MEMORY_ROWS:
        logger.warning("prompt_evolution_memory_rows_capped", cap=_MAX_MEMORY_ROWS)

    buckets: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for user_id, content in rows:
        text = redact((content or "").strip())
        if not text:
            continue
        tokens = re.findall(r"[a-z_]+", text.lower())
        key = "-".join(sorted(set(tokens[:8]))) or "misc"
        buckets[key].append((user_id, text))

    clusters: list[tuple[int, str]] = []
    for entries in buckets.values():
        users = {user_id for user_id, _ in entries}
        if len(users) < _MIN_CLUSTER_USERS:
            continue
        representative = entries[0][1][:_REPRESENTATIVE_CHARS]
        clusters.append(
            (len(users), f"({len(users)} users, {len(entries)}x) {representative}")
        )
    # Most-shared first: with a cap on how many reach the reflector, the
    # widest-spread gaps are the ones worth the slots.
    clusters.sort(key=lambda item: item[0], reverse=True)
    return [line for _, line in clusters[:_MAX_CLUSTERS]]
