"""Unit tests for the deferred (context-only) signals.

The correction count runs a sequential scan by construction — EXPLAIN
shows ``chat_messages`` has no index serving ``role`` + ``created_at``,
even with ``enable_seqscan=off``. These tests pin the guard that stops
that scan from silently becoming the most expensive thing the daily pass
does, and the "not measured" value that must never read as "zero".
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.services.prompt_evolution import deferred_signals
from src.services.prompt_evolution.signals import SignalReport, render_nominees_report

CUTOFF = datetime(2026, 7, 24, tzinfo=UTC)


def _db_returning(rows: list) -> AsyncMock:
    """Session double for the pure-clustering tests, which need fixed rows.

    Anything asserting *query* behaviour uses the real ``db`` fixture — a
    mock would only echo back the contract the test invented.
    """
    result = MagicMock()
    result.all.return_value = rows
    db = AsyncMock()
    db.exec.return_value = result
    return db


class TestCorrectionScanGuard:
    @pytest.mark.asyncio
    async def test_scan_is_skipped_on_a_large_table(self):
        db = AsyncMock()
        with patch.object(
            deferred_signals,
            "_estimated_rows",
            AsyncMock(return_value=deferred_signals._CORRECTION_SCAN_MAX_ROWS + 1),
        ):
            result = await deferred_signals.count_correction_turns(db, cutoff=CUTOFF)
        assert result is None
        # The point of the guard: the expensive query never ran.
        db.exec.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_scan_runs_below_the_threshold(self, db):
        """Real session: the guard lets it through *and* the SQL executes."""
        with patch.object(
            deferred_signals, "_estimated_rows", AsyncMock(return_value=1_000)
        ):
            result = await deferred_signals.count_correction_turns(db, cutoff=CUTOFF)
        assert isinstance(result, int)

    @pytest.mark.asyncio
    async def test_missing_estimate_does_not_block_the_scan(self, db):
        """SQLite (tests) has no pg_class; the tiny DB is safe to scan."""
        with patch.object(
            deferred_signals, "_estimated_rows", AsyncMock(return_value=None)
        ):
            assert await deferred_signals.count_correction_turns(db, cutoff=CUTOFF) == 0

    @pytest.mark.asyncio
    async def test_estimate_failure_is_swallowed(self):
        db = AsyncMock()
        db.exec.side_effect = RuntimeError("no such table: pg_class")
        assert await deferred_signals._estimated_rows(db, "chat_messages") is None


class TestAgainstARealSession:
    """Execute the statements, don't mock them.

    A mocked session defines its own contract: it returns whatever the test
    told it to. That hid a real defect — SQLModel's ``exec`` only unwraps
    single columns for its own ``SelectOfScalar``, so a plain SQLAlchemy
    ``count()`` came back as a ``Row`` and the int conversion raised on
    every production run. These tests run the SQL for real, which is the
    only way that class of bug shows up.
    """

    @pytest.mark.asyncio
    async def test_correction_count_returns_a_number(self, db):
        result = await deferred_signals.count_correction_turns(db, cutoff=CUTOFF)
        assert isinstance(result, int)

    @pytest.mark.asyncio
    async def test_correction_count_finds_a_planted_correction(self, db):
        from uuid import uuid4

        from fleetmule_core.models.chat import ChatConversation, ChatMessage

        conversation = ChatConversation(id=uuid4(), client_id=1, user_id=1)
        db.add(conversation)
        await db.flush()
        for content in (
            "No, that is the wrong driver",  # matches "no, %"
            "please list the drivers",  # ordinary request
        ):
            db.add(
                ChatMessage(
                    conversation_id=conversation.id, role="user", content=content
                )
            )
        await db.flush()

        result = await deferred_signals.count_correction_turns(
            db, cutoff=datetime.now(UTC) - timedelta(days=1)
        )
        assert result == 1

    @pytest.mark.asyncio
    async def test_memory_clustering_runs(self, db):
        assert await deferred_signals.cluster_user_memories(db, cutoff=CUTOFF) == []


class TestNotMeasuredIsNotZero:
    def _report(self, corrections: int | None) -> str:
        report = SignalReport(window_days=7, requested_window_days=7)
        report.correction_turns = corrections
        from src.services.prompt_evolution.signals import select_nominees

        return render_nominees_report(report, select_nominees(report))

    def test_zero_reads_as_a_measurement(self):
        assert "0 turns where a user re-corrected" in self._report(0)

    def test_none_reads_as_not_measured(self):
        text = self._report(None)
        assert "not measured this pass" in text
        assert "None turns" not in text


class TestMemoryClusterOrdering:
    @pytest.mark.asyncio
    async def test_most_shared_clusters_come_first(self):
        rows = [(u, "trucks are called units here") for u in (1, 2, 3)]
        rows += [(u, "always attach the rate confirmation") for u in (4, 5, 6, 7)]
        db = _db_returning(rows)

        lines = await deferred_signals.cluster_user_memories(
            db, cutoff=datetime.now(UTC) - timedelta(days=7)
        )
        assert len(lines) == 2
        assert lines[0].startswith("(4 users")

    @pytest.mark.asyncio
    async def test_cluster_below_user_threshold_is_dropped(self):
        db = _db_returning([(1, "a fact"), (2, "a fact")])
        assert await deferred_signals.cluster_user_memories(db, cutoff=CUTOFF) == []
