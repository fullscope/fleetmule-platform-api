"""
Integration tests for the document_ai_backfill automation handler
(``_handle_document_ai_backfill`` in ``src/workers/tasks/automation_runner.py``).

Uses a real (in-memory SQLite) database so the actual SQL filtering
(extracted_data IS NULL, status != rejected, has attached files, oldest
first, batch cap) is exercised — not just mocked query results.
``extract_document_data`` and ``check_credit_limit`` are patched to avoid
real S3/AI/usage dependencies.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.scheduled_task import (
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskType,
)
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.workers.tasks.automation_runner import (
    BACKFILL_BATCH_LIMIT,
    REPAIR_ATTEMPTED_MARKER,
    REPAIR_EXPIRY_THRESHOLD_DAYS,
    _handle_document_ai_backfill,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def sqlmodel_db():
    """A dedicated, disposable in-memory SQLite engine + session, fresh for
    every test in this file (rather than the shared session-scoped ``engine``
    fixture from ``conftest.py``, which several tests below deliberately do
    not use — see the note below).

    The session is bound directly to the *engine* (matching
    ``get_async_db()`` in ``src/workers/async_bridge.py``, the real worker's
    session factory), not to a pre-begun ``Connection``. That matters because
    several tests here exercise real ``await db.rollback()`` calls (see
    ``_persist_backfill_extraction_error`` in automation_runner.py, the Bug 1
    fix), and rollback semantics only match production when the session owns
    its own transaction: ``commit()`` is durable and ``rollback()`` undoes
    only the work since the last commit.

    The shared ``db``/``engine`` fixtures instead bind a session to an
    *already-begun* ``Connection`` so the whole test can be rolled back at
    teardown for speed. Under that scheme, without SQLAlchemy's SAVEPOINT
    ``join_transaction_mode`` *and* the additional aiosqlite/pysqlite
    isolation-level workaround SQLAlchemy's docs call out as required for
    correct SAVEPOINT behaviour, an explicit mid-test ``rollback()`` unwinds
    the *entire* outer transaction — including rows committed earlier in the
    same test (e.g. the carrier/task/run created in setup) — which is both
    unrepresentative of production and, if the workaround is applied to the
    shared engine, a cross-test data-leak risk. A disposable per-test engine
    sidesteps all of that and is cheap enough for this file's small (<=55
    row) fixtures.
    """
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    async with AsyncSession(engine, expire_on_commit=False) as session:
        yield session

    await engine.dispose()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, usdot: str = "9991001") -> Client:
    carrier = Client(
        name="Backfill Test Carrier LLC",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _make_task(db: AsyncSession, client_id: int) -> ScheduledTask:
    task = ScheduledTask(
        client_id=client_id,
        name="Document Analysis",
        task_type=ScheduledTaskType.document_ai_backfill,
        interval_minutes=1440,
        delivery_channels=[],
        is_system=True,
    )
    await task.save(db)
    return task


async def _make_run(db: AsyncSession, task: ScheduledTask) -> ScheduledTaskRun:
    run = ScheduledTaskRun(
        scheduled_task_id=task.id,
        client_id=task.client_id,
    )
    await run.save(db)
    return run


async def _make_document(
    db: AsyncSession,
    client_id: int,
    *,
    status: DocumentStatus = DocumentStatus.valid,
    extracted_data: dict | None = None,
    with_file: bool = True,
    entity_id: int = 1,
    document_type: str = "CDL",
    expiry_date=None,
) -> EntityDocument:
    doc = EntityDocument(
        client_id=client_id,
        entity_type=EntityType.driver,
        entity_id=entity_id,
        document_type=document_type,
        status=status,
        extracted_data=extracted_data,
        expiry_date=expiry_date,
    )
    await doc.save(db)
    if with_file:
        file_row = EntityDocumentFile(
            document_id=doc.id,
            s3_key=f"clients/{client_id}/driver/{entity_id}/cdl.pdf",
            filename="cdl.pdf",
            mime_type="application/pdf",
            size_bytes=1024,
            is_primary=True,
        )
        await file_row.save(db)
    return doc


def _ok_extract(expiry_date=None):
    """Return a fake extract_document_data that sets extracted_data + optional expiry."""

    async def _fake(db, document_id, usage_out=None):
        doc = await EntityDocument.find(db, document_id)
        doc.extracted_data = {"field": "value"}
        if expiry_date is not None:
            doc.expiry_date = expiry_date
        await doc.save(db)
        return doc.extracted_data

    return _fake


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestDocumentAiBackfillSelection:
    async def test_only_null_extracted_docs_with_files_are_selected(
        self, sqlmodel_db: AsyncSession
    ):
        """Only extracted_data=NULL, non-rejected docs with >=1 file are scanned."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9991001")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        # Eligible: NULL extracted_data + has a file.
        eligible = await _make_document(db, carrier.id, entity_id=1)

        # Not eligible: already extracted.
        await _make_document(
            db, carrier.id, entity_id=2, extracted_data={"already": "done"}
        )

        # Not eligible: rejected status.
        await _make_document(
            db, carrier.id, entity_id=3, status=DocumentStatus.rejected
        )

        # Not eligible: no attached file.
        await _make_document(db, carrier.id, entity_id=4, with_file=False)

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_ok_extract()),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["scanned"] == 1
        assert result["output_data"]["extracted"] == 1
        assert result["output_data"]["failed"] == 0
        assert result["output_data"]["credit_blocked"] == 0

        await db.refresh(eligible)
        assert eligible.extracted_data == {"field": "value"}

    async def test_batch_capped_at_backfill_batch_limit(
        self, sqlmodel_db: AsyncSession
    ):
        """No more than BACKFILL_BATCH_LIMIT documents are processed per run."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9991002")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        for i in range(BACKFILL_BATCH_LIMIT + 5):
            await _make_document(db, carrier.id, entity_id=100 + i)

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_ok_extract()),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["scanned"] == BACKFILL_BATCH_LIMIT
        assert result["output_data"]["extracted"] == BACKFILL_BATCH_LIMIT

    async def test_oldest_documents_processed_first(self, sqlmodel_db: AsyncSession):
        """Documents are processed oldest-created first."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9991003")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        older = await _make_document(db, carrier.id, entity_id=1)
        older.created_at = datetime.now(UTC) - timedelta(days=5)
        await older.save(db)

        newer = await _make_document(db, carrier.id, entity_id=2)
        newer.created_at = datetime.now(UTC)
        await newer.save(db)

        processed_order: list[int] = []

        async def _fake_extract(db_, document_id, usage_out=None):
            processed_order.append(document_id)
            doc = await EntityDocument.find(db_, document_id)
            doc.extracted_data = {"field": "value"}
            await doc.save(db_)
            return doc.extracted_data

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_fake_extract),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            await _handle_document_ai_backfill(db, task, run)

        assert processed_order == [older.id, newer.id]

    async def test_a_new_cdl_is_read_ahead_of_a_full_backlog(
        self, sqlmodel_db: AsyncSession
    ):
        """ENG-952: oldest-first alone left a new CDL unread for as long as a
        batch's worth of older documents was waiting, and a paid MVR or PSP is
        checked against the CDL's reading."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9991004")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        for i in range(BACKFILL_BATCH_LIMIT):
            backlog = await _make_document(
                db, carrier.id, entity_id=200 + i, document_type="Medical card"
            )
            backlog.created_at = datetime.now(UTC) - timedelta(days=30)
            await backlog.save(db)
        cdl = await _make_document(
            db, carrier.id, entity_id=999, document_type="CDL Front"
        )

        processed: list[int] = []

        async def _fake_extract(db_, document_id, usage_out=None):
            processed.append(document_id)
            doc = await EntityDocument.find(db_, document_id)
            doc.extracted_data = {"field": "value"}
            await doc.save(db_)
            return doc.extracted_data

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_fake_extract),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            await _handle_document_ai_backfill(db, task, run)

        assert processed[0] == cdl.id
        assert len(processed) == BACKFILL_BATCH_LIMIT


class TestDocumentAiBackfillFailureHandling:
    async def test_failure_on_one_doc_continues_to_next(
        self, sqlmodel_db: AsyncSession
    ):
        """A failing extraction is counted and does not stop the batch."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9991004")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        failing = await _make_document(db, carrier.id, entity_id=1)
        succeeding = await _make_document(db, carrier.id, entity_id=2)

        async def _fake_extract(db_, document_id, usage_out=None):
            if document_id == failing.id:
                raise ValueError("AI extraction failed for document")
            doc = await EntityDocument.find(db_, document_id)
            doc.extracted_data = {"field": "value"}
            await doc.save(db_)
            return doc.extracted_data

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_fake_extract),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["scanned"] == 2
        assert result["output_data"]["failed"] == 1
        assert result["output_data"]["extracted"] == 1

        await db.refresh(succeeding)
        assert succeeding.extracted_data == {"field": "value"}

    async def test_failure_persists_error_blob_on_the_document(
        self, sqlmodel_db: AsyncSession
    ):
        """A failed extraction writes an {"error": ...} blob to extracted_data
        instead of leaving it NULL — otherwise the document is re-attempted
        forever on every subsequent daily run (production bug: document_id=287,
        deleted S3 object, failed identically on two consecutive days)."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9991008")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        failing = await _make_document(db, carrier.id, entity_id=1)

        async def _fake_extract(db_, document_id, usage_out=None):
            raise ValueError(
                "Failed to download file from S3 for document "
                f"{document_id} (key=clients/1/driver/1/cdl.pdf)"
            )

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_fake_extract),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["failed"] == 1

        refreshed = await EntityDocument.find(db, failing.id)
        assert refreshed is not None
        assert refreshed.extracted_data is not None
        assert refreshed.extracted_data.get("error")
        assert "S3" in refreshed.extracted_data["error"]

    async def test_failed_document_excluded_from_next_run_scan(
        self, sqlmodel_db: AsyncSession
    ):
        """Once the error blob is persisted, a subsequent run's `extracted_data
        IS NULL` selection must skip the document — the whole point of
        persisting the error blob is to stop re-attempting a permanently
        broken document (e.g. a deleted S3 object) on every daily run."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9991009")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        await _make_document(db, carrier.id, entity_id=1)

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=ValueError("NoSuchKey")),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            first_run_result = await _handle_document_ai_backfill(db, task, run)

        assert first_run_result["output_data"]["scanned"] == 1
        assert first_run_result["output_data"]["failed"] == 1

        # Second run (e.g. the next day) — the broken document must not be
        # re-selected, so nothing should be scanned or extracted this time.
        run2 = await _make_run(db, task)
        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=ValueError("NoSuchKey")),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            second_run_result = await _handle_document_ai_backfill(db, task, run2)

        assert second_run_result["output_data"]["scanned"] == 0
        assert second_run_result["output_data"]["failed"] == 0

    async def test_preexisting_error_blob_is_excluded_from_scan(
        self, sqlmodel_db: AsyncSession
    ):
        """A document whose extracted_data already holds an {"error": ...}
        blob (persisted by a previous run) must not be re-selected — this
        directly exercises the `extracted_data IS NULL` filter without
        needing to go through a live failure/rollback in this test."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9991010")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        await _make_document(
            db,
            carrier.id,
            entity_id=1,
            extracted_data={"error": "Failed to download file from S3 (NoSuchKey)"},
        )
        eligible = await _make_document(db, carrier.id, entity_id=2)

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_ok_extract()),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["scanned"] == 1
        assert result["output_data"]["extracted"] == 1

        await db.refresh(eligible)
        assert eligible.extracted_data == {"field": "value"}

    async def test_one_bad_document_among_several_does_not_abort_the_batch(
        self, sqlmodel_db: AsyncSession
    ):
        """A failure on a document in the middle of the batch must not
        prevent later documents in the same run from being processed."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9991011")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        now = datetime.now(UTC)
        first = await _make_document(db, carrier.id, entity_id=1)
        first.created_at = now - timedelta(minutes=3)
        await first.save(db)

        bad = await _make_document(db, carrier.id, entity_id=2)
        bad.created_at = now - timedelta(minutes=2)
        await bad.save(db)

        last = await _make_document(db, carrier.id, entity_id=3)
        last.created_at = now - timedelta(minutes=1)
        await last.save(db)

        async def _fake_extract(db_, document_id, usage_out=None):
            if document_id == bad.id:
                raise RuntimeError("boom")
            doc = await EntityDocument.find(db_, document_id)
            doc.extracted_data = {"field": "value"}
            await doc.save(db_)
            return doc.extracted_data

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_fake_extract),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["scanned"] == 3
        assert result["output_data"]["failed"] == 1
        assert result["output_data"]["extracted"] == 2

        await db.refresh(first)
        await db.refresh(last)
        assert first.extracted_data == {"field": "value"}
        assert last.extracted_data == {"field": "value"}

        refreshed_bad = await EntityDocument.find(db, bad.id)
        assert refreshed_bad.extracted_data == {"error": "boom"}


class TestDocumentAiBackfillSoftTimeLimit:
    async def test_soft_time_limit_exceeded_propagates_out_of_the_loop(
        self, sqlmodel_db: AsyncSession
    ):
        """SoftTimeLimitExceeded must never be swallowed as a generic
        extraction failure — it must propagate out of the handler so the
        outer run is marked as timed-out instead of the worker silently
        continuing to burn through the rest of the batch past the hard
        Celery time limit."""
        from celery.exceptions import SoftTimeLimitExceeded

        db = sqlmodel_db
        carrier = await _make_carrier(db, "9991012")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        await _make_document(db, carrier.id, entity_id=1)
        await _make_document(db, carrier.id, entity_id=2)

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=SoftTimeLimitExceeded()),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            with pytest.raises(SoftTimeLimitExceeded):
                await _handle_document_ai_backfill(db, task, run)


class TestDocumentAiBackfillCreditLimit:
    async def test_credit_exhausted_stops_early_and_reports_blocked(
        self, sqlmodel_db: AsyncSession
    ):
        """When the carrier's Document AI credit limit is exhausted, no
        further docs are processed and credit_blocked reflects the remainder.
        """
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9991005")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        await _make_document(db, carrier.id, entity_id=1)
        await _make_document(db, carrier.id, entity_id=2)

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_ok_extract()),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(False, 2_000_000, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["scanned"] == 2
        assert result["output_data"]["extracted"] == 0
        assert result["output_data"]["credit_blocked"] == 2


class TestDocumentAiBackfillRepairCreditLimit:
    async def test_repair_pass_credit_exhaustion_is_folded_into_credit_blocked(
        self, sqlmodel_db: AsyncSession
    ):
        """When the carrier's Document AI credit limit is exhausted mid-way
        through the repair pass, the number of repair candidates skipped
        must be folded into the same `credit_blocked` field the primary
        pass reports through (Fix J) — not silently dropped."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9992010")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        far_past = datetime.now(UTC) - timedelta(days=REPAIR_EXPIRY_THRESHOLD_DAYS + 10)
        for i in range(2):
            await _make_document(
                db,
                carrier.id,
                entity_id=300 + i,
                extracted_data={"expiration_date": "2020-01-01"},
                expiry_date=far_past,
            )

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_ok_extract()),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                # Primary pass never runs (no never-extracted docs), so the
                # repair loop's very first credit check is exhausted.
                new=AsyncMock(return_value=(False, 2_000_000, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["repaired"] == 0
        assert result["output_data"]["repair_failed"] == 0
        assert result["output_data"]["credit_blocked"] == 2


class TestDocumentAiBackfillTimeBudget:
    async def test_spent_budget_defers_the_rest_to_the_next_run(
        self, sqlmodel_db: AsyncSession
    ):
        """Once the run's time budget is spent no new document is started:
        the backfill must not hold a shared worker slot for half an hour."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9991015")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        await _make_document(db, carrier.id, entity_id=1)
        await _make_document(db, carrier.id, entity_id=2)

        extract = AsyncMock(side_effect=_ok_extract())
        with (
            patch(
                "src.workers.tasks.automation_runner.BACKFILL_TIME_BUDGET_SECONDS", 0
            ),
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=extract,
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["scanned"] == 2
        assert result["output_data"]["extracted"] == 0
        assert result["output_data"]["deferred"] == 2
        assert extract.await_count == 0
        assert "Deferred to next run: 2" in result["output_text"]

    async def test_budget_not_spent_processes_the_batch(
        self, sqlmodel_db: AsyncSession
    ):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9991016")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        await _make_document(db, carrier.id, entity_id=1)
        await _make_document(db, carrier.id, entity_id=2)

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_ok_extract()),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["extracted"] == 2
        assert result["output_data"]["deferred"] == 0


class TestDocumentAiBackfillOutputShape:
    async def test_output_data_has_expected_keys(self, sqlmodel_db: AsyncSession):
        """output_data must always contain the five documented count keys."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9991006")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        with patch(
            "fleetmule_core.services.usage.usage_service.check_credit_limit",
            new=AsyncMock(return_value=(True, 0, 2_000_000)),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert "output_text" in result
        data = result["output_data"]
        for key in (
            "scanned",
            "extracted",
            "expiry_captured",
            "failed",
            "credit_blocked",
        ):
            assert key in data

    async def test_expiry_captured_counted_when_extraction_sets_expiry(
        self, sqlmodel_db: AsyncSession
    ):
        """expiry_captured increments when extraction newly sets an expiry_date."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9991007")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        await _make_document(db, carrier.id, entity_id=1)
        future_expiry = datetime.now(UTC) + timedelta(days=180)

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_ok_extract(expiry_date=future_expiry)),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["expiry_captured"] == 1


class TestDocumentAiRepairPass:
    """Tests for the WS3.4 repair pass appended to _handle_document_ai_backfill:
    after the primary never-extracted batch, re-extract already-extracted
    documents whose stored expiry_date looks like a bogus far-past extraction.
    """

    async def test_far_past_expiry_document_is_repaired_and_marked(
        self, sqlmodel_db: AsyncSession
    ):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9992001")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        far_past = datetime.now(UTC) - timedelta(days=REPAIR_EXPIRY_THRESHOLD_DAYS + 10)
        doc = await _make_document(
            db,
            carrier.id,
            entity_id=1,
            extracted_data={"expiration_date": "2020-01-01"},
            expiry_date=far_past,
        )

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_ok_extract()),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["repaired"] == 1
        assert result["output_data"]["repair_failed"] == 0

        refreshed = await EntityDocument.find(db, doc.id)
        assert refreshed.extracted_data.get("field") == "value"
        assert REPAIR_ATTEMPTED_MARKER in refreshed.extracted_data

    async def test_already_marked_document_is_skipped(self, sqlmodel_db: AsyncSession):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9992002")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        far_past = datetime.now(UTC) - timedelta(days=REPAIR_EXPIRY_THRESHOLD_DAYS + 10)
        await _make_document(
            db,
            carrier.id,
            entity_id=1,
            extracted_data={
                "expiration_date": "2020-01-01",
                REPAIR_ATTEMPTED_MARKER: "2026-01-01T00:00:00+00:00",
            },
            expiry_date=far_past,
        )

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_ok_extract()),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["repaired"] == 0
        assert result["output_data"]["repair_failed"] == 0

    async def test_error_blob_document_is_skipped(self, sqlmodel_db: AsyncSession):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9992003")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        far_past = datetime.now(UTC) - timedelta(days=REPAIR_EXPIRY_THRESHOLD_DAYS + 10)
        await _make_document(
            db,
            carrier.id,
            entity_id=1,
            extracted_data={"error": "Failed to download file from S3"},
            expiry_date=far_past,
        )

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_ok_extract()),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["repaired"] == 0
        assert result["output_data"]["repair_failed"] == 0

    async def test_test_date_only_expiry_document_is_skipped(
        self, sqlmodel_db: AsyncSession
    ):
        """A Drug Test document whose expiry came only from test_date is
        legitimately always in the past (D5) — must not be repaired."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9992004")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        far_past = datetime.now(UTC) - timedelta(days=REPAIR_EXPIRY_THRESHOLD_DAYS + 10)
        await _make_document(
            db,
            carrier.id,
            entity_id=1,
            document_type="Drug Test",
            extracted_data={"test_date": "2020-01-01"},
            expiry_date=far_past,
        )

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_ok_extract()),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["repaired"] == 0
        assert result["output_data"]["repair_failed"] == 0

    async def test_null_expiration_date_alongside_test_date_is_skipped(
        self, sqlmodel_db: AsyncSession
    ):
        """A field explicitly set to None (e.g. {"test_date": ..., "expira-
        tion_date": None}) must not count as "has a true expiry field" —
        key *presence* is not the same as a *truthy* value. Before Fix G,
        `"expiration_date" in extracted_data` was True even though the value
        was None, so this Drug Test/DVIR doc incorrectly lost its test-date-
        only exemption and was treated as repair-eligible."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9992009")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        far_past = datetime.now(UTC) - timedelta(days=REPAIR_EXPIRY_THRESHOLD_DAYS + 10)
        await _make_document(
            db,
            carrier.id,
            entity_id=1,
            document_type="Drug Test",
            extracted_data={"test_date": "2020-01-01", "expiration_date": None},
            expiry_date=far_past,
        )

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_ok_extract()),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["repaired"] == 0
        assert result["output_data"]["repair_failed"] == 0

    async def test_budget_exhausted_by_primary_batch_skips_repair(
        self, sqlmodel_db: AsyncSession
    ):
        """When the primary never-extracted batch already consumed the full
        BACKFILL_BATCH_LIMIT, the repair pass must not run at all."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9992005")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        for i in range(BACKFILL_BATCH_LIMIT):
            await _make_document(db, carrier.id, entity_id=100 + i)

        far_past = datetime.now(UTC) - timedelta(days=REPAIR_EXPIRY_THRESHOLD_DAYS + 10)
        repair_candidate = await _make_document(
            db,
            carrier.id,
            entity_id=999,
            extracted_data={"expiration_date": "2020-01-01"},
            expiry_date=far_past,
        )

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_ok_extract()),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["scanned"] == BACKFILL_BATCH_LIMIT
        assert result["output_data"]["repaired"] == 0
        assert result["output_data"]["repair_failed"] == 0

        refreshed = await EntityDocument.find(db, repair_candidate.id)
        assert REPAIR_ATTEMPTED_MARKER not in (refreshed.extracted_data or {})

    async def test_failed_repair_extraction_is_marked_and_counted(
        self, sqlmodel_db: AsyncSession
    ):
        """A repair-pass extraction failure is counted in repair_failed and
        still gets the attempted marker so it isn't retried every day — and,
        critically, the previously-extracted fields survive the failure
        instead of being destroyed by the error blob (Fix A: merge, not
        replace, in _persist_backfill_extraction_error)."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9992006")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        far_past = datetime.now(UTC) - timedelta(days=REPAIR_EXPIRY_THRESHOLD_DAYS + 10)
        doc = await _make_document(
            db,
            carrier.id,
            entity_id=1,
            extracted_data={"expiration_date": "2020-01-01"},
            expiry_date=far_past,
        )

        with (
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=ValueError("boom")),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["repaired"] == 0
        assert result["output_data"]["repair_failed"] == 1

        refreshed = await EntityDocument.find(db, doc.id)
        assert refreshed.extracted_data.get("error") == "boom"
        assert REPAIR_ATTEMPTED_MARKER in refreshed.extracted_data
        # The original extracted field must survive alongside the error and
        # the attempted marker — a transient repair failure must not destroy
        # previously extracted data.
        assert refreshed.extracted_data.get("expiration_date") == "2020-01-01"

    async def test_ineligible_docs_ahead_in_sort_order_do_not_starve_eligible_doc(
        self, sqlmodel_db: AsyncSession
    ):
        """Starvation guard, sized so it genuinely discriminates.

        Ineligible docs keep a far-past expiry_date and sort first (oldest
        expiry_date first). Two ineligible classes exist:
        - marker/error blobs — excluded in SQL (Fix D);
        - test_date/inspection_date-only docs (Drug Test / DVIR: far-past
          expiry is legitimate and exempt) — cannot be excluded in SQL, so
          the repair pass keyset-paginates past them.

        With BACKFILL_BATCH_LIMIT patched to 2 and _REPAIR_MAX_PAGES patched
        to 2 (chunk = budget*3 = 6, max 12 SQL-visible rows scanned):
        - 12 marked docs with the oldest expiries would consume both pages
          if the SQL marker exclusion were removed -> test fails;
        - 7 test_date-only docs ahead of the eligible doc force pagination:
          page 1 = 6 test-date rows (0 eligible), page 2 = last test-date
          row + the eligible doc -> repaired. A single non-paginated
          LIMIT-6 fetch would never reach the eligible doc -> test fails.
        """
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9992008")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        base = datetime.now(UTC)
        # Class 1 — marked docs, oldest expiries. Must be SQL-excluded or
        # they exhaust both pages.
        for i in range(12):
            await _make_document(
                db,
                carrier.id,
                entity_id=200 + i,
                extracted_data={
                    "expiration_date": "2015-01-01",
                    REPAIR_ATTEMPTED_MARKER: "2026-01-01T00:00:00+00:00",
                },
                expiry_date=base
                - timedelta(days=REPAIR_EXPIRY_THRESHOLD_DAYS + 2000, minutes=i),
            )
        # Class 1b — error blob, also SQL-excluded.
        await _make_document(
            db,
            carrier.id,
            entity_id=213,
            extracted_data={"error": "Failed to download file from S3"},
            expiry_date=base - timedelta(days=REPAIR_EXPIRY_THRESHOLD_DAYS + 1900),
        )
        # Class 2 — test_date-only docs (Python-ineligible, SQL-visible).
        # Sort ahead of the eligible doc; pagination must walk past them.
        for i in range(7):
            await _make_document(
                db,
                carrier.id,
                entity_id=220 + i,
                extracted_data={"test_date": "2019-06-01"},
                expiry_date=base
                - timedelta(days=REPAIR_EXPIRY_THRESHOLD_DAYS + 1500, minutes=i),
            )

        # Eligible: far-past expiry, no marker/error, true expiry field,
        # sorts after every ineligible doc above.
        eligible = await _make_document(
            db,
            carrier.id,
            entity_id=240,
            extracted_data={"expiration_date": "2020-01-01"},
            expiry_date=base - timedelta(days=REPAIR_EXPIRY_THRESHOLD_DAYS + 10),
        )

        with (
            patch("src.workers.tasks.automation_runner.BACKFILL_BATCH_LIMIT", 2),
            patch("src.workers.tasks.automation_runner._REPAIR_MAX_PAGES", 2),
            patch(
                "fleetmule_core.services.docs.documents.extract_document_data",
                new=AsyncMock(side_effect=_ok_extract()),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(True, 0, 2_000_000)),
            ),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        assert result["output_data"]["repaired"] == 1
        assert result["output_data"]["repair_failed"] == 0

        refreshed = await EntityDocument.find(db, eligible.id)
        assert refreshed.extracted_data.get("field") == "value"
        assert REPAIR_ATTEMPTED_MARKER in refreshed.extracted_data

        # Drug Test / DVIR docs were walked past, not repaired or marked.
        for i in range(7):
            docs = await db.exec(
                select(EntityDocument).where(
                    EntityDocument.client_id == carrier.id,
                    EntityDocument.entity_id == 220 + i,
                )
            )
            test_date_doc = docs.one()
            assert test_date_doc.extracted_data == {"test_date": "2019-06-01"}

    async def test_output_data_includes_repair_keys(self, sqlmodel_db: AsyncSession):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "9992007")
        task = await _make_task(db, carrier.id)
        run = await _make_run(db, task)

        with patch(
            "fleetmule_core.services.usage.usage_service.check_credit_limit",
            new=AsyncMock(return_value=(True, 0, 2_000_000)),
        ):
            result = await _handle_document_ai_backfill(db, task, run)

        data = result["output_data"]
        assert "repaired" in data
        assert "repair_failed" in data
        assert "Repaired" in result["output_text"]
