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
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlmodel.ext.asyncio.session import AsyncSession

from src.workers.tasks.automation_runner import (
    BACKFILL_BATCH_LIMIT,
    _handle_document_ai_backfill,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def sqlmodel_db(engine: AsyncEngine):
    """Transactional SQLModel AsyncSession, rolled back on teardown."""
    async with engine.connect() as connection:
        transaction = await connection.begin()
        session = AsyncSession(bind=connection, expire_on_commit=False)
        yield session
        await session.close()
        await transaction.rollback()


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
) -> EntityDocument:
    doc = EntityDocument(
        client_id=client_id,
        entity_type=EntityType.driver,
        entity_id=entity_id,
        document_type=document_type,
        status=status,
        extracted_data=extracted_data,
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
