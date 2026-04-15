"""
Integration tests for the auto-expire behaviour inside
_handle_expiration_reminder (automation_runner.py).
"""

from datetime import datetime, timedelta

import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import DocumentStatus, EntityDocument, EntityType
from fleetmule_core.models.scheduled_task import (
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskType,
)
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlmodel.ext.asyncio.session import AsyncSession

from src.workers.tasks.automation_runner import _handle_expiration_reminder

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def sqlmodel_db(engine: AsyncEngine):
    """
    Provides a transactional SQLModel AsyncSession (which exposes .exec())
    for tests that call service/worker functions directly.
    Uses the same rollback-on-teardown pattern as the shared `db` fixture.
    """
    async with engine.connect() as connection:
        transaction = await connection.begin()

        session = AsyncSession(bind=connection, expire_on_commit=False)

        yield session

        await session.close()
        await transaction.rollback()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, usdot: str = "9990001") -> Client:
    carrier = Client(
        name="Expiry Test Carrier LLC",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _make_task(
    db: AsyncSession,
    client_id: int,
    *,
    days_ahead: int = 30,
) -> ScheduledTask:
    task = ScheduledTask(
        client_id=client_id,
        name="Expiry Reminder",
        task_type=ScheduledTaskType.expiration_reminder,
        interval_minutes=1440,
        delivery_channels=["in_app"],
        config={"days_ahead": days_ahead},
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


async def _make_entity_document(
    db: AsyncSession,
    client_id: int,
    *,
    status: DocumentStatus = DocumentStatus.valid,
    expiry_date: datetime | None = None,
) -> EntityDocument:
    doc = EntityDocument(
        client_id=client_id,
        entity_type=EntityType.driver,
        entity_id=1,
        document_type="Medical Card",
        status=status,
        expiry_date=expiry_date,
    )
    await doc.save(db)
    return doc


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestHandleExpirationReminderAutoExpire:
    """Integration tests for the auto-expire side-effect in _handle_expiration_reminder."""

    async def test_expiration_reminder_auto_expires_documents(
        self, sqlmodel_db: AsyncSession
    ):
        """
        _handle_expiration_reminder must:
        - transition a valid doc with past expiry_date to expired
        - leave a valid doc with expiry_date=None untouched
        - include the expired doc in output_data["items"]
        """
        db = sqlmodel_db

        carrier = await _make_carrier(db, "9990001")
        task = await _make_task(db, carrier.id, days_ahead=30)
        run = await _make_run(db, task)

        past_expiry = datetime.now() - timedelta(days=10)

        expired_doc = await _make_entity_document(
            db,
            carrier.id,
            status=DocumentStatus.valid,
            expiry_date=past_expiry,
        )

        no_expiry_doc = await _make_entity_document(
            db,
            carrier.id,
            status=DocumentStatus.valid,
            expiry_date=None,
        )

        result = await _handle_expiration_reminder(db, task, run)

        # The document with a past expiry date must have been transitioned.
        await db.refresh(expired_doc)
        assert expired_doc.status == DocumentStatus.expired

        # The document without an expiry date must remain untouched.
        await db.refresh(no_expiry_doc)
        assert no_expiry_doc.status == DocumentStatus.valid

        # The output_data must report at least one expired item.
        output_data = result["output_data"]
        assert output_data["expired"] >= 1

        # The expired document should appear in the items list.
        items = output_data["items"]
        expired_items = [i for i in items if i["urgency"] == "expired"]
        assert len(expired_items) >= 1

        # The expired item must reference the correct document type.
        assert any("Medical Card" in i["field"] for i in expired_items)

        # The expired items should include days_until field.
        assert all("days_until" in i for i in expired_items)
