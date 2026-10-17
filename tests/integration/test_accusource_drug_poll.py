"""Integration tests — the AccuSource drug-test poller.

Runs ``_poll_accusource_drug_orders`` against the test database (so its JSON
filter on ``drug_test_notes`` really runs) with AccuSource mocked.
"""

from __future__ import annotations

import contextlib
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from fleetmule_core.integrations.accusource import AccuSourceCredentialsError
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, DriverStatus
from sqlalchemy.ext.asyncio import AsyncSession

from src.workers.tasks import accusource_drug_poll as poll

_BUILD = "fleetmule_core.integrations.accusource.build_accusource_client"


@pytest_asyncio.fixture
async def carrier(db: AsyncSession) -> Client:
    carrier = Client(
        name="AccuSource Poll Carrier",
        usdot_number="9990072",
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _driver(
    db: AsyncSession,
    carrier: Client,
    name: str,
    *,
    status: str = "scheduled",
    notes: dict | None,
) -> Driver:
    driver = Driver(
        client_id=carrier.id,
        first_name=name,
        last_name="Poll",
        email=f"{name.lower()}@poll.test",
        drug_test_status=status,
        drug_test_notes=notes,
        status=DriverStatus.background_check,
    )
    await driver.save(db)
    return driver


def _notes(pid: str, *, ordered: timedelta, **extra) -> dict:
    return {
        "provider": "accusource",
        "profile_id": pid,
        "ordered_at": (datetime.now(UTC) - ordered).isoformat(),
        **extra,
    }


def _factory(db: AsyncSession):
    @contextlib.asynccontextmanager
    async def _session():
        yield db

    @contextlib.asynccontextmanager
    async def _outer():
        yield db, _session

    return _outer


def _accusource(status: str) -> MagicMock:
    client = MagicMock()
    client.get_profile = AsyncMock(
        return_value={
            "payload": {
                "orders": [{"id": 1, "statusId": status, "serviceTypeAlias": "drug"}]
            }
        }
    )
    client.get_drug_report_pdf = AsyncMock(return_value=b"%PDF")
    client.download_report_url = AsyncMock(return_value=None)
    return client


@pytest.mark.asyncio
async def test_reads_only_open_accusource_orders_that_are_due(
    db: AsyncSession, carrier: Client
):
    due = await _driver(
        db, carrier, "Due", notes=_notes("100", ordered=timedelta(hours=3))
    )
    await _driver(
        db, carrier, "Fresh", notes=_notes("101", ordered=timedelta(minutes=5))
    )
    await _driver(
        db,
        carrier,
        "Checked",
        notes=_notes(
            "102",
            ordered=timedelta(hours=3),
            accusource_tracking={
                "profile_id": "102",
                "orders": {},
                "events": [],
                "checked_at": (datetime.now(UTC) - timedelta(minutes=10)).isoformat(),
            },
        ),
    )
    await _driver(
        db,
        carrier,
        "Ancient",
        notes=_notes("103", ordered=timedelta(days=60)),
    )
    await _driver(
        db,
        carrier,
        "Done",
        status="results_ready",
        notes=_notes("104", ordered=timedelta(hours=3)),
    )
    await _driver(
        db,
        carrier,
        "Medstop",
        notes={"provider": "medstop", "medstop_request_id": "X"},
    )
    await _driver(db, carrier, "Untouched", status="pending", notes=None)
    accusource = _accusource("completed")

    with (
        patch.object(poll, "get_async_db_with_factory", _factory(db)),
        patch(_BUILD, new_callable=AsyncMock, return_value=accusource) as build,
        patch(
            "fleetmule_core.services.screening_report_service.attach_screening_report",
            new_callable=AsyncMock,
            return_value=("k", 9),
        ),
        patch(
            "fleetmule_core.services.notification_service.notify_screening_complete",
            new_callable=AsyncMock,
        ) as notice,
    ):
        await poll._poll_accusource_drug_orders()

    accusource.get_profile.assert_awaited_once_with("100")
    build.assert_awaited_once()
    notice.assert_awaited_once()
    await db.refresh(due)
    assert due.drug_test_status == "results_ready"
    assert due.drug_test_notes["drug_report_document_id"] == 9


@pytest.mark.asyncio
async def test_an_open_order_is_stamped_as_checked(db: AsyncSession, carrier: Client):
    driver = await _driver(
        db, carrier, "Open", notes=_notes("200", ordered=timedelta(hours=3))
    )

    with (
        patch.object(poll, "get_async_db_with_factory", _factory(db)),
        patch(_BUILD, new_callable=AsyncMock, return_value=_accusource("39")),
    ):
        await poll._poll_accusource_drug_orders()

    await db.refresh(driver)
    block = driver.drug_test_notes["accusource_tracking"]
    assert block["orders"]["1"]["state"] == "in_progress"
    assert block["checked_at"]
    assert driver.drug_test_status == "scheduled"
    # Just checked: not due again this hour.
    assert not poll.is_due(driver.drug_test_notes, datetime.now(UTC))


@pytest.mark.asyncio
async def test_a_carrier_without_credentials_is_skipped(
    db: AsyncSession, carrier: Client
):
    driver = await _driver(
        db, carrier, "NoCreds", notes=_notes("300", ordered=timedelta(hours=3))
    )

    with (
        patch.object(poll, "get_async_db_with_factory", _factory(db)),
        patch(
            _BUILD,
            new_callable=AsyncMock,
            side_effect=AccuSourceCredentialsError("none"),
        ),
    ):
        await poll._poll_accusource_drug_orders()

    await db.refresh(driver)
    assert "accusource_tracking" not in driver.drug_test_notes


def test_is_scheduled_on_the_default_queue():
    from src.workers.celery_app import AGENT_TASK_GLOBS, app

    entry = app.conf.beat_schedule["poll-accusource-drug-orders"]
    assert entry["task"] == poll.poll_accusource_drug_orders.name
    assert "src.workers.tasks.accusource_drug_poll" in app.conf.include
    assert not any(
        glob.rstrip("*").rstrip(".") in poll.poll_accusource_drug_orders.name
        for glob in AGENT_TASK_GLOBS
    )


class TestIsDue:
    now = datetime(2026, 10, 15, 12, 0, tzinfo=UTC)

    def _notes(self, ordered: timedelta, **block) -> dict:
        notes = {
            "provider": "accusource",
            "profile_id": "1",
            "ordered_at": (self.now - ordered).isoformat(),
        }
        if block:
            notes["accusource_tracking"] = {
                "profile_id": "1",
                "orders": {},
                "events": [],
                **block,
            }
        return notes

    def test_waits_for_the_webhooks_first(self):
        assert not poll.is_due(self._notes(timedelta(minutes=10)), self.now)

    def test_due_once_settled(self):
        assert poll.is_due(self._notes(timedelta(hours=1)), self.now)

    def test_hourly_after_that(self):
        recently = (self.now - timedelta(minutes=20)).isoformat()
        earlier = (self.now - timedelta(minutes=70)).isoformat()
        assert not poll.is_due(
            self._notes(timedelta(hours=5), checked_at=recently), self.now
        )
        assert poll.is_due(
            self._notes(timedelta(hours=5), checked_at=earlier), self.now
        )

    def test_a_finished_order_is_not_read(self):
        assert not poll.is_due(
            self._notes(timedelta(hours=5), outcome="cancelled"), self.now
        )

    def test_an_order_past_six_weeks_is_left_to_a_person(self):
        assert not poll.is_due(self._notes(timedelta(days=43)), self.now)

    def test_no_order_time_is_not_read(self):
        assert not poll.is_due({"provider": "accusource", "profile_id": "1"}, self.now)
