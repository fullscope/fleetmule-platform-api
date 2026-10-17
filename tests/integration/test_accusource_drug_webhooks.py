"""Integration tests — AccuSource drug-test webhooks end to end.

What AccuSource sends was confirmed with their team (2026-10-15):

- ``drug_report_ready`` fires once every drug order is Completed **or
  Cancelled**, with a report URL either way and nothing saying which.
- ``order_status_change`` carries a numeric ``status_id`` (5 Completed,
  33 Cancelled, 39 In Progress …) and an ``order_id``.
- ``drug_order_updates`` has no ``type`` field and spells the ids
  ``profileID`` / ``orderId`` / ``clientId``.
- The profile completes as ``profile_complete``, not the guide's
  ``profile_completed``.

AccuSource itself is a mock; the profile read returns what the test says the
drug orders are.
"""

from __future__ import annotations

import contextlib
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, DriverStatus
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

_URL = "/api/v1/webhooks/accusource"
_PID = "2127264"
_PDF = b"%PDF-1.4\nfake drug report"


@pytest_asyncio.fixture
async def carrier(db: AsyncSession) -> Client:
    carrier = Client(
        name="AccuSource Drug Carrier",
        usdot_number="9990071",
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _candidate(
    db: AsyncSession, carrier: Client, *, status: str = "scheduled", **notes
) -> Driver:
    driver = Driver(
        client_id=carrier.id,
        first_name="Pierre",
        last_name="Tester",
        email=f"pierre.{status}.{len(notes)}@accusource.test",
        drug_test_status=status,
        drug_test_notes={
            "provider": "accusource",
            "profile_id": _PID,
            "ordered_at": "2026-10-14T14:34:20+00:00",
            **notes,
        },
        status=DriverStatus.background_check,
    )
    await driver.save(db)
    return driver


def _accusource(*order_statuses: str, pdf: bytes | None = _PDF) -> MagicMock:
    """An AccuSource client whose profile read lists these drug orders."""
    client = MagicMock()
    client.get_service_ids = AsyncMock(return_value={})
    client.get_profile = AsyncMock(
        return_value={
            "payload": {
                "id": int(_PID),
                "orders": [
                    {
                        "id": 10406623 + i,
                        "statusId": status,
                        "serviceTypeAlias": "drug",
                    }
                    for i, status in enumerate(order_statuses)
                ],
            },
            "status": "ok",
        }
    )
    client.get_drug_report_pdf = AsyncMock(return_value=pdf)
    client.download_report_url = AsyncMock(return_value=pdf)
    return client


@contextlib.contextmanager
def _patched(db: AsyncSession, accusource: MagicMock):
    @contextlib.asynccontextmanager
    async def _session():
        yield db

    settings = MagicMock()
    settings.accusource.webhook_secret.get_secret_value.return_value = ""
    settings.ENV = "dev"
    settings.WEBHOOK_RATE_LIMIT = "100/minute"

    attach = AsyncMock(return_value=("s3-key", 55))
    results_notice = AsyncMock()
    cancel_notice = AsyncMock()
    with (
        patch("src.api.v1.endpoints.webhooks.get_settings", return_value=settings),
        patch("fleetmule_core.db.session.async_session_factory", _session),
        patch(
            "fleetmule_core.integrations.accusource.build_accusource_client",
            new_callable=AsyncMock,
            return_value=accusource,
        ),
        patch(
            "fleetmule_core.services.screening_report_service.attach_screening_report",
            attach,
        ),
        patch(
            "fleetmule_core.services.notification_service.notify_screening_complete",
            results_notice,
        ),
        patch(
            "fleetmule_core.services.notification_service.notify_client_users_rbac",
            cancel_notice,
        ),
    ):
        yield {"attach": attach, "results": results_notice, "cancel": cancel_notice}


def _tracking(driver: Driver) -> dict:
    return (driver.drug_test_notes or {}).get("accusource_tracking") or {}


@pytest.mark.asyncio
async def test_drug_report_ready_for_a_cancelled_order_does_not_say_results(
    client: AsyncClient, db: AsyncSession, carrier: Client
):
    """The bug: a cancelled no-show read as "results ready, review the PDF"."""
    driver = await _candidate(db, carrier)
    accusource = _accusource("cancelled")

    with _patched(db, accusource) as mocks:
        resp = await client.post(
            _URL,
            json={
                "type": "drug_report_ready",
                "payload": {
                    "profile_id": int(_PID),
                    "drug_report_url": "https://example.com/d.pdf",
                },
            },
        )

    assert resp.status_code == 200
    await db.refresh(driver)
    assert driver.drug_test_status == "scheduled"
    assert _tracking(driver)["outcome"] == "cancelled"
    mocks["results"].assert_not_awaited()
    mocks["attach"].assert_not_awaited()
    mocks["cancel"].assert_awaited_once()
    assert mocks["cancel"].await_args.kwargs["dedup_key"] == (
        f"accusource_drug_cancelled:{carrier.id}:{driver.id}:{_PID}"
    )
    activity = (
        await db.exec(
            select(CandidateActivity).where(CandidateActivity.driver_id == driver.id)
        )
    ).all()
    assert [a.type for a in activity] == ["drug_test_cancelled"]


@pytest.mark.asyncio
async def test_drug_report_ready_for_a_completed_order_is_results_ready(
    client: AsyncClient, db: AsyncSession, carrier: Client
):
    driver = await _candidate(db, carrier)
    accusource = _accusource("completed")

    with _patched(db, accusource) as mocks:
        resp = await client.post(
            _URL,
            json={
                "type": "drug_report_ready",
                "payload": {
                    "profile_id": int(_PID),
                    "drug_report_url": "https://example.com/d.pdf",
                },
            },
        )

    assert resp.status_code == 200
    await db.refresh(driver)
    assert driver.drug_test_status == "results_ready"
    assert driver.drug_test_notes["drug_report_document_id"] == 55
    assert driver.drug_test_notes["drug_report_url"] == "https://example.com/d.pdf"
    assert _tracking(driver)["outcome"] == "completed"
    mocks["results"].assert_awaited_once()
    mocks["cancel"].assert_not_awaited()


@pytest.mark.asyncio
async def test_drug_report_ready_when_the_profile_cannot_be_read_still_advances(
    client: AsyncClient, db: AsyncSession, carrier: Client
):
    """The report lists each order's status; it is what the recruiter reads."""
    driver = await _candidate(db, carrier)
    accusource = _accusource()
    accusource.get_profile = AsyncMock(side_effect=RuntimeError("timeout"))

    with _patched(db, accusource) as mocks:
        await client.post(
            _URL,
            json={"type": "drug_report_ready", "payload": {"profile_id": int(_PID)}},
        )

    await db.refresh(driver)
    assert driver.drug_test_status == "results_ready"
    assert "outcome" not in _tracking(driver)
    mocks["results"].assert_awaited_once()


@pytest.mark.asyncio
async def test_a_repeated_drug_report_ready_does_not_announce_twice(
    client: AsyncClient, db: AsyncSession, carrier: Client
):
    driver = await _candidate(
        db, carrier, status="results_ready", drug_report_document_id=55
    )

    with _patched(db, _accusource("completed")) as mocks:
        await client.post(
            _URL,
            json={
                "type": "drug_report_ready",
                "payload": {"profile_id": int(_PID), "drug_report_url": "u2"},
            },
        )

    await db.refresh(driver)
    assert driver.drug_test_status == "results_ready"
    assert driver.drug_test_notes["drug_report_url"] == "u2"
    mocks["results"].assert_not_awaited()


@pytest.mark.asyncio
async def test_order_status_change_tracks_each_order(
    client: AsyncClient, db: AsyncSession, carrier: Client
):
    driver = await _candidate(db, carrier, status="pending")

    with _patched(db, _accusource("39")):
        resp = await client.post(
            _URL,
            json={
                "type": "order_status_change",
                "payload": {
                    "profile_id": int(_PID),
                    "company_id": 7407,
                    "order_id": 10406623,
                    "first_name": "PIERRE",
                    "last_name": "RICHARDS",
                    "status": "In Progress",
                    "status_id": 39,
                    "client_id": str(driver.id),
                    "package_id": "",
                    "package_name": "",
                },
            },
        )

    assert resp.status_code == 200
    await db.refresh(driver)
    order = _tracking(driver)["orders"]["10406623"]
    assert order["state"] == "in_progress"
    assert driver.drug_test_notes["accusource_status"] == "In Progress"
    # In Progress alone says nothing about collection being under way.
    assert driver.drug_test_status == "pending"


@pytest.mark.asyncio
async def test_order_status_change_cancelled_ends_the_test(
    client: AsyncClient, db: AsyncSession, carrier: Client
):
    driver = await _candidate(db, carrier)

    with _patched(db, _accusource("cancelled")) as mocks:
        await client.post(
            _URL,
            json={
                "type": "order_status_change",
                "payload": {
                    "profile_id": int(_PID),
                    "order_id": 10406623,
                    "status": "Cancelled",
                    "status_id": 33,
                },
            },
        )

    await db.refresh(driver)
    assert driver.drug_test_status == "scheduled"
    assert _tracking(driver)["outcome"] == "cancelled"
    mocks["cancel"].assert_awaited_once()


@pytest.mark.asyncio
async def test_order_status_change_completed_waits_for_the_report(
    client: AsyncClient, db: AsyncSession, carrier: Client
):
    driver = await _candidate(db, carrier)
    accusource = _accusource("completed")

    with _patched(db, accusource) as mocks:
        await client.post(
            _URL,
            json={
                "type": "order_status_change",
                "payload": {
                    "profile_id": int(_PID),
                    "order_id": 10406623,
                    "status": "Completed",
                    "status_id": 5,
                },
            },
        )

    await db.refresh(driver)
    assert driver.drug_test_status == "scheduled"
    assert _tracking(driver)["orders"]["10406623"]["state"] == "completed"
    accusource.get_profile.assert_not_awaited()
    mocks["results"].assert_not_awaited()


@pytest.mark.asyncio
async def test_drug_order_updates_without_a_type_is_recorded(
    client: AsyncClient, db: AsyncSession, carrier: Client
):
    """It used to stop at accusource_webhook_missing_profile_id."""
    driver = await _candidate(db, carrier, status="pending")

    with _patched(db, _accusource()):
        resp = await client.post(
            _URL,
            json={
                "code": 2000,
                "status": "success",
                "message": "Service is operating normally",
                "payload": {
                    "reg_id": "REG-1",
                    "lab": "Quest Diagnostics",
                    "code": "COLL",
                    "short": "Specimen collected",
                    "long": "Specimen collected at the site",
                    "date": "2026-10-15T09:10:00Z",
                    "profileID": int(_PID),
                    "orderId": 10406623,
                    "clientId": str(driver.id),
                },
            },
        )

    assert resp.status_code == 200
    await db.refresh(driver)
    block = _tracking(driver)
    assert block["events"][-1]["title"] == "Specimen collected"
    assert block["events"][-1]["milestone"] == "collected"
    assert block["vendor"] == {"lab": "Quest Diagnostics", "reg_id": "REG-1"}
    assert driver.drug_test_status == "scheduled"


@pytest.mark.asyncio
async def test_drug_order_updates_with_another_carriers_client_id_changes_nothing(
    client: AsyncClient, db: AsyncSession, carrier: Client
):
    driver = await _candidate(db, carrier, status="pending")

    with _patched(db, _accusource()):
        await client.post(
            _URL,
            json={
                "payload": {
                    "reg_id": "REG-1",
                    "short": "Specimen collected",
                    "profileID": int(_PID),
                    "clientId": str(driver.id + 1000),
                }
            },
        )

    await db.refresh(driver)
    assert "accusource_tracking" not in driver.drug_test_notes
    assert driver.drug_test_status == "pending"


@pytest.mark.parametrize("event", ["final_report_ready", "profile_complete"])
@pytest.mark.asyncio
async def test_profile_end_finishes_a_test_whose_drug_report_ready_was_lost(
    client: AsyncClient, db: AsyncSession, carrier: Client, event: str
):
    driver = await _candidate(db, carrier)

    with _patched(db, _accusource("completed")) as mocks:
        await client.post(
            _URL,
            json={
                "type": event,
                "payload": {
                    "profile_id": int(_PID),
                    "final_report_url": "https://example.com/final.pdf",
                },
            },
        )

    await db.refresh(driver)
    assert driver.drug_test_status == "results_ready"
    mocks["results"].assert_awaited_once()


@pytest.mark.asyncio
async def test_profile_end_waits_while_the_drug_report_does_not_exist(
    client: AsyncClient, db: AsyncSession, carrier: Client
):
    driver = await _candidate(db, carrier)

    with _patched(db, _accusource("completed", pdf=None)) as mocks:
        await client.post(
            _URL,
            json={"type": "final_report_ready", "payload": {"profile_id": int(_PID)}},
        )

    await db.refresh(driver)
    assert driver.drug_test_status == "scheduled"
    mocks["results"].assert_not_awaited()


def _hidden(accusource: MagicMock) -> MagicMock:
    """A profile read that lists no drug orders: AccuSource can hide a
    cancelled order from the client (their reply, 2026-10-15)."""
    accusource.get_profile = AsyncMock(
        return_value={
            "payload": {
                "orders": [
                    {"id": 1, "statusId": "completed", "serviceTypeAlias": "clin"}
                ]
            },
            "status": "ok",
        }
    )
    return accusource


@pytest.mark.asyncio
async def test_a_hidden_order_does_not_erase_a_cancellation_already_known(
    client: AsyncClient, db: AsyncSession, carrier: Client
):
    """33 arrives, the order is hidden, then drug_report_ready: still cancelled."""
    driver = await _candidate(db, carrier)

    with _patched(db, _hidden(_accusource())) as mocks:
        await client.post(
            _URL,
            json={
                "type": "order_status_change",
                "payload": {
                    "profile_id": int(_PID),
                    "order_id": 10406623,
                    "status": "Cancelled",
                    "status_id": 33,
                },
            },
        )
        await client.post(
            _URL,
            json={
                "type": "drug_report_ready",
                "payload": {"profile_id": int(_PID), "drug_report_url": "u"},
            },
        )

    await db.refresh(driver)
    assert driver.drug_test_status == "scheduled"
    assert _tracking(driver)["outcome"] == "cancelled"
    assert _tracking(driver)["orders"]["10406623"]["state"] == "cancelled"
    mocks["results"].assert_not_awaited()
    mocks["cancel"].assert_awaited_once()
