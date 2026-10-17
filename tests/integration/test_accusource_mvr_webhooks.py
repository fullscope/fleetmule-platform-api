"""Integration tests — AccuSource MVR webhooks against what AccuSource sends.

Confirmed with AccuSource (2026-10-15): our account receives
``order_status_change`` (numeric ``status_id``: 5 Completed, 33 Cancelled,
39 In Progress …), ``service_status_change`` and ``final_report_ready``; not
``profile_status_change``. ``final_report_ready`` follows the profile
completing, and a profile completes when its orders are Completed **or
Cancelled** — so a final report can arrive for an MVR nobody ran. Reading
that report as a result would let the AI review clear a driver on an empty
record.
"""

from __future__ import annotations

import contextlib
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, DriverStatus
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

_URL = "/api/v1/webhooks/accusource"
_PID = "8200001"
_PDF = b"%PDF-1.4\nfake mvr report"


@pytest_asyncio.fixture
async def carrier(db: AsyncSession) -> Client:
    carrier = Client(
        name="AccuSource MVR Carrier",
        usdot_number="9990073",
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _candidate(
    db: AsyncSession, carrier: Client, *, mvr_status: str = "pending"
) -> Driver:
    driver = Driver(
        client_id=carrier.id,
        first_name="Morgan",
        last_name="Mvr",
        email=f"morgan.{mvr_status}@accusource.test",
        mvr_order_id=_PID,
        mvr_provider="accusource",
        mvr_status=mvr_status,
        status=DriverStatus.background_check,
    )
    await driver.save(db)
    return driver


def _accusource(*order_statuses: str) -> MagicMock:
    client = MagicMock()
    client.get_service_ids = AsyncMock(return_value={})
    client.get_profile = AsyncMock(
        return_value={
            "payload": {
                "id": int(_PID),
                "statusId": "completed",
                "orders": [
                    {"id": 1 + i, "statusId": s, "serviceTypeAlias": "mvrs"}
                    for i, s in enumerate(order_statuses)
                ],
            },
            "status": "ok",
        }
    )
    client.download_report_url = AsyncMock(return_value=_PDF)
    client.get_report_pdf = AsyncMock(return_value=_PDF)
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

    ai_review = MagicMock()
    attach = AsyncMock(return_value=("s3-key", 66))
    notice = AsyncMock()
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
            "src.workers.tasks.screening_ai_review.run_screening_ai_review", ai_review
        ),
        patch(
            "fleetmule_core.services.notification_service.notify_client_users_rbac",
            notice,
        ),
    ):
        yield {"ai_review": ai_review, "attach": attach, "notice": notice}


@pytest.mark.parametrize("event", ["final_report_ready", "profile_complete"])
@pytest.mark.asyncio
async def test_a_final_report_for_a_cancelled_mvr_is_not_a_result(
    client: AsyncClient, db: AsyncSession, carrier: Client, event: str
):
    driver = await _candidate(db, carrier)

    with _patched(db, _accusource("cancelled")) as mocks:
        resp = await client.post(
            _URL,
            json={
                "type": event,
                "payload": {
                    "profile_id": int(_PID),
                    "final_report_url": "https://example.com/final.pdf",
                    "client_id": str(driver.id),
                },
            },
        )

    assert resp.status_code == 200
    await db.refresh(driver)
    assert driver.mvr_status == "cancelled"
    assert driver.mvr_result is None
    assert driver.mvr_report_document_id is None
    mocks["ai_review"].delay.assert_not_called()
    mocks["attach"].assert_not_awaited()
    mocks["notice"].assert_awaited_once()
    assert mocks["notice"].await_args.kwargs["title"] == "MVR Cancelled"


@pytest.mark.asyncio
async def test_a_final_report_after_service_completed_still_checks_the_orders(
    client: AsyncClient, db: AsyncSession, carrier: Client
):
    """service_status_change "Completed" moved it to report_ready first."""
    driver = await _candidate(db, carrier, mvr_status="report_ready")

    with _patched(db, _accusource("cancelled")) as mocks:
        await client.post(
            _URL,
            json={
                "type": "final_report_ready",
                "payload": {"profile_id": int(_PID), "client_id": str(driver.id)},
            },
        )

    await db.refresh(driver)
    assert driver.mvr_status == "cancelled"
    mocks["ai_review"].delay.assert_not_called()


@pytest.mark.asyncio
async def test_a_final_report_for_a_completed_mvr_is_reviewed(
    client: AsyncClient, db: AsyncSession, carrier: Client
):
    driver = await _candidate(db, carrier)

    with _patched(db, _accusource("completed")) as mocks:
        await client.post(
            _URL,
            json={
                "type": "final_report_ready",
                "payload": {
                    "profile_id": int(_PID),
                    "final_report_url": "https://example.com/final.pdf",
                    "client_id": str(driver.id),
                },
            },
        )

    await db.refresh(driver)
    assert driver.mvr_status == "report_ready"
    assert driver.mvr_report_document_id == 66
    mocks["ai_review"].delay.assert_called_once()
    mocks["notice"].assert_not_awaited()


@pytest.mark.asyncio
async def test_a_final_report_when_the_profile_cannot_be_read_is_reviewed(
    client: AsyncClient, db: AsyncSession, carrier: Client
):
    """No verdict either way: the report exists, so it is read as before."""
    driver = await _candidate(db, carrier)
    accusource = _accusource()
    accusource.get_profile = AsyncMock(side_effect=RuntimeError("timeout"))

    with _patched(db, accusource) as mocks:
        await client.post(
            _URL,
            json={
                "type": "final_report_ready",
                "payload": {"profile_id": int(_PID), "client_id": str(driver.id)},
            },
        )

    await db.refresh(driver)
    assert driver.mvr_status == "report_ready"
    mocks["ai_review"].delay.assert_called_once()


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"status": "In Progress", "status_id": 39}, "pending"),
        ({"status": "On Hold", "status_id": 66}, "pending"),
        ({"status": "Cancelled", "status_id": 33}, "cancelled"),
        ({"status": "Completed", "status_id": 5}, "report_ready"),
        # The id alone is enough; AccuSource's text is not always there.
        ({"status_id": 33}, "cancelled"),
    ],
)
@pytest.mark.asyncio
async def test_order_status_change_moves_the_mvr(
    client: AsyncClient,
    db: AsyncSession,
    carrier: Client,
    payload: dict,
    expected: str,
):
    driver = await _candidate(db, carrier)

    with _patched(db, _accusource()):
        await client.post(
            _URL,
            json={
                "type": "order_status_change",
                "payload": {
                    "profile_id": int(_PID),
                    "order_id": 1,
                    "client_id": str(driver.id),
                    **payload,
                },
            },
        )

    await db.refresh(driver)
    assert driver.mvr_status == expected


async def _refresh(client: AsyncClient, db: AsyncSession, accusource: MagicMock):
    """POST refresh-mvr as a carrier owner, AccuSource mocked."""
    from fleetmule_core.models.user import User
    from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner

    from src.core.security import create_access_token

    owner = User(email="mvr-owner@accusource.test", first_name="O", last_name="W")
    await owner.save(db)
    carrier = Client(
        name="AccuSource MVR Refresh Carrier",
        usdot_number="9990074",
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
    driver = await _candidate(db, carrier)
    with patch(
        "fleetmule_core.integrations.accusource.build_accusource_client",
        new_callable=AsyncMock,
        return_value=accusource,
    ):
        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/refresh-mvr",
            headers={
                "Authorization": f"Bearer {create_access_token(owner.id, token_version=0)}"
            },
        )
    assert resp.status_code == 200, resp.text
    await db.refresh(driver)
    return driver


@pytest.mark.asyncio
async def test_refresh_reads_a_cancelled_mvr_order_not_the_profile(
    client: AsyncClient, db: AsyncSession
):
    """The profile says "completed"; its only MVR order was cancelled."""
    accusource = _accusource("cancelled")

    driver = await _refresh(client, db, accusource)

    assert driver.mvr_status == "cancelled"
    assert driver.mvr_report_document_id is None
    accusource.get_report_pdf.assert_not_awaited()


@pytest.mark.asyncio
async def test_refresh_of_a_completed_mvr_is_report_ready(
    client: AsyncClient, db: AsyncSession
):
    with patch(
        "fleetmule_core.services.screening_report_service.attach_screening_report",
        new_callable=AsyncMock,
        return_value=("k", 67),
    ):
        driver = await _refresh(client, db, _accusource("completed"))

    assert driver.mvr_status == "report_ready"
    assert driver.mvr_report_document_id == 67


@pytest.mark.asyncio
async def test_a_cancellation_that_comes_first_is_announced_once(
    client: AsyncClient, db: AsyncSession, carrier: Client
):
    """order_status_change 33, then final_report_ready: one notice, not none."""
    driver = await _candidate(db, carrier)

    with _patched(db, _accusource("cancelled")) as mocks:
        await client.post(
            _URL,
            json={
                "type": "order_status_change",
                "payload": {
                    "profile_id": int(_PID),
                    "order_id": 1,
                    "status": "Cancelled",
                    "status_id": 33,
                    "client_id": str(driver.id),
                },
            },
        )
        await client.post(
            _URL,
            json={
                "type": "final_report_ready",
                "payload": {"profile_id": int(_PID), "client_id": str(driver.id)},
            },
        )

    await db.refresh(driver)
    assert driver.mvr_status == "cancelled"
    mocks["notice"].assert_awaited_once()
    mocks["ai_review"].delay.assert_not_called()


@pytest.mark.parametrize("read", ["fails", "lists no mvr order"])
@pytest.mark.asyncio
async def test_a_cancelled_mvr_is_not_reviewed_when_the_profile_cannot_say(
    client: AsyncClient, db: AsyncSession, carrier: Client, read: str
):
    """Cancelled by order_status_change 33; the final report's read is no help."""
    driver = await _candidate(db, carrier, mvr_status="cancelled")
    accusource = _accusource()
    if read == "fails":
        accusource.get_profile = AsyncMock(side_effect=RuntimeError("timeout"))

    with _patched(db, accusource) as mocks:
        await client.post(
            _URL,
            json={
                "type": "final_report_ready",
                "payload": {"profile_id": int(_PID), "client_id": str(driver.id)},
            },
        )

    await db.refresh(driver)
    assert driver.mvr_status == "cancelled"
    assert driver.mvr_report_document_id is None
    mocks["attach"].assert_not_awaited()
    mocks["ai_review"].delay.assert_not_called()
