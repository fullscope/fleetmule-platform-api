"""Integration tests for public webhook endpoints.

Covers:
  POST /api/v1/webhooks/checkr        — Checkr background check and MVR completions
  POST /api/v1/webhooks/tazworks      — TazWorks Advanced API event-notification webhooks
  POST /api/v1/webhooks/resend        — Resend email event receipt
  POST /api/v1/webhooks/agentphone/sms — AgentPhone inbound SMS

All four endpoints are unauthenticated public POST endpoints (no bearer token
required). External service calls (notify_screening_complete, MVR PDF fetch,
S3) are mocked to keep tests isolated and fast.

TazWorks webhook notes:
  The endpoint returns 200 immediately and does all processing in a
  BackgroundTask.  Tests must mock ``fleetmule_core.db.session.async_session_factory``
  (used by the background task) to yield the test DB session so assertions on
  driver state can be verified without a real PostgreSQL connection.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import json
import time
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, DriverStatus
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

# ---------------------------------------------------------------------------
# URL constants
# ---------------------------------------------------------------------------

_CHECKR_URL = "/api/v1/webhooks/checkr"
_TAZWORKS_URL = "/api/v1/webhooks/tazworks"
_RESEND_URL = "/api/v1/webhooks/resend"
_AGENTPHONE_SMS_URL = "/api/v1/webhooks/agentphone/sms"

_FAKE_PDF = b"%PDF-1.4\nfake pdf bytes"

# TazWorks Advanced API webhook helpers
# -----------------------------------------------------------------------
# The webhook payload is an event *notification* only — it does not carry
# the order status.  The background task calls get_order_status() to fetch
# the real status from TazWorks.
#
# resourcePath format:
#   order.completed / order.canceled:
#       /clients/{clientGuid}/orders/{orderGuid}
#   order.search.completed:
#       /clients/{clientGuid}/orders/{orderGuid}/searches/{searchGuid}

_TW_CLIENT_GUID = "a68f2ea1-d7ce-46ff-8919-c3839b007a43"
_TW_ORDER_GUID = "5da87ec6-bb3b-4ab1-b0c7-b1112822a80c"
_TW_SEARCH_GUID = "3ebb89c2-391c-406b-a529-fc2841e2cfa2"


def _tw_payload(
    event: str = "order.completed",
    order_guid: str = _TW_ORDER_GUID,
    client_guid: str = _TW_CLIENT_GUID,
    timestamp: int = 1580153480,
) -> dict:
    """Build a minimal TazWorks Advanced API event-notification payload."""
    if event == "order.search.completed":
        resource_path = (
            f"/clients/{client_guid}/orders/{order_guid}/searches/{_TW_SEARCH_GUID}"
        )
        resource_guid = _TW_SEARCH_GUID
    else:
        resource_path = f"/clients/{client_guid}/orders/{order_guid}"
        resource_guid = order_guid
    return {
        "version": 1,
        "resourceGuid": resource_guid,
        "event": event,
        "resourcePath": resource_path,
        "timestamp": timestamp,
        "baseClientGuid": client_guid,
        "instanceGuid": "ed583a4c-50a9-419f-9c89-f4c7e04a5cb6",
    }


def _make_tw_session_factory(db):
    """Return a mock async_session_factory context manager that yields *db*.

    This lets background tasks use the test DB session instead of opening a
    real PostgreSQL connection.
    """

    @contextlib.asynccontextmanager
    async def _factory():
        yield db

    return _factory


_SCREENING_AUTO_ADVANCE_SETTINGS = {
    "hiring_pipeline": {
        "steps": [{"id": "mvr", "enabled": True, "position": 0}],
        "enforce_order": False,
        "auto_advance": {"enabled": True},
    }
}


async def _enable_mvr_auto_advance(db: AsyncSession, carrier: Client) -> None:
    carrier.settings = dict(_SCREENING_AUTO_ADVANCE_SETTINGS)
    await carrier.save(db)


async def _post_tw_order_completed(
    client: AsyncClient,
    db: AsyncSession,
    *,
    timestamp: int | None = None,
) -> None:
    """POST order.completed and run the background task against *db*."""
    mock_mvr = MagicMock()
    mock_mvr.get_order_status = AsyncMock(
        return_value={
            "orderDetail": {
                "status": "complete",
                "reportUrl": "https://tazworks.example/report/ord",
            }
        }
    )
    mock_mvr.get_order_report_pdf = AsyncMock(return_value=_FAKE_PDF)
    mock_s3 = MagicMock()
    mock_s3.upload_file = MagicMock(return_value=True)

    payload = _tw_payload("order.completed", _TW_ORDER_GUID)
    if timestamp is not None:
        payload = _tw_payload("order.completed", _TW_ORDER_GUID, timestamp=timestamp)

    with (
        patch(
            "fleetmule_core.db.session.async_session_factory",
            _make_tw_session_factory(db),
        ),
        patch(
            "fleetmule_core.services.mvr_service.get_mvr_service",
            return_value=mock_mvr,
        ),
        patch(
            "fleetmule_core.integrations.s3.get_s3_service",
            return_value=mock_s3,
        ),
        patch(
            "fleetmule_core.services.notification_service.notify_screening_complete",
            new_callable=AsyncMock,
        ),
    ):
        resp = await client.post(_TAZWORKS_URL, json=payload)
    assert resp.status_code == 200


async def _mvr_auto_advance_activities(
    db: AsyncSession, driver_id: int
) -> list[CandidateActivity]:
    result = await db.execute(
        select(CandidateActivity).where(
            CandidateActivity.driver_id == driver_id,
            CandidateActivity.type == "stage_change",
        )
    )
    return [
        a
        for a in result.scalars().all()
        if (a.metadata_ or {}).get("auto") is True
        and (a.metadata_ or {}).get("trigger_step") == "mvr"
    ]


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def test_carrier(db: AsyncSession) -> Client:
    """Create a test carrier (Client) for webhook tests."""
    carrier = Client(
        name="Webhook Test Carrier",
        usdot_number="9990001",
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


@pytest_asyncio.fixture
async def test_driver(db: AsyncSession, test_carrier: Client) -> Driver:
    """Create a test driver with Checkr report ID and TazWorks MVR order ID set."""
    driver = Driver(
        client_id=test_carrier.id,
        first_name="John",
        last_name="Doe",
        email="john.doe@webhooktest.com",
        checkr_report_id="rpt_test123",
        mvr_order_id=_TW_ORDER_GUID,
        status=DriverStatus.background_check,
    )
    await driver.save(db)
    return driver


# ---------------------------------------------------------------------------
# TestCheckrWebhook
# ---------------------------------------------------------------------------


class TestCheckrWebhook:
    """POST /api/v1/webhooks/checkr"""

    @pytest.mark.asyncio
    async def test_report_completed_clear_updates_background_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """report.completed with result='clear' updates driver background status."""
        payload = {
            "type": "report.completed",
            "data": {
                "object": {
                    "id": "rpt_test123",
                    "result": "clear",
                }
            },
        }

        with patch(
            "fleetmule_core.services.notification_service.notify_screening_complete",
            new_callable=AsyncMock,
        ):
            resp = await client.post(_CHECKR_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

        await db.refresh(test_driver)
        assert test_driver.checkr_background_status == "clear"
        assert test_driver.checkr_background_result == "clear"

    @pytest.mark.asyncio
    async def test_report_completed_consider_updates_background_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """report.completed with result='consider' updates driver background status."""
        payload = {
            "type": "report.completed",
            "data": {
                "object": {
                    "id": "rpt_test123",
                    "result": "consider",
                }
            },
        }

        with patch(
            "fleetmule_core.services.notification_service.notify_screening_complete",
            new_callable=AsyncMock,
        ):
            resp = await client.post(_CHECKR_URL, json=payload)

        assert resp.status_code == 200

        await db.refresh(test_driver)
        assert test_driver.checkr_background_status == "consider"
        assert test_driver.checkr_background_result == "consider"

    @pytest.mark.asyncio
    async def test_mvr_completed_updates_mvr_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """motor_vehicle_report.completed updates driver MVR status fields."""
        payload = {
            "type": "motor_vehicle_report.completed",
            "data": {
                "object": {
                    "report_id": "rpt_test123",
                    "result": "clear",
                }
            },
        }

        with patch(
            "fleetmule_core.services.notification_service.notify_screening_complete",
            new_callable=AsyncMock,
        ):
            resp = await client.post(_CHECKR_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

        await db.refresh(test_driver)
        assert test_driver.checkr_mvr_status == "clear"
        assert test_driver.checkr_mvr_result == "clear"

    @pytest.mark.asyncio
    async def test_unknown_report_id_returns_200_idempotent(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """report.completed with an unknown report ID returns 200 (idempotent no-op)."""
        payload = {
            "type": "report.completed",
            "data": {
                "object": {
                    "id": "rpt_does_not_exist",
                    "result": "clear",
                }
            },
        }

        resp = await client.post(_CHECKR_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_missing_report_id_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """report.completed with no id in the object returns 200 early without error."""
        payload = {
            "type": "report.completed",
            "data": {
                "object": {
                    "result": "clear",
                    # no "id" field
                }
            },
        }

        resp = await client.post(_CHECKR_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_unknown_event_type_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Unhandled event types are silently ignored and return 200."""
        payload = {
            "type": "candidate.created",
            "data": {"object": {"id": "cand_xyz"}},
        }

        resp = await client.post(_CHECKR_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_notify_screening_complete_called_on_report_completed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """report.completed triggers notify_screening_complete with correct args."""
        payload = {
            "type": "report.completed",
            "data": {
                "object": {
                    "id": "rpt_test123",
                    "result": "clear",
                }
            },
        }

        mock_notify = AsyncMock()
        with patch(
            "fleetmule_core.services.notification_service.notify_screening_complete",
            mock_notify,
        ):
            resp = await client.post(_CHECKR_URL, json=payload)

        assert resp.status_code == 200
        mock_notify.assert_awaited_once()
        call_kwargs = mock_notify.call_args.kwargs
        assert call_kwargs["screening_type"] == "Background Check"
        assert call_kwargs["passed"] is True

    @pytest.mark.asyncio
    async def test_mvr_completed_missing_report_id_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """motor_vehicle_report.completed with no report_id returns 200 early."""
        payload = {
            "type": "motor_vehicle_report.completed",
            "data": {
                "object": {
                    "result": "clear",
                    # no "report_id" field
                }
            },
        }

        resp = await client.post(_CHECKR_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}


# ---------------------------------------------------------------------------
# TestCheckrWebhookSignature — HMAC-SHA256 validation
# ---------------------------------------------------------------------------


def _make_checkr_sig(body: bytes, secret: str) -> str:
    """Compute the ``sha256=<hex>`` signature Checkr would send."""
    digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


class TestCheckrWebhookSignature:
    """HMAC-SHA256 signature validation on POST /api/v1/webhooks/checkr."""

    _SECRET = "test_checkr_webhook_secret"

    @pytest.mark.asyncio
    async def test_valid_signature_accepted(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A request with a correct HMAC-SHA256 signature returns 200."""
        payload = {"type": "candidate.created", "data": {"object": {}}}
        body = json.dumps(payload).encode()
        sig = _make_checkr_sig(body, self._SECRET)

        mock_settings = MagicMock()
        mock_settings.CHECKR_WEBHOOK_SECRET.get_secret_value.return_value = self._SECRET

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _CHECKR_URL,
                content=body,
                headers={"Content-Type": "application/json", "X-Checkr-Signature": sig},
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_invalid_signature_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A request with a wrong HMAC signature is rejected with 401."""
        payload = {"type": "candidate.created", "data": {"object": {}}}
        body = json.dumps(payload).encode()

        mock_settings = MagicMock()
        mock_settings.CHECKR_WEBHOOK_SECRET.get_secret_value.return_value = self._SECRET

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _CHECKR_URL,
                content=body,
                headers={
                    "Content-Type": "application/json",
                    "X-Checkr-Signature": "sha256=deadbeef",
                },
            )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_missing_signature_header_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A request with no signature header is rejected with 401 when secret is set."""
        payload = {"type": "candidate.created", "data": {"object": {}}}
        body = json.dumps(payload).encode()

        mock_settings = MagicMock()
        mock_settings.CHECKR_WEBHOOK_SECRET.get_secret_value.return_value = self._SECRET

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _CHECKR_URL,
                content=body,
                headers={"Content-Type": "application/json"},
                # No X-Checkr-Signature header
            )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_no_secret_configured_skips_validation(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """When CHECKR_WEBHOOK_SECRET is empty, validation is skipped and 200 returned."""
        payload = {"type": "candidate.created", "data": {"object": {}}}
        body = json.dumps(payload).encode()

        mock_settings = MagicMock()
        mock_settings.CHECKR_WEBHOOK_SECRET.get_secret_value.return_value = ""

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            # No signature header at all — should still pass because secret is empty
            resp = await client.post(
                _CHECKR_URL,
                content=body,
                headers={"Content-Type": "application/json"},
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_bare_valid_hex_without_sha256_prefix_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A valid HMAC hex digest without the sha256= prefix is rejected.

        Even if the raw hex value matches, the mandatory ``sha256=`` prefix
        must be present to prevent accidental bypass.
        """
        payload = {"type": "candidate.created", "data": {"object": {}}}
        body = json.dumps(payload).encode()
        # Compute the correct HMAC hex — but send it WITHOUT the sha256= prefix
        bare_hex = hmac.new(self._SECRET.encode(), body, hashlib.sha256).hexdigest()

        mock_settings = MagicMock()
        mock_settings.CHECKR_WEBHOOK_SECRET.get_secret_value.return_value = self._SECRET

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _CHECKR_URL,
                content=body,
                headers={
                    "Content-Type": "application/json",
                    "X-Checkr-Signature": bare_hex,
                },
            )

        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# TestTazworksWebhook
# ---------------------------------------------------------------------------


class TestTazworksWebhook:
    """POST /api/v1/webhooks/tazworks — real TazWorks Advanced API payload format.

    The webhook payload is an event notification only; the handler returns 200
    immediately and processes the order in a BackgroundTask.  Tests mock:
      - ``fleetmule_core.db.session.async_session_factory`` → yields the test DB session
      - ``fleetmule_core.services.mvr_service.get_mvr_service`` → mock MVR service
      - ``fleetmule_core.services.notification_service.notify_screening_complete``
    """

    @pytest.mark.asyncio
    async def test_order_completed_sets_mvr_status_clear(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """order.completed event triggers background task; driver gets mvr_status='clear'."""
        mock_mvr = MagicMock()
        mock_mvr.get_order_status = AsyncMock(
            return_value={
                "orderDetail": {
                    "status": "complete",
                    "reportUrl": "https://tazworks.example/report/ord",
                }
            }
        )
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=_FAKE_PDF)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _make_tw_session_factory(db),
            ),
            patch(
                "fleetmule_core.services.mvr_service.get_mvr_service",
                return_value=mock_mvr,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                _TAZWORKS_URL,
                json=_tw_payload("order.completed", _TW_ORDER_GUID),
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

        await db.refresh(test_driver)
        assert test_driver.mvr_status == "clear"
        assert test_driver.mvr_result == "pass"
        assert test_driver.mvr_completed_at is not None

    @pytest.mark.asyncio
    async def test_order_completed_internal_error_sets_mvr_status_error(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """order.completed with TazWorks status 'internal-error' sets mvr_status='error'."""
        mock_mvr = MagicMock()
        mock_mvr.get_order_status = AsyncMock(
            return_value={"orderDetail": {"status": "internal-error"}}
        )
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=None)

        with (
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _make_tw_session_factory(db),
            ),
            patch(
                "fleetmule_core.services.mvr_service.get_mvr_service",
                return_value=mock_mvr,
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                _TAZWORKS_URL,
                json=_tw_payload("order.completed", _TW_ORDER_GUID),
            )

        assert resp.status_code == 200

        await db.refresh(test_driver)
        assert test_driver.mvr_status == "error"

    @pytest.mark.asyncio
    async def test_order_canceled_sets_mvr_status_cancelled(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """order.canceled event → driver gets mvr_status='cancelled'."""
        mock_mvr = MagicMock()
        mock_mvr.get_order_status = AsyncMock(
            return_value={"orderDetail": {"status": "canceled"}}
        )
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=None)

        with (
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _make_tw_session_factory(db),
            ),
            patch(
                "fleetmule_core.services.mvr_service.get_mvr_service",
                return_value=mock_mvr,
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                _TAZWORKS_URL,
                json=_tw_payload("order.canceled", _TW_ORDER_GUID),
            )

        assert resp.status_code == 200

        await db.refresh(test_driver)
        assert test_driver.mvr_status == "cancelled"

    @pytest.mark.asyncio
    async def test_order_search_completed_ignored_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """order.search.completed is logged and acknowledged — no DB changes."""
        resp = await client.post(
            _TAZWORKS_URL,
            json=_tw_payload("order.search.completed", _TW_ORDER_GUID),
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

        # Driver state must be unchanged — background task was NOT dispatched
        await db.refresh(test_driver)
        assert test_driver.mvr_status is None

    @pytest.mark.asyncio
    async def test_unknown_event_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Unknown event type → 200, no processing."""
        resp = await client.post(
            _TAZWORKS_URL,
            json=_tw_payload("applicant.created", _TW_ORDER_GUID),
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_missing_resource_path_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """order.completed with no recognizable resourcePath → early 200, no task."""
        payload = {
            "version": 1,
            "event": "order.completed",
            "resourceGuid": _TW_ORDER_GUID,
            "resourcePath": "/clients/abc/WRONG_SEGMENT/xyz",
            "timestamp": 1580153480,
        }
        resp = await client.post(_TAZWORKS_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_unknown_order_guid_no_driver_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Background task finds no driver for order GUID → no-op, 200."""
        unknown_guid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        mock_mvr = MagicMock()
        mock_mvr.get_order_status = AsyncMock(
            return_value={"orderDetail": {"status": "complete"}}
        )

        with (
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _make_tw_session_factory(db),
            ),
            patch(
                "fleetmule_core.services.mvr_service.get_mvr_service",
                return_value=mock_mvr,
            ),
        ):
            resp = await client.post(
                _TAZWORKS_URL,
                json=_tw_payload("order.completed", unknown_guid),
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_order_completed_report_url_stored(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """get_order_status reportUrl is stored on the driver."""
        expected_url = "https://tazworks.example/report/stored-url-test"

        mock_mvr = MagicMock()
        mock_mvr.get_order_status = AsyncMock(
            return_value={
                "orderDetail": {
                    "status": "complete",
                    "reportUrl": expected_url,
                }
            }
        )
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=None)

        with (
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _make_tw_session_factory(db),
            ),
            patch(
                "fleetmule_core.services.mvr_service.get_mvr_service",
                return_value=mock_mvr,
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                _TAZWORKS_URL,
                json=_tw_payload("order.completed", _TW_ORDER_GUID),
            )

        assert resp.status_code == 200

        await db.refresh(test_driver)
        assert test_driver.mvr_report_url == expected_url

    @pytest.mark.asyncio
    async def test_stale_duplicate_event_skipped(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """A duplicate event with an older timestamp than mvr_completed_at is skipped."""
        from datetime import UTC, datetime

        # Pre-mark the driver as already completed
        test_driver.mvr_completed_at = datetime(2020, 2, 1, 0, 0, 0, tzinfo=UTC)
        test_driver.mvr_status = "clear"
        await test_driver.save(db)

        mock_mvr = MagicMock()
        mock_mvr.get_order_status = AsyncMock(
            return_value={"orderDetail": {"status": "complete"}}
        )

        # Stale timestamp: before mvr_completed_at (which is 2020-02-01)
        stale_ts = 1580000000  # 2020-01-26 — older than the existing completed_at

        with (
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _make_tw_session_factory(db),
            ),
            patch(
                "fleetmule_core.services.mvr_service.get_mvr_service",
                return_value=mock_mvr,
            ),
        ):
            resp = await client.post(
                _TAZWORKS_URL,
                json=_tw_payload("order.completed", _TW_ORDER_GUID, timestamp=stale_ts),
            )

        assert resp.status_code == 200
        # get_order_status must NOT have been called (event was skipped)
        mock_mvr.get_order_status.assert_not_called()

    @pytest.mark.asyncio
    async def test_order_completed_auto_advances_fresh_pending_mvr(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
        test_driver: Driver,
    ):
        """First completion of an in-flight MVR still auto-advances Screening."""
        await _enable_mvr_auto_advance(db, test_carrier)
        test_driver.status = DriverStatus.screening
        test_driver.mvr_status = "pending"
        test_driver.mvr_ordered_at = datetime.now(UTC) - timedelta(hours=2)
        test_driver.mvr_completed_at = None
        await test_driver.save(db)

        await _post_tw_order_completed(client, db)

        await db.refresh(test_driver)
        assert test_driver.mvr_status == "clear"
        assert test_driver.status == DriverStatus.background_check
        assert await _mvr_auto_advance_activities(db, test_driver.id)

    @pytest.mark.asyncio
    async def test_order_completed_does_not_auto_advance_after_manual_completion(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
        test_driver: Driver,
    ):
        """The Samba case: MVR resolved by hand, then a delayed callback lands.

        The report must still be ingested; only the stage move is suppressed.
        """
        await _enable_mvr_auto_advance(db, test_carrier)
        test_driver.status = DriverStatus.screening
        test_driver.mvr_status = "pending"
        test_driver.mvr_ordered_at = datetime(2026, 6, 11, 18, 37, tzinfo=UTC)
        test_driver.mvr_completed_at = None
        await test_driver.save(db)

        await CandidateActivity(
            driver_id=test_driver.id,
            type="step_manually_completed",
            description="Step <b>mvr</b> manually marked as complete",
            metadata_={"step": "mvr", "notes": "Ran in Samba"},
            actor_id="46",
        ).save(db)

        event_ts = int(datetime(2026, 8, 28, 12, 0, tzinfo=UTC).timestamp())
        await _post_tw_order_completed(client, db, timestamp=event_ts)

        await db.refresh(test_driver)
        # Result still ingested…
        assert test_driver.mvr_status == "clear"
        assert test_driver.mvr_completed_at is not None
        assert test_driver.mvr_report_document_id is not None
        # …but the candidate is not moved.
        assert test_driver.status == DriverStatus.screening
        assert await _mvr_auto_advance_activities(db, test_driver.id) == []

    @pytest.mark.asyncio
    async def test_order_completed_does_not_auto_advance_after_manual_stage_change(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
        test_driver: Driver,
    ):
        """Recruiter already moved the candidate after this order was placed."""
        await _enable_mvr_auto_advance(db, test_carrier)
        ordered_at = datetime.now(UTC) - timedelta(hours=2)
        test_driver.status = DriverStatus.screening
        test_driver.mvr_status = "pending"
        test_driver.mvr_ordered_at = ordered_at
        test_driver.mvr_completed_at = None
        await test_driver.save(db)

        activity = CandidateActivity(
            driver_id=test_driver.id,
            type="stage_change",
            description="Stage changed from Screening to Compliance Review",
            metadata_={
                "old_stage": "screening",
                "new_stage": "background_check",
            },
            actor_id="46",
        )
        await activity.save(db)

        await _post_tw_order_completed(client, db)

        await db.refresh(test_driver)
        assert test_driver.mvr_status == "clear"
        assert test_driver.mvr_completed_at is not None
        assert test_driver.mvr_report_document_id is not None
        assert test_driver.status == DriverStatus.screening
        assert await _mvr_auto_advance_activities(db, test_driver.id) == []


# ---------------------------------------------------------------------------
# TestTazWorksWebhookSecret — shared-secret validation
# ---------------------------------------------------------------------------


class TestTazWorksWebhookSecret:
    """Shared-secret validation for TazWorks Advanced API webhook."""

    TAZWORKS_URL = "/api/v1/webhooks/tazworks"
    _SECRET = "test_tazworks_webhook_secret"
    # Use a non-UUID resourcePath so the handler returns 200 early
    # (no GUID to extract → no background task → no DB access needed).
    VALID_PAYLOAD = _tw_payload("order.search.completed", _TW_ORDER_GUID)

    def _make_mock_settings(self, secret: str) -> MagicMock:
        mock_settings = MagicMock()
        mock_settings.tazworks.webhook_secret.get_secret_value.return_value = secret
        return mock_settings

    @pytest.mark.asyncio
    async def test_accepts_valid_secret_in_query_param(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """A request with the correct secret in ?secret= query param returns 200."""
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                f"{self.TAZWORKS_URL}?secret={self._SECRET}",
                json=self.VALID_PAYLOAD,
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_rejects_wrong_secret(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A request with a wrong ?secret= value is rejected with 401."""
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                f"{self.TAZWORKS_URL}?secret=wrong_secret",
                json=self.VALID_PAYLOAD,
            )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_rejects_missing_secret_when_configured(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A request with no secret at all is rejected with 401 when a secret is set."""
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                self.TAZWORKS_URL,
                json=self.VALID_PAYLOAD,
                # No ?secret= param and no Authorization header
            )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_accepts_raw_authorization_header(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_driver: Driver,
    ):
        """TazWorks sends the raw token as Authorization header (no 'Bearer ' prefix)."""
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                self.TAZWORKS_URL,
                json=self.VALID_PAYLOAD,
                # Raw token — TazWorks does NOT send "Bearer " prefix
                headers={"Authorization": self._SECRET},
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_rejects_bearer_prefixed_token(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """An Authorization header with 'Bearer ' prefix does NOT match the raw secret."""
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                self.TAZWORKS_URL,
                json=self.VALID_PAYLOAD,
                headers={"Authorization": f"Bearer {self._SECRET}"},
            )

        # "Bearer <secret>" != "<secret>" — the header value includes the prefix
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_skips_validation_when_no_secret_configured(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """When webhook_secret is empty, validation is skipped and 200 returned."""
        mock_settings = self._make_mock_settings("")

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                self.TAZWORKS_URL,
                json=self.VALID_PAYLOAD,
                # No secret provided — should still pass because secret is empty
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}


# ---------------------------------------------------------------------------
# TestResendWebhook
# ---------------------------------------------------------------------------


class TestResendWebhook:
    """POST /api/v1/webhooks/resend"""

    @pytest.mark.asyncio
    async def test_resend_event_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Any Resend payload returns 200 {"status": "received"}."""
        payload = {
            "type": "email.delivered",
            "data": {
                "email_id": "email_abc123",
                "to": ["recipient@example.com"],
            },
        }

        resp = await client.post(_RESEND_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_resend_event_bounced_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """email.bounced event is accepted without error."""
        payload = {
            "type": "email.bounced",
            "data": {"email_id": "email_xyz", "to": ["bounced@example.com"]},
        }

        resp = await client.post(_RESEND_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_resend_empty_payload_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Empty payload is accepted — endpoint never errors on missing fields."""
        resp = await client.post(_RESEND_URL, json={})

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_resend_no_auth_required(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Resend endpoint is public — no Authorization header needed."""
        resp = await client.post(
            _RESEND_URL,
            json={"type": "email.opened"},
            # No Authorization header
        )

        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# TestAgentphoneSmsWebhook
# ---------------------------------------------------------------------------


class TestAgentphoneSmsWebhook:
    """POST /api/v1/webhooks/agentphone/sms"""

    @pytest.mark.asyncio
    async def test_inbound_sms_no_secret_configured_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """When no webhook secret is configured the request is logged and returns 200."""
        # In the test environment APP_AGENTPHONE_SMS__WEBHOOK_SECRET is not set,
        # and the AgentPhone service instance also has no secret — so the
        # endpoint skips signature verification and logs a warning.
        mock_svc = MagicMock()
        mock_svc.webhook_secret = None

        payload = {
            "event": "agent.message",
            "agent_id": "agent_001",
            "conversation_id": "conv_abc",
            "from": "+15551234567",
            "body": "Hello, I need help with my load",
        }

        with patch(
            "fleetmule_core.integrations.sms.get_agentphone_sms_service",
            return_value=mock_svc,
        ):
            resp = await client.post(_AGENTPHONE_SMS_URL, json=payload)

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_inbound_sms_is_logged_without_its_text_or_the_full_number(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """No Inbox can use AgentPhone, so the reply is not stored — and the
        log saying so carries neither what the driver wrote nor their number."""
        from structlog.testing import capture_logs

        mock_svc = MagicMock()
        mock_svc.webhook_secret = None
        payload = {
            "event": "agent.message",
            "agent_id": "agent_001",
            "from": "+15551234567",
            "body": "My SSN is 123-45-6789",
        }

        with (
            patch(
                "fleetmule_core.integrations.sms.get_agentphone_sms_service",
                return_value=mock_svc,
            ),
            capture_logs() as logs,
        ):
            resp = await client.post(_AGENTPHONE_SMS_URL, json=payload)

        assert resp.status_code == 200
        [entry] = [e for e in logs if e["event"].startswith("agentphone_sms_inbound")]
        assert entry["log_level"] == "warning"
        assert entry["from_last4"] == "4567"
        assert "123-45-6789" not in str(logs)
        assert "+15551234567" not in str(logs)

    @pytest.mark.asyncio
    async def test_inbound_sms_no_auth_required(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """AgentPhone SMS endpoint is public — no Authorization header required."""
        mock_svc = MagicMock()
        mock_svc.webhook_secret = None

        payload = {"event": "agent.message", "from": "+15559999999", "body": "Test"}

        with patch(
            "fleetmule_core.integrations.sms.get_agentphone_sms_service",
            return_value=mock_svc,
        ):
            resp = await client.post(
                _AGENTPHONE_SMS_URL,
                json=payload,
                # No Authorization header
            )

        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_inbound_sms_with_secret_invalid_signature_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """When a webhook secret is configured and the signature is wrong, return 403."""
        mock_svc = MagicMock()
        mock_svc.webhook_secret = "super_secret_key"

        payload = {"event": "agent.message", "from": "+15559999999", "body": "Test"}

        # Provide a deliberately wrong signature
        from agentphone import WebhookVerificationError

        with (
            patch(
                "fleetmule_core.integrations.sms.get_agentphone_sms_service",
                return_value=mock_svc,
            ),
            patch(
                "agentphone.verify_webhook",
                side_effect=WebhookVerificationError("bad signature"),
            ),
        ):
            resp = await client.post(
                _AGENTPHONE_SMS_URL,
                json=payload,
                headers={"x-webhook-signature": "sha256=invalidsignature"},
            )

        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# TestResendWebhookSignature — Svix-based signature validation
# ---------------------------------------------------------------------------


class TestResendWebhookSignature:
    """Svix signature validation for Resend webhooks."""

    # Base64-encoded 32-byte key (with whsec_ prefix as Resend provides)
    _RAW_KEY = b"test-signing-key-32bytes-long!!"
    _SECRET = "whsec_" + base64.b64encode(_RAW_KEY).decode()
    _PAYLOAD = {"type": "email.sent", "data": {"email_id": "re_123"}}

    def _make_mock_settings(self, secret: str) -> MagicMock:
        mock_settings = MagicMock()
        mock_settings.resend.webhook_secret.get_secret_value.return_value = secret
        return mock_settings

    def _sign(
        self, body: bytes, *, svix_id: str = "msg_test123", ts: int | None = None
    ) -> dict[str, str]:
        """Generate valid Svix signature headers for a request body."""
        if ts is None:
            ts = int(time.time())
        signed_content = f"{svix_id}.{ts}.".encode() + body
        sig = base64.b64encode(
            hmac.new(self._RAW_KEY, signed_content, hashlib.sha256).digest()
        ).decode()
        return {
            "svix-id": svix_id,
            "svix-timestamp": str(ts),
            "svix-signature": f"v1,{sig}",
        }

    @pytest.mark.asyncio
    async def test_valid_svix_signature_accepted(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A valid Svix signature returns 200."""
        body = json.dumps(self._PAYLOAD).encode()
        headers = self._sign(body)
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                content=body,
                headers={**headers, "content-type": "application/json"},
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_wrong_signature_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A request with a wrong Svix signature returns 401."""
        body = json.dumps(self._PAYLOAD).encode()
        headers = self._sign(body)
        # Corrupt the signature
        headers["svix-signature"] = "v1,AAAA_bad_signature_AAAA"
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                content=body,
                headers={**headers, "content-type": "application/json"},
            )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_missing_svix_headers_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A request missing all Svix headers returns 401."""
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                json=self._PAYLOAD,
                # No svix-* headers
            )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_stale_timestamp_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A request with a timestamp >5 min old is rejected."""
        body = json.dumps(self._PAYLOAD).encode()
        stale_ts = int(time.time()) - 600  # 10 minutes ago
        headers = self._sign(body, ts=stale_ts)
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                content=body,
                headers={**headers, "content-type": "application/json"},
            )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_no_secret_configured_skips_validation(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """When no webhook secret is set, requests are accepted without validation."""
        mock_settings = self._make_mock_settings("")

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                json=self._PAYLOAD,
                # No svix headers — but that's fine because no secret is configured
            )

        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_multiple_v1_signatures_one_valid(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """When the signature header contains multiple entries, accept if any match."""
        body = json.dumps(self._PAYLOAD).encode()
        headers = self._sign(body)
        # Prepend a bad signature — the good one should still match
        headers["svix-signature"] = "v1,AAAA_wrong_AAAA " + headers["svix-signature"]
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                content=body,
                headers={**headers, "content-type": "application/json"},
            )

        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_whsec_only_secret_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A secret of just 'whsec_' (no key material) is rejected.

        Regression test: whsec_ with empty payload decodes to b'' which
        produces a forgeable HMAC key.  The minimum key length guard must
        catch this.
        """
        bad_secret = "whsec_"
        mock_settings = self._make_mock_settings(bad_secret)

        # Forge a signature using empty key (what an attacker would compute)
        body = json.dumps(self._PAYLOAD).encode()
        ts = int(time.time())
        svix_id = "msg_forge"
        signed_content = f"{svix_id}.{ts}.".encode() + body
        forged_sig = base64.b64encode(
            hmac.new(b"", signed_content, hashlib.sha256).digest()
        ).decode()

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                content=body,
                headers={
                    "svix-id": svix_id,
                    "svix-timestamp": str(ts),
                    "svix-signature": f"v1,{forged_sig}",
                    "content-type": "application/json",
                },
            )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_future_timestamp_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A request with a timestamp >5 min in the future is rejected."""
        body = json.dumps(self._PAYLOAD).encode()
        future_ts = int(time.time()) + 600  # 10 minutes from now
        headers = self._sign(body, ts=future_ts)
        mock_settings = self._make_mock_settings(self._SECRET)

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                content=body,
                headers={**headers, "content-type": "application/json"},
            )

        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# Prod/staging enforcement — webhook secret must be configured
# ---------------------------------------------------------------------------


class TestCheckrWebhookProdEnforcement:
    """Checkr webhook rejects unsigned requests in prod/staging."""

    @pytest.mark.asyncio
    async def test_no_secret_in_prod_returns_503(
        self, client: AsyncClient, db: AsyncSession
    ):
        """When CHECKR_WEBHOOK_SECRET is empty in prod, return 503."""
        mock_settings = MagicMock()
        mock_settings.CHECKR_WEBHOOK_SECRET.get_secret_value.return_value = ""
        mock_settings.ENV = "prod"
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _CHECKR_URL,
                json={"type": "test", "data": {"object": {}}},
            )

        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_no_secret_in_staging_returns_503(
        self, client: AsyncClient, db: AsyncSession
    ):
        """When CHECKR_WEBHOOK_SECRET is empty in staging, return 503."""
        mock_settings = MagicMock()
        mock_settings.CHECKR_WEBHOOK_SECRET.get_secret_value.return_value = ""
        mock_settings.ENV = "staging"
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _CHECKR_URL,
                json={"type": "test", "data": {"object": {}}},
            )

        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_no_secret_in_dev_still_accepted(
        self, client: AsyncClient, db: AsyncSession
    ):
        """When CHECKR_WEBHOOK_SECRET is empty in dev, skip validation (200)."""
        mock_settings = MagicMock()
        mock_settings.CHECKR_WEBHOOK_SECRET.get_secret_value.return_value = ""
        mock_settings.ENV = "dev"
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _CHECKR_URL,
                json={"type": "test", "data": {"object": {}}},
            )

        assert resp.status_code == 200


class TestTazworksWebhookProdEnforcement:
    """TazWorks webhook rejects unsigned requests in prod/staging."""

    # Use an order.search.completed event so 200 returns early without
    # triggering background task DB access.
    _PAYLOAD = _tw_payload("order.search.completed", _TW_ORDER_GUID)

    @pytest.mark.asyncio
    async def test_no_secret_in_prod_returns_503(
        self, client: AsyncClient, db: AsyncSession
    ):
        mock_settings = MagicMock()
        mock_settings.tazworks.webhook_secret.get_secret_value.return_value = ""
        mock_settings.ENV = "prod"
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _TAZWORKS_URL,
                json=self._PAYLOAD,
            )

        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_no_secret_in_staging_returns_503(
        self, client: AsyncClient, db: AsyncSession
    ):
        mock_settings = MagicMock()
        mock_settings.tazworks.webhook_secret.get_secret_value.return_value = ""
        mock_settings.ENV = "staging"
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _TAZWORKS_URL,
                json=self._PAYLOAD,
            )

        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_no_secret_in_dev_still_accepted(
        self, client: AsyncClient, db: AsyncSession
    ):
        mock_settings = MagicMock()
        mock_settings.tazworks.webhook_secret.get_secret_value.return_value = ""
        mock_settings.ENV = "dev"
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _TAZWORKS_URL,
                json=self._PAYLOAD,
            )

        assert resp.status_code == 200


class TestResendWebhookProdEnforcement:
    """Resend webhook rejects unsigned requests in prod/staging."""

    @pytest.mark.asyncio
    async def test_no_secret_in_prod_returns_503(
        self, client: AsyncClient, db: AsyncSession
    ):
        mock_settings = MagicMock()
        mock_settings.resend.webhook_secret.get_secret_value.return_value = ""
        mock_settings.ENV = "prod"
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                json={"type": "email.sent"},
            )

        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_no_secret_in_staging_returns_503(
        self, client: AsyncClient, db: AsyncSession
    ):
        mock_settings = MagicMock()
        mock_settings.resend.webhook_secret.get_secret_value.return_value = ""
        mock_settings.ENV = "staging"
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                json={"type": "email.sent"},
            )

        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_no_secret_in_dev_still_accepted(
        self, client: AsyncClient, db: AsyncSession
    ):
        mock_settings = MagicMock()
        mock_settings.resend.webhook_secret.get_secret_value.return_value = ""
        mock_settings.ENV = "dev"
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"

        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                _RESEND_URL,
                json={"type": "email.sent"},
            )

        assert resp.status_code == 200


class TestAgentphoneSmsWebhookProdEnforcement:
    """AgentPhone SMS webhook rejects unsigned requests in prod/staging."""

    @pytest.mark.asyncio
    async def test_no_secret_in_prod_returns_503(
        self, client: AsyncClient, db: AsyncSession
    ):
        mock_svc = MagicMock()
        mock_svc.webhook_secret = None

        mock_settings = MagicMock()
        mock_settings.agentphone_sms.webhook_secret.get_secret_value.return_value = ""
        mock_settings.ENV = "prod"
        mock_settings.WEBHOOK_RATE_LIMIT_SMS = "100/minute"

        with (
            patch(
                "fleetmule_core.integrations.sms.get_agentphone_sms_service",
                return_value=mock_svc,
            ),
            patch(
                "src.api.v1.endpoints.webhooks.get_settings",
                return_value=mock_settings,
            ),
        ):
            resp = await client.post(
                _AGENTPHONE_SMS_URL,
                json={"event": "agent.message", "from": "+15551234567", "body": "Hi"},
            )

        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_no_secret_in_staging_returns_503(
        self, client: AsyncClient, db: AsyncSession
    ):
        mock_svc = MagicMock()
        mock_svc.webhook_secret = None

        mock_settings = MagicMock()
        mock_settings.agentphone_sms.webhook_secret.get_secret_value.return_value = ""
        mock_settings.ENV = "staging"
        mock_settings.WEBHOOK_RATE_LIMIT_SMS = "100/minute"

        with (
            patch(
                "fleetmule_core.integrations.sms.get_agentphone_sms_service",
                return_value=mock_svc,
            ),
            patch(
                "src.api.v1.endpoints.webhooks.get_settings",
                return_value=mock_settings,
            ),
        ):
            resp = await client.post(
                _AGENTPHONE_SMS_URL,
                json={"event": "agent.message", "from": "+15551234567", "body": "Hi"},
            )

        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_no_secret_in_dev_still_accepted(
        self, client: AsyncClient, db: AsyncSession
    ):
        mock_svc = MagicMock()
        mock_svc.webhook_secret = None

        mock_settings = MagicMock()
        mock_settings.agentphone_sms.webhook_secret.get_secret_value.return_value = ""
        mock_settings.ENV = "dev"
        mock_settings.WEBHOOK_RATE_LIMIT_SMS = "100/minute"

        with (
            patch(
                "fleetmule_core.integrations.sms.get_agentphone_sms_service",
                return_value=mock_svc,
            ),
            patch(
                "src.api.v1.endpoints.webhooks.get_settings",
                return_value=mock_settings,
            ),
        ):
            resp = await client.post(
                _AGENTPHONE_SMS_URL,
                json={"event": "agent.message", "from": "+15551234567", "body": "Hi"},
            )

        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# AccuSource SourceDirect V2 webhooks
# ---------------------------------------------------------------------------

_ACCUSOURCE_URL = "/api/v1/webhooks/accusource"
_AS_PROFILE_ID = "60703"


class TestAccusourceWebhook:
    """POST /api/v1/webhooks/accusource"""

    @staticmethod
    def _settings(*, secret: str = "", env: str = "dev"):
        mock_settings = MagicMock()
        mock_settings.accusource.webhook_secret.get_secret_value.return_value = secret
        mock_settings.ENV = env
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"
        return mock_settings

    @pytest.mark.asyncio
    async def test_final_report_ready_updates_mvr(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
    ):
        driver = Driver(
            client_id=test_carrier.id,
            first_name="Ada",
            last_name="Lovelace",
            email="ada@accusource.test",
            mvr_order_id=_AS_PROFILE_ID,
            mvr_provider="accusource",
            mvr_status="pending",
            status=DriverStatus.background_check,
        )
        await driver.save(db)

        mock_client = MagicMock()
        mock_client.download_report_url = AsyncMock(return_value=_FAKE_PDF)
        mock_client.get_service_ids = AsyncMock(return_value={})
        mock_client.get_report_pdf = AsyncMock(return_value=None)

        with (
            patch(
                "src.api.v1.endpoints.webhooks.get_settings",
                return_value=self._settings(),
            ),
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _make_tw_session_factory(db),
            ),
            patch(
                "fleetmule_core.integrations.accusource.build_accusource_client",
                new_callable=AsyncMock,
                return_value=mock_client,
            ),
            patch(
                "fleetmule_core.services.screening_report_service.attach_screening_report",
                new_callable=AsyncMock,
                return_value=("s3-key", 99),
            ),
            patch("src.workers.tasks.screening_ai_review.run_screening_ai_review"),
        ):
            resp = await client.post(
                _ACCUSOURCE_URL,
                json={
                    "type": "final_report_ready",
                    "payload": {
                        "profile_id": int(_AS_PROFILE_ID),
                        "final_report_url": "https://example.com/mvr.pdf",
                        "package_id": 761,
                    },
                },
            )

        assert resp.status_code == 200
        await db.refresh(driver)
        assert driver.mvr_status == "report_ready"
        assert driver.mvr_result is None
        assert driver.mvr_report_url == "https://example.com/mvr.pdf"
        assert driver.mvr_report_document_id == 99

    @pytest.mark.asyncio
    async def test_drug_report_ready_updates_drug_notes(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
    ):
        driver = Driver(
            client_id=test_carrier.id,
            first_name="Grace",
            last_name="Hopper",
            email="grace@accusource.test",
            drug_test_status="scheduled",
            drug_test_notes={"provider": "accusource", "profile_id": _AS_PROFILE_ID},
            status=DriverStatus.background_check,
        )
        await driver.save(db)

        mock_client = MagicMock()
        mock_client.download_report_url = AsyncMock(return_value=_FAKE_PDF)
        mock_client.get_drug_report_pdf = AsyncMock(return_value=None)
        mock_client.get_service_ids = AsyncMock(return_value={})

        with (
            patch(
                "src.api.v1.endpoints.webhooks.get_settings",
                return_value=self._settings(),
            ),
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _make_tw_session_factory(db),
            ),
            patch(
                "fleetmule_core.integrations.accusource.build_accusource_client",
                new_callable=AsyncMock,
                return_value=mock_client,
            ),
            patch(
                "fleetmule_core.services.screening_report_service.attach_screening_report",
                new_callable=AsyncMock,
                return_value=("s3-key", 55),
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                _ACCUSOURCE_URL,
                json={
                    "type": "drug_report_ready",
                    "payload": {
                        "profile_id": int(_AS_PROFILE_ID),
                        "drug_report_url": "https://example.com/d.pdf",
                        "package_id": 761,
                    },
                },
            )

        assert resp.status_code == 200
        await db.refresh(driver)
        assert driver.drug_test_status == "results_ready"
        assert driver.drug_test_notes["drug_report_url"] == "https://example.com/d.pdf"
        assert driver.drug_test_notes["drug_report_document_id"] == 55

    @pytest.mark.asyncio
    async def test_invalid_secret_returns_401(self, client: AsyncClient):
        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=self._settings(secret="expected-secret"),
        ):
            resp = await client.post(
                f"{_ACCUSOURCE_URL}?secret=wrong",
                json={"type": "profile_completed", "payload": {"profile_id": 1}},
            )
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_missing_secret_in_prod_returns_503(self, client: AsyncClient):
        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=self._settings(secret="", env="prod"),
        ):
            resp = await client.post(
                _ACCUSOURCE_URL,
                json={"type": "profile_completed", "payload": {"profile_id": 1}},
            )
        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_profile_status_change_updates_mvr_pending(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
    ):
        driver = Driver(
            client_id=test_carrier.id,
            first_name="Alan",
            last_name="Turing",
            email="alan@accusource.test",
            mvr_order_id=_AS_PROFILE_ID,
            mvr_provider="accusource",
            mvr_status="pending",
            status=DriverStatus.background_check,
        )
        await driver.save(db)

        mock_client = MagicMock()
        mock_client.get_service_ids = AsyncMock(return_value={})

        with (
            patch(
                "src.api.v1.endpoints.webhooks.get_settings",
                return_value=self._settings(),
            ),
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _make_tw_session_factory(db),
            ),
            patch(
                "fleetmule_core.integrations.accusource.build_accusource_client",
                new_callable=AsyncMock,
                return_value=mock_client,
            ),
        ):
            resp = await client.post(
                _ACCUSOURCE_URL,
                json={
                    "type": "profile_status_change",
                    "payload": {
                        "profile_id": int(_AS_PROFILE_ID),
                        "status": "In Progress",
                    },
                },
            )

        assert resp.status_code == 200
        await db.refresh(driver)
        assert driver.mvr_status == "pending"

    async def _post_status_event(self, client: AsyncClient, db, payload: dict):
        mock_client = MagicMock()
        mock_client.get_service_ids = AsyncMock(return_value={})
        with (
            patch(
                "src.api.v1.endpoints.webhooks.get_settings",
                return_value=self._settings(),
            ),
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _make_tw_session_factory(db),
            ),
            patch(
                "fleetmule_core.integrations.accusource.build_accusource_client",
                new_callable=AsyncMock,
                return_value=mock_client,
            ),
        ):
            return await client.post(
                _ACCUSOURCE_URL,
                json={
                    "type": "order_status_change",
                    "payload": {"profile_id": int(_AS_PROFILE_ID), **payload},
                },
            )

    @pytest.mark.asyncio
    async def test_order_status_change_drug_stores_status_and_schedules(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
    ):
        """ENG-1171: order_status_change used to be dropped as unhandled."""
        driver = Driver(
            client_id=test_carrier.id,
            first_name="Pierre",
            last_name="Order",
            email="pierre@accusource.test",
            drug_test_status="pending",
            drug_test_notes={"provider": "accusource", "profile_id": _AS_PROFILE_ID},
            status=DriverStatus.background_check,
        )
        await driver.save(db)

        resp = await self._post_status_event(
            client, db, {"status": "Collection Scheduled", "status_id": 7}
        )

        assert resp.status_code == 200
        await db.refresh(driver)
        assert driver.drug_test_status == "scheduled"
        assert driver.drug_test_notes["accusource_status"] == "Collection Scheduled"
        assert driver.drug_test_notes["accusource_status_id"] == 7

    @pytest.mark.asyncio
    async def test_order_status_change_reads_order_status_key(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
    ):
        driver = Driver(
            client_id=test_carrier.id,
            first_name="Key",
            last_name="Variant",
            email="keyvariant@accusource.test",
            drug_test_status="pending",
            drug_test_notes={"provider": "accusource", "profile_id": _AS_PROFILE_ID},
            status=DriverStatus.background_check,
        )
        await driver.save(db)

        resp = await self._post_status_event(client, db, {"orderStatus": "In Progress"})

        assert resp.status_code == 200
        await db.refresh(driver)
        assert driver.drug_test_status == "pending"
        assert driver.drug_test_notes["accusource_status"] == "In Progress"

    @pytest.mark.asyncio
    async def test_order_status_change_does_not_overwrite_drug_results(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
    ):
        driver = Driver(
            client_id=test_carrier.id,
            first_name="Late",
            last_name="Event",
            email="late@accusource.test",
            drug_test_status="results_ready",
            drug_test_notes={
                "provider": "accusource",
                "profile_id": _AS_PROFILE_ID,
                "accusource_status": "Completed",
            },
            status=DriverStatus.background_check,
        )
        await driver.save(db)

        resp = await self._post_status_event(client, db, {"status": "In Progress"})

        assert resp.status_code == 200
        await db.refresh(driver)
        assert driver.drug_test_status == "results_ready"
        assert driver.drug_test_notes["accusource_status"] == "Completed"

    @pytest.mark.asyncio
    async def test_order_status_change_does_not_regress_mvr_report_ready(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
    ):
        driver = Driver(
            client_id=test_carrier.id,
            first_name="Mvr",
            last_name="Ready",
            email="mvrready@accusource.test",
            mvr_order_id=_AS_PROFILE_ID,
            mvr_provider="accusource",
            mvr_status="report_ready",
            status=DriverStatus.background_check,
        )
        await driver.save(db)

        resp = await self._post_status_event(client, db, {"status": "In Progress"})

        assert resp.status_code == 200
        await db.refresh(driver)
        assert driver.mvr_status == "report_ready"

    @pytest.mark.asyncio
    async def test_order_status_change_completed_advances_mvr(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
    ):
        driver = Driver(
            client_id=test_carrier.id,
            first_name="Mvr",
            last_name="Forward",
            email="mvrforward@accusource.test",
            mvr_order_id=_AS_PROFILE_ID,
            mvr_provider="accusource",
            mvr_status="pending",
            status=DriverStatus.background_check,
        )
        await driver.save(db)

        resp = await self._post_status_event(client, db, {"status": "Completed"})

        assert resp.status_code == 200
        await db.refresh(driver)
        assert driver.mvr_status == "report_ready"

    @pytest.mark.asyncio
    async def test_order_status_change_without_status_text_changes_nothing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
    ):
        """Numeric ids and envelope values are not lifecycle text."""
        driver = Driver(
            client_id=test_carrier.id,
            first_name="No",
            last_name="Text",
            email="notext@accusource.test",
            drug_test_status="pending",
            drug_test_notes={"provider": "accusource", "profile_id": _AS_PROFILE_ID},
            status=DriverStatus.background_check,
        )
        await driver.save(db)

        resp = await self._post_status_event(
            client, db, {"status": "ok", "status_id": "12"}
        )

        assert resp.status_code == 200
        await db.refresh(driver)
        assert driver.drug_test_status == "pending"
        assert "accusource_status" not in driver.drug_test_notes

    @pytest.mark.asyncio
    async def test_order_status_change_reads_text_status_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
    ):
        driver = Driver(
            client_id=test_carrier.id,
            first_name="Text",
            last_name="StatusId",
            email="textstatusid@accusource.test",
            drug_test_status="pending",
            drug_test_notes={"provider": "accusource", "profile_id": _AS_PROFILE_ID},
            status=DriverStatus.background_check,
        )
        await driver.save(db)

        resp = await self._post_status_event(
            client, db, {"statusId": "Specimen at lab"}
        )

        assert resp.status_code == 200
        await db.refresh(driver)
        assert driver.drug_test_status == "scheduled"
        assert driver.drug_test_notes["accusource_status"] == "Specimen at lab"

    @pytest.mark.asyncio
    async def test_service_status_change_mvr_completed_sets_report_ready(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
    ):
        """service_status_change has no report URL — only marks Completed."""
        driver = Driver(
            client_id=test_carrier.id,
            first_name="Grace",
            last_name="Hopper",
            email="grace@accusource.test",
            mvr_order_id=_AS_PROFILE_ID,
            mvr_provider="accusource",
            mvr_status="pending",
            status=DriverStatus.background_check,
        )
        await driver.save(db)

        mock_client = MagicMock()
        mock_client.get_service_ids = AsyncMock(
            return_value={"mvr": 42, "drug_screen": 99}
        )
        mock_client.download_report_url = AsyncMock(return_value=_FAKE_PDF)
        mock_client.get_report_pdf = AsyncMock(return_value=_FAKE_PDF)

        with (
            patch(
                "src.api.v1.endpoints.webhooks.get_settings",
                return_value=self._settings(),
            ),
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _make_tw_session_factory(db),
            ),
            patch(
                "fleetmule_core.integrations.accusource.build_accusource_client",
                new_callable=AsyncMock,
                return_value=mock_client,
            ),
            patch(
                "fleetmule_core.services.screening_report_service.attach_screening_report",
                new_callable=AsyncMock,
                return_value=("s3-key", 77),
            ) as mock_attach,
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review",
            ) as mock_ai,
        ):
            resp = await client.post(
                _ACCUSOURCE_URL,
                json={
                    "type": "service_status_change",
                    "payload": {
                        "profile_id": int(_AS_PROFILE_ID),
                        "first_name": "Grace",
                        "last_name": "Hopper",
                        "status_id": 1,
                        "status": "Completed",
                        "service_name": "MVR",
                        "service_id": 42,
                        "client_id": str(driver.id),
                    },
                },
            )

        assert resp.status_code == 200
        await db.refresh(driver)
        assert driver.mvr_status == "report_ready"
        assert driver.mvr_result is None
        assert driver.mvr_report_url is None
        assert driver.mvr_report_document_id is None
        mock_attach.assert_not_called()
        mock_ai.delay.assert_not_called()
        mock_client.get_report_pdf.assert_not_called()
        mock_client.download_report_url.assert_not_called()

    @pytest.mark.asyncio
    async def test_drug_report_ready_without_url_still_results_ready(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
    ):
        """drug_report_ready means results exist — not that they passed."""
        driver = Driver(
            client_id=test_carrier.id,
            first_name="No",
            last_name="Url",
            email="nourl@accusource.test",
            drug_test_status="scheduled",
            drug_test_notes={"provider": "accusource", "profile_id": _AS_PROFILE_ID},
            status=DriverStatus.background_check,
        )
        await driver.save(db)

        mock_client = MagicMock()
        mock_client.get_service_ids = AsyncMock(return_value={})
        mock_client.get_drug_report_pdf = AsyncMock(return_value=None)
        mock_client.download_report_url = AsyncMock(return_value=None)

        with (
            patch(
                "src.api.v1.endpoints.webhooks.get_settings",
                return_value=self._settings(),
            ),
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _make_tw_session_factory(db),
            ),
            patch(
                "fleetmule_core.integrations.accusource.build_accusource_client",
                new_callable=AsyncMock,
                return_value=mock_client,
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ) as mock_notify,
        ):
            resp = await client.post(
                _ACCUSOURCE_URL,
                json={
                    "type": "drug_report_ready",
                    "payload": {
                        "profile_id": int(_AS_PROFILE_ID),
                        "package_id": 761,
                    },
                },
            )

        assert resp.status_code == 200
        await db.refresh(driver)
        assert driver.drug_test_status == "results_ready"
        mock_notify.assert_called_once()

    # -----------------------------------------------------------------
    # Cross-tenant profile_id collision (security regression)
    # -----------------------------------------------------------------
    #
    # AccuSource profile_ids are small sequential integers scoped per
    # AccuSource *account* (i.e. per carrier's own credentials), so two
    # different carriers on AccuSource can collide on the same profile_id.
    # These tests prove the webhook handler never fans out and mutates the
    # wrong carrier's driver when that happens.

    @pytest_asyncio.fixture
    async def other_carrier(self, db: AsyncSession) -> Client:
        carrier = Client(
            name="Other Webhook Test Carrier",
            usdot_number="9990002",
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)
        return carrier

    @pytest.mark.asyncio
    async def test_colliding_profile_id_without_hint_mutates_neither_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
        other_carrier: Client,
    ):
        """Two carriers sharing an AccuSource profile_id, no client_id hint.

        The handler must treat the profile_id as ambiguous, log a structured
        warning, and leave BOTH drivers untouched — never guess.
        """
        driver_a = Driver(
            client_id=test_carrier.id,
            first_name="Carrier",
            last_name="A",
            email="carrier-a@accusource.test",
            mvr_order_id=_AS_PROFILE_ID,
            mvr_provider="accusource",
            mvr_status="pending",
            status=DriverStatus.background_check,
        )
        await driver_a.save(db)

        driver_b = Driver(
            client_id=other_carrier.id,
            first_name="Carrier",
            last_name="B",
            email="carrier-b@accusource.test",
            mvr_order_id=_AS_PROFILE_ID,
            mvr_provider="accusource",
            mvr_status="pending",
            status=DriverStatus.background_check,
        )
        await driver_b.save(db)

        mock_logger = MagicMock()

        with (
            patch(
                "src.api.v1.endpoints.webhooks.get_settings",
                return_value=self._settings(),
            ),
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _make_tw_session_factory(db),
            ),
            patch("src.api.v1.endpoints.webhooks.logger", mock_logger),
            patch(
                "fleetmule_core.integrations.accusource.build_accusource_client",
            ) as mock_build_client,
        ):
            resp = await client.post(
                _ACCUSOURCE_URL,
                json={
                    "type": "final_report_ready",
                    "payload": {
                        "profile_id": int(_AS_PROFILE_ID),
                        "final_report_url": "https://example.com/mvr.pdf",
                    },
                },
            )

        assert resp.status_code == 200

        await db.refresh(driver_a)
        await db.refresh(driver_b)
        assert driver_a.mvr_status == "pending"
        assert driver_a.mvr_report_document_id is None
        assert driver_b.mvr_status == "pending"
        assert driver_b.mvr_report_document_id is None

        # Ambiguous match — no AccuSource client / PDF work should run.
        mock_build_client.assert_not_called()

        ambiguous_calls = [
            call
            for call in mock_logger.warning.call_args_list
            if call.args and call.args[0] == "accusource_webhook_ambiguous_profile"
        ]
        assert len(ambiguous_calls) == 1
        assert ambiguous_calls[0].kwargs["profile_id"] == _AS_PROFILE_ID
        assert ambiguous_calls[0].kwargs["channel"] == "mvr"
        assert ambiguous_calls[0].kwargs["match_count"] == 2
        assert sorted(ambiguous_calls[0].kwargs["client_ids"]) == sorted(
            [test_carrier.id, other_carrier.id]
        )

    @pytest.mark.asyncio
    async def test_cross_channel_profile_id_without_hint_mutates_neither_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
        other_carrier: Client,
    ):
        """Carrier A's MVR and carrier B's drug share profile_id, no hint.

        Same-channel ambiguity does not fire (one match per channel), but the
        match set spans two tenants. Treat as ambiguous and mutate neither.
        """
        driver_a = Driver(
            client_id=test_carrier.id,
            first_name="Carrier",
            last_name="A-Mvr",
            email="carrier-a-mvr@accusource.test",
            mvr_order_id=_AS_PROFILE_ID,
            mvr_provider="accusource",
            mvr_status="pending",
            status=DriverStatus.background_check,
        )
        await driver_a.save(db)

        driver_b = Driver(
            client_id=other_carrier.id,
            first_name="Carrier",
            last_name="B-Drug",
            email="carrier-b-drug@accusource.test",
            drug_test_status="scheduled",
            drug_test_notes={
                "provider": "accusource",
                "profile_id": _AS_PROFILE_ID,
            },
            status=DriverStatus.background_check,
        )
        await driver_b.save(db)

        mock_logger = MagicMock()

        with (
            patch(
                "src.api.v1.endpoints.webhooks.get_settings",
                return_value=self._settings(),
            ),
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _make_tw_session_factory(db),
            ),
            patch("src.api.v1.endpoints.webhooks.logger", mock_logger),
            patch(
                "fleetmule_core.integrations.accusource.build_accusource_client",
            ) as mock_build_client,
        ):
            resp = await client.post(
                _ACCUSOURCE_URL,
                json={
                    "type": "service_status_change",
                    "payload": {
                        "profile_id": int(_AS_PROFILE_ID),
                        "service_name": "MVR",
                        "status": "Completed",
                    },
                },
            )

        assert resp.status_code == 200

        await db.refresh(driver_a)
        await db.refresh(driver_b)
        assert driver_a.mvr_status == "pending"
        assert driver_b.drug_test_status == "scheduled"

        mock_build_client.assert_not_called()

        ambiguous_calls = [
            call
            for call in mock_logger.warning.call_args_list
            if call.args and call.args[0] == "accusource_webhook_ambiguous_profile"
        ]
        assert len(ambiguous_calls) == 1
        assert ambiguous_calls[0].kwargs["profile_id"] == _AS_PROFILE_ID
        assert ambiguous_calls[0].kwargs["channel"] == "cross_tenant"
        assert ambiguous_calls[0].kwargs["match_count"] == 2
        assert sorted(ambiguous_calls[0].kwargs["client_ids"]) == sorted(
            [test_carrier.id, other_carrier.id]
        )

    @pytest.mark.asyncio
    async def test_colliding_profile_id_with_client_hint_updates_only_hinted_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
        other_carrier: Client,
    ):
        """Same collision, but the payload carries the AccuSource clientId
        hint (== our driver.id). The hint must be authoritative: only the
        matching carrier's driver is updated, the other is untouched.
        """
        driver_a = Driver(
            client_id=test_carrier.id,
            first_name="Carrier",
            last_name="A",
            email="carrier-a2@accusource.test",
            mvr_order_id=_AS_PROFILE_ID,
            mvr_provider="accusource",
            mvr_status="pending",
            status=DriverStatus.background_check,
        )
        await driver_a.save(db)

        driver_b = Driver(
            client_id=other_carrier.id,
            first_name="Carrier",
            last_name="B",
            email="carrier-b2@accusource.test",
            mvr_order_id=_AS_PROFILE_ID,
            mvr_provider="accusource",
            mvr_status="pending",
            status=DriverStatus.background_check,
        )
        await driver_b.save(db)

        mock_client = MagicMock()
        mock_client.download_report_url = AsyncMock(return_value=_FAKE_PDF)
        mock_client.get_service_ids = AsyncMock(return_value={})
        mock_client.get_report_pdf = AsyncMock(return_value=None)

        with (
            patch(
                "src.api.v1.endpoints.webhooks.get_settings",
                return_value=self._settings(),
            ),
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _make_tw_session_factory(db),
            ),
            patch(
                "fleetmule_core.integrations.accusource.build_accusource_client",
                new_callable=AsyncMock,
                return_value=mock_client,
            ) as mock_build_client,
            patch(
                "fleetmule_core.services.screening_report_service.attach_screening_report",
                new_callable=AsyncMock,
                return_value=("s3-key", 123),
            ),
            patch("src.workers.tasks.screening_ai_review.run_screening_ai_review"),
        ):
            resp = await client.post(
                _ACCUSOURCE_URL,
                json={
                    "type": "final_report_ready",
                    "payload": {
                        "profile_id": int(_AS_PROFILE_ID),
                        "final_report_url": "https://example.com/mvr.pdf",
                        "client_id": str(driver_a.id),
                    },
                },
            )

        assert resp.status_code == 200

        await db.refresh(driver_a)
        await db.refresh(driver_b)
        assert driver_a.mvr_status == "report_ready"
        assert driver_a.mvr_report_document_id == 123
        assert driver_b.mvr_status == "pending"
        assert driver_b.mvr_report_document_id is None

        # Per-carrier AccuSource client used once for the hinted driver's carrier.
        mock_build_client.assert_called_once()
        _args, _kwargs = mock_build_client.call_args
        assert _args[1] == test_carrier.id


# ---------------------------------------------------------------------------
# i3screen outbound webhooks
# ---------------------------------------------------------------------------

_I3SCREEN_STATUS_URL = "/api/v1/webhooks/i3screen/status"
_I3SCREEN_RESULT_URL = "/api/v1/webhooks/i3screen/result"


class TestI3ScreenWebhook:
    """POST /api/v1/webhooks/i3screen/status|result"""

    @staticmethod
    def _settings(
        *, username: str = "hook-user", password: str = "hook-pass", env: str = "dev"
    ):
        mock_settings = MagicMock()
        mock_settings.i3screen.webhook_username = username
        mock_settings.i3screen.webhook_password.get_secret_value.return_value = password
        mock_settings.ENV = env
        mock_settings.WEBHOOK_RATE_LIMIT = "100/minute"
        return mock_settings

    @staticmethod
    def _auth(
        username: str = "hook-user", password: str = "hook-pass"
    ) -> dict[str, str]:
        token = base64.b64encode(f"{username}:{password}".encode()).decode()
        return {"Authorization": f"Basic {token}"}

    @pytest.mark.asyncio
    async def test_401_wrong_basic_auth(self, client: AsyncClient):
        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=self._settings(),
        ):
            resp = await client.post(
                _I3SCREEN_STATUS_URL,
                headers=self._auth("wrong", "creds"),
                json={"caseNumber": "1", "status": "Scheduled"},
            )
        assert resp.status_code == 401
        body = resp.json()
        assert body["success"] is False
        assert "errorMessage" in body

    @pytest.mark.asyncio
    async def test_400_invalid_json_with_auth(self, client: AsyncClient):
        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=self._settings(),
        ):
            resp = await client.post(
                _I3SCREEN_RESULT_URL,
                headers={**self._auth(), "Content-Type": "application/json"},
                content=b"{not json",
            )
        assert resp.status_code == 400
        assert resp.json()["success"] is False

    @pytest.mark.asyncio
    async def test_400_missing_case_number(self, client: AsyncClient):
        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=self._settings(),
        ):
            resp = await client.post(
                _I3SCREEN_STATUS_URL,
                headers=self._auth(),
                json={"status": "Scheduled"},
            )
        assert resp.status_code == 400
        assert resp.json()["success"] is False

    @pytest.mark.asyncio
    async def test_200_acks_before_processing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_carrier: Client,
    ):
        driver = Driver(
            client_id=test_carrier.id,
            first_name="Ivy",
            last_name="Screen",
            email="ivy@i3screen.test",
            drug_test_status="pending",
            drug_test_notes={
                "provider": "i3screen",
                "order_reference_number": f"{test_carrier.id}-ref",
            },
            status=DriverStatus.background_check,
        )
        await driver.save(db)
        assert driver.id is not None
        ref = f"{test_carrier.id}-{driver.id}-aabbccdd"
        driver.drug_test_notes = {
            **(driver.drug_test_notes or {}),
            "order_reference_number": ref,
        }
        await driver.save(db)

        with (
            patch(
                "src.api.v1.endpoints.webhooks.get_settings",
                return_value=self._settings(),
            ),
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _make_tw_session_factory(db),
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                _I3SCREEN_STATUS_URL,
                headers=self._auth(),
                json={
                    "caseNumber": "1234567890123",
                    "customerReferenceId": ref,
                    "status": "Scheduled",
                    "statusDatetime": "2026-08-01 10:00:00",
                },
            )

        assert resp.status_code == 200
        assert resp.json() == {"success": True}
        await db.refresh(driver)
        assert driver.drug_test_status == "scheduled"

    @pytest.mark.asyncio
    async def test_orphan_still_returns_200(
        self, client: AsyncClient, db: AsyncSession
    ):
        with (
            patch(
                "src.api.v1.endpoints.webhooks.get_settings",
                return_value=self._settings(),
            ),
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _make_tw_session_factory(db),
            ),
        ):
            resp = await client.post(
                _I3SCREEN_RESULT_URL,
                headers=self._auth(),
                json={
                    "caseNumber": "999",
                    "customerReferenceId": None,
                    "result": "POSITIVE",
                },
            )
        assert resp.status_code == 200
        assert resp.json() == {"success": True}

    @pytest.mark.asyncio
    async def test_503_when_auth_missing_in_prod(self, client: AsyncClient):
        with patch(
            "src.api.v1.endpoints.webhooks.get_settings",
            return_value=self._settings(username="", password="", env="prod"),
        ):
            resp = await client.post(
                _I3SCREEN_STATUS_URL,
                json={"caseNumber": "1", "status": "Scheduled"},
            )
        assert resp.status_code == 503
        assert resp.json()["success"] is False
