"""Integration tests for POST /api/v1/webhooks/tazworks — PDF attach flow.

Verifies that on an ``order.completed`` TazWorks event notification:
  - driver.mvr_status is updated to "clear"
  - An EntityDocument row is created with document_type="Pre-hire MVR report"
  - An EntityDocumentFile row links to it with mime_type="application/pdf"
  - driver.mvr_report_document_id is set
  - Idempotency: a second identical notification does NOT create a duplicate document

The tazworks webhook endpoint is unauthenticated (no bearer token required).
All external calls (TazWorks API, S3) are mocked.

Important: The endpoint returns 200 immediately and processes the order in a
BackgroundTask.  Tests mock ``fleetmule_core.db.session.async_session_factory``
to yield the test DB session so that driver-state assertions work correctly.
"""

from __future__ import annotations

import contextlib
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import EntityDocument, EntityDocumentFile
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FAKE_PDF = b"%PDF-1.4\nfake pdf bytes"
_ORDER_GUID = "a1b2c3d4-e5f6-7890-abcd-ef1234567890"
_CLIENT_GUID = "f0e1d2c3-b4a5-6789-0fed-cba987654321"
_TAZWORKS_WEBHOOK_URL = "/api/v1/webhooks/tazworks"


def _tw_event_payload(
    event: str = "order.completed",
    order_guid: str = _ORDER_GUID,
) -> dict:
    """Build a TazWorks Advanced API event-notification payload."""
    return {
        "version": 1,
        "resourceGuid": order_guid,
        "event": event,
        "resourcePath": f"/clients/{_CLIENT_GUID}/orders/{order_guid}",
        "timestamp": 1580153480,
        "baseClientGuid": _CLIENT_GUID,
        "instanceGuid": "ed583a4c-50a9-419f-9c89-f4c7e04a5cb6",
    }


def _make_tw_session_factory(db):
    """Return a mock async_session_factory context manager that yields *db*."""

    @contextlib.asynccontextmanager
    async def _factory():
        yield db

    return _factory


async def _make_carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(
        name="MVR Webhook Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _make_driver_with_mvr_order(
    db: AsyncSession,
    client_id: int,
    *,
    order_id: str = _ORDER_GUID,
    last_name: str = "WebhookDriver",
    lifecycle_stage: LifecycleStage = LifecycleStage.background_check,
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Test",
        last_name=last_name,
        mvr_order_id=order_id,
        mvr_status="pending",
        lifecycle_stage=lifecycle_stage,
    )
    await driver.save(db)
    return driver


_COMPLETE_PAYLOAD = _tw_event_payload("order.completed", _ORDER_GUID)

_MOCK_STATUS_COMPLETE = {
    "orderDetail": {
        "status": "complete",
        "reportUrl": "https://tazworks.example/report/abc",
    }
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestTazworksWebhookAttachesPdf:
    """POST /api/v1/webhooks/tazworks — PDF attach flow with real TazWorks event format.

    Every test mocks:
      - ``fleetmule_core.db.session.async_session_factory`` → yields the test DB session
        (because the background task opens its own session, not the request session)
      - ``fleetmule_core.services.mvr_service.get_mvr_service`` → mock MVR service with
        ``get_order_status`` returning the simulated TazWorks status response
      - ``fleetmule_core.integrations.s3.get_s3_service`` → mock S3 (for PDF upload)
      - ``fleetmule_core.services.notification_service.notify_screening_complete``
    """

    @pytest.mark.asyncio
    async def test_order_completed_updates_status_and_attaches_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """order.completed → mvr_status='clear', EntityDocument created, doc_id set."""
        carrier = await _make_carrier(db, usdot="TWH100001")
        driver = await _make_driver_with_mvr_order(db, carrier.id)

        mock_mvr = MagicMock()
        mock_mvr.get_order_status = AsyncMock(return_value=_MOCK_STATUS_COMPLETE)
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
                _TAZWORKS_WEBHOOK_URL,
                json=_COMPLETE_PAYLOAD,
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

        await db.refresh(driver)
        assert driver.mvr_status == "clear"
        assert driver.mvr_report_document_id is not None

        # Verify EntityDocument
        result = await db.execute(
            select(EntityDocument).where(
                EntityDocument.entity_id == driver.id,
                EntityDocument.document_type == "Pre-hire MVR report",
            )
        )
        doc = result.scalars().one_or_none()
        assert doc is not None
        assert doc.document_type == "Pre-hire MVR report"
        assert doc.id == driver.mvr_report_document_id

        # Verify EntityDocumentFile
        file_result = await db.execute(
            select(EntityDocumentFile).where(EntityDocumentFile.document_id == doc.id)
        )
        doc_file = file_result.scalars().one_or_none()
        assert doc_file is not None
        assert doc_file.mime_type == "application/pdf"
        assert doc_file.is_primary is True
        assert doc_file.filename.startswith("MVR_")

    @pytest.mark.asyncio
    async def test_order_completed_idempotent_no_duplicate_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Re-delivering the same order.completed event must NOT create a second document."""
        idem_order_guid = "b2c3d4e5-f6a7-8901-bcde-f12345678901"
        carrier = await _make_carrier(db, usdot="TWH100002")
        driver = await _make_driver_with_mvr_order(
            db, carrier.id, order_id=idem_order_guid, last_name="IdempDriver"
        )

        payload = _tw_event_payload("order.completed", idem_order_guid)

        mock_mvr = MagicMock()
        mock_mvr.get_order_status = AsyncMock(
            return_value={
                "orderDetail": {
                    "status": "complete",
                    "reportUrl": "https://tazworks.example/report/idem",
                }
            }
        )
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=_FAKE_PDF)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        # First delivery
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
            resp1 = await client.post(_TAZWORKS_WEBHOOK_URL, json=payload)
        assert resp1.status_code == 200

        await db.refresh(driver)
        first_doc_id = driver.mvr_report_document_id
        assert first_doc_id is not None

        # Second delivery (re-delivery / idempotency)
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
            resp2 = await client.post(_TAZWORKS_WEBHOOK_URL, json=payload)
        assert resp2.status_code == 200

        await db.refresh(driver)
        # Document ID must be unchanged — no second attach
        assert driver.mvr_report_document_id == first_doc_id

        # Only one EntityDocument row should exist for this driver
        result = await db.execute(
            select(EntityDocument).where(
                EntityDocument.entity_id == driver.id,
                EntityDocument.document_type == "Pre-hire MVR report",
            )
        )
        all_docs = result.scalars().all()
        assert len(all_docs) == 1

    @pytest.mark.asyncio
    async def test_order_search_completed_does_not_attach_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """order.search.completed is ignored — no background task, no DB changes."""
        search_order_guid = "c3d4e5f6-a7b8-9012-cdef-123456789012"
        carrier = await _make_carrier(db, usdot="TWH100003")
        driver = await _make_driver_with_mvr_order(
            db, carrier.id, order_id=search_order_guid, last_name="SearchDriver"
        )

        resp = await client.post(
            _TAZWORKS_WEBHOOK_URL,
            json=_tw_event_payload("order.search.completed", search_order_guid),
        )

        assert resp.status_code == 200

        await db.refresh(driver)
        # mvr_status must be unchanged (still "pending" from fixture)
        assert driver.mvr_status == "pending"
        assert driver.mvr_report_document_id is None

    @pytest.mark.asyncio
    async def test_unknown_order_guid_returns_200_noop(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Background task finds no driver → 200, no DB changes."""
        unknown_guid = "d4e5f6a7-b8c9-0123-defa-234567890123"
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
                _TAZWORKS_WEBHOOK_URL,
                json=_tw_event_payload("order.completed", unknown_guid),
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_order_completed_pdf_fetch_failure_is_nonfatal(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """If get_order_report_pdf raises, the webhook still returns 200 and updates mvr_status."""
        pdf_fail_guid = "e5f6a7b8-c9d0-1234-efab-345678901234"
        carrier = await _make_carrier(db, usdot="TWH100004")
        driver = await _make_driver_with_mvr_order(
            db, carrier.id, order_id=pdf_fail_guid, last_name="PdfFailDriver"
        )

        mock_mvr = MagicMock()
        mock_mvr.get_order_status = AsyncMock(
            return_value={"orderDetail": {"status": "complete"}}
        )
        mock_mvr.get_order_report_pdf = AsyncMock(
            side_effect=RuntimeError("PDF fetch error")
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
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                _TAZWORKS_WEBHOOK_URL,
                json=_tw_event_payload("order.completed", pdf_fail_guid),
            )

        assert resp.status_code == 200

        await db.refresh(driver)
        # Status must be updated even if PDF fetch failed
        assert driver.mvr_status == "clear"
        # But no document should be attached
        assert driver.mvr_report_document_id is None

    @pytest.mark.asyncio
    async def test_order_completed_no_resource_path_returns_200_noop(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """order.completed with unrecognizable resourcePath → 200, no background task."""
        resp = await client.post(
            _TAZWORKS_WEBHOOK_URL,
            json={
                "version": 1,
                "event": "order.completed",
                "resourceGuid": "some-guid",
                "resourcePath": "/clients/abc/WRONG/xyz",
                "timestamp": 1580153480,
            },
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_order_completed_unauthenticated_endpoint(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Webhook endpoint is unauthenticated — no bearer token needed.

        Confirms the endpoint is accessible without auth while still correctly
        processing an order.completed notification.
        """
        noauth_guid = "f6a7b8c9-d0e1-2345-fabc-456789012345"
        carrier = await _make_carrier(db, usdot="TWH100005")
        driver = await _make_driver_with_mvr_order(
            db,
            carrier.id,
            order_id=noauth_guid,
            last_name="NoAuthDriver",
        )

        mock_mvr = MagicMock()
        mock_mvr.get_order_status = AsyncMock(return_value=_MOCK_STATUS_COMPLETE)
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
            # No Authorization header — endpoint must still succeed
            resp = await client.post(
                _TAZWORKS_WEBHOOK_URL,
                json=_tw_event_payload("order.completed", noauth_guid),
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

        await db.refresh(driver)
        assert driver.mvr_status == "clear"
        assert driver.mvr_report_document_id is not None
