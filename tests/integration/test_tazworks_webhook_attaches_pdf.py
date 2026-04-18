"""Integration tests for POST /api/v1/webhooks/tazworks — PDF attach flow.

Verifies that on a "complete" TazWorks postback:
  - driver.mvr_status is updated to "clear"
  - An EntityDocument row is created with document_type="MVR Report"
  - An EntityDocumentFile row links to it with mime_type="application/pdf"
  - driver.mvr_report_document_id is set
  - Idempotency: a second identical postback does NOT create a duplicate document

The tazworks webhook endpoint is unauthenticated (no bearer token required).
All external calls (TazWorks API, S3) are mocked.
"""

from __future__ import annotations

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
_ORDER_GUID = "ORDER-GUID-XYZ"
_TAZWORKS_WEBHOOK_URL = "/api/v1/webhooks/tazworks"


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


_COMPLETE_PAYLOAD = {
    "orderGuid": _ORDER_GUID,
    "orderStatus": "complete",
    "reportUrl": "https://tazworks.example/report/abc",
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestTazworksWebhookAttachesPdf:
    """POST /api/v1/webhooks/tazworks"""

    @pytest.mark.asyncio
    async def test_complete_webhook_updates_status_and_attaches_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """'complete' postback → mvr_status='clear', EntityDocument created, doc_id set."""
        carrier = await _make_carrier(db, usdot="TWH100001")
        driver = await _make_driver_with_mvr_order(db, carrier.id)

        mock_mvr = MagicMock()
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=_FAKE_PDF)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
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
        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == driver.id,
                EntityDocument.document_type == "MVR Report",
            )
        )
        doc = result.one_or_none()
        assert doc is not None
        assert doc.document_type == "MVR Report"
        assert doc.id == driver.mvr_report_document_id

        # Verify EntityDocumentFile
        file_result = await db.exec(
            select(EntityDocumentFile).where(EntityDocumentFile.document_id == doc.id)
        )
        doc_file = file_result.one_or_none()
        assert doc_file is not None
        assert doc_file.mime_type == "application/pdf"
        assert doc_file.is_primary is True
        assert doc_file.filename.startswith("MVR_")

    @pytest.mark.asyncio
    async def test_complete_webhook_idempotent_no_duplicate_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Re-delivering the same 'complete' webhook must NOT create a second document."""
        carrier = await _make_carrier(db, usdot="TWH100002")
        driver = await _make_driver_with_mvr_order(
            db, carrier.id, order_id="ORDER-GUID-IDEM", last_name="IdempDriver"
        )

        payload = {
            "orderGuid": "ORDER-GUID-IDEM",
            "orderStatus": "complete",
            "reportUrl": "https://tazworks.example/report/idem",
        }

        mock_mvr = MagicMock()
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=_FAKE_PDF)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        # First delivery
        with (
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
        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == driver.id,
                EntityDocument.document_type == "MVR Report",
            )
        )
        all_docs = result.all()
        assert len(all_docs) == 1

    @pytest.mark.asyncio
    async def test_pending_webhook_does_not_attach_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A non-'complete' postback (e.g. pending) must NOT attach a document."""
        carrier = await _make_carrier(db, usdot="TWH100003")
        driver = await _make_driver_with_mvr_order(
            db, carrier.id, order_id="ORDER-PENDING", last_name="PendingDriver"
        )

        resp = await client.post(
            _TAZWORKS_WEBHOOK_URL,
            json={
                "orderGuid": "ORDER-PENDING",
                "orderStatus": "pending",
            },
        )

        assert resp.status_code == 200

        await db.refresh(driver)
        assert driver.mvr_status == "pending"
        assert driver.mvr_report_document_id is None

    @pytest.mark.asyncio
    async def test_unknown_order_guid_returns_200_noop(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Unknown orderGuid → 200 response with no DB changes (idempotent no-op)."""
        resp = await client.post(
            _TAZWORKS_WEBHOOK_URL,
            json={
                "orderGuid": "UNKNOWN-GUID-DOES-NOT-EXIST",
                "orderStatus": "complete",
            },
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_complete_webhook_pdf_fetch_failure_is_nonfatal(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """If get_order_report_pdf raises, the webhook still returns 200 and updates mvr_status."""
        carrier = await _make_carrier(db, usdot="TWH100004")
        driver = await _make_driver_with_mvr_order(
            db, carrier.id, order_id="ORDER-PDF-FAIL", last_name="PdfFailDriver"
        )

        mock_mvr = MagicMock()
        mock_mvr.get_order_report_pdf = AsyncMock(
            side_effect=RuntimeError("PDF fetch error")
        )

        with (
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
                json={
                    "orderGuid": "ORDER-PDF-FAIL",
                    "orderStatus": "complete",
                },
            )

        assert resp.status_code == 200

        await db.refresh(driver)
        # Status must be updated even if PDF fetch failed
        assert driver.mvr_status == "clear"
        # But no document should be attached
        assert driver.mvr_report_document_id is None

    @pytest.mark.asyncio
    async def test_complete_webhook_missing_order_guid_returns_200_noop(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Postback with no orderGuid → 200 with no DB changes."""
        resp = await client.post(
            _TAZWORKS_WEBHOOK_URL,
            json={"orderStatus": "complete"},
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

    @pytest.mark.asyncio
    async def test_complete_webhook_user_fixture_not_required(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Webhook endpoint is unauthenticated — no bearer token needed.

        Confirms the endpoint is accessible without auth while still correctly
        processing a 'complete' postback.
        """
        carrier = await _make_carrier(db, usdot="TWH100005")
        driver = await _make_driver_with_mvr_order(
            db,
            carrier.id,
            order_id="ORDER-NOAUTH-TEST",
            last_name="NoAuthDriver",
        )

        mock_mvr = MagicMock()
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=_FAKE_PDF)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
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
                json={
                    "orderGuid": "ORDER-NOAUTH-TEST",
                    "orderStatus": "complete",
                    "reportUrl": "https://tazworks.example/report/noauth",
                },
            )

        assert resp.status_code == 200
        assert resp.json() == {"status": "received"}

        await db.refresh(driver)
        assert driver.mvr_status == "clear"
        assert driver.mvr_report_document_id is not None
