"""Unit tests for the California CTC structured failure modal.

When the CTC get-document flow fails to sign in (``get_compliance_document``
raises ``RuntimeError`` because the Okta flow never reached the dashboard), the
task must surface a structured ``failure`` summary — with a
"California DMV CTC portal has some issues now" banner — so the frontend shows a
precise modal instead of a generic toast.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
from fleetmule_core.models.credential import ClientCredential
from fleetmule_core.models.driver import Vehicle


async def _setup_ctc(db) -> tuple[Client, Vehicle]:
    carrier = Client(
        name="CTC Modal Test Carrier",
        usdot_number="9222002",
        driver_count=1,
        vehicle_count=1,
        state="CA",
    )
    await carrier.save(db)

    vehicle = Vehicle(
        client_id=carrier.id,
        unit_number="UNIT-CTC-01",
        vin="1XPWD40X1ED215307",
        vehicle_type="tractor",
        status="active",
        year=2021,
        make="Peterbilt",
        model="579",
    )
    await vehicle.save(db)

    credential = ClientCredential(
        client_id=carrier.id,
        portal_name="california_ctc_portal",
        username="ctcuser",
        password="ctcpass",
        totp_secret=None,
    )
    await credential.save(db)

    config = CarrierPermitConfig(
        client_id=carrier.id,
        permit_type="california_ctc",
        credential_id=credential.id,
        is_active=True,
        config_data={},
    )
    await config.save(db)

    return carrier, vehicle


class TestCaliforniaCTCFailureModal:
    """The CTC get-document login failure must carry a structured summary."""

    async def test_login_failure_surfaces_portal_issue_summary(self, db):
        carrier, vehicle = await _setup_ctc(db)

        # The CTC client's login confirmation raises a plain RuntimeError when
        # the Okta flow never reaches the authenticated dashboard.
        ctc_client = AsyncMock()
        ctc_client.get_compliance_document = AsyncMock(
            side_effect=RuntimeError(
                "Login did not reach the CTC Fleet dashboard — the portal "
                "credentials may be invalid or 2FA failed."
            )
        )
        ctc_client_class = MagicMock(return_value=ctc_client)

        captured: dict = {}

        async def fake_save_failure_proof(**kwargs):
            captured.update(kwargs)
            return {
                "success": False,
                "error": kwargs["error"],
                "message": kwargs["message"],
                "failure": kwargs.get("failure"),
            }

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "fleetmule_core.integrations.permits.california_ctc_http.CaliforniaCTCClient",
                ctc_client_class,
            ),
            patch(
                "src.workers.tasks.permit_automation._save_failure_proof",
                new=fake_save_failure_proof,
            ),
        ):
            from src.workers.tasks.permit_automation import _get_document_browser

            result = await _get_document_browser(
                carrier.id, "california_ctc", vehicle.id, user_id=1
            )

        # A structured failure summary must reach _save_failure_proof and the
        # returned dict, so the frontend renders the modal instead of a toast.
        assert result["failure"] is not None
        summary = captured["failure"]
        assert summary is not None
        # Sign-in / portal problems are framed as the state portal's issue.
        assert (
            summary["portal_issue"] == "California DMV CTC portal has some issues now"
        )
        assert summary["category"] == "portal_unavailable"

    async def test_navigation_timeout_degrades_to_modal_without_raw_text(self, db):
        carrier, vehicle = await _setup_ctc(db)

        # A Playwright navigation TimeoutError is NOT a RuntimeError — it must
        # still degrade to a structured modal rather than crashing the task with
        # raw exception text.
        from playwright.async_api import TimeoutError as PlaywrightTimeoutError

        raw = (
            "Page.goto: Timeout 30000ms exceeded.\n"
            "Call log:\n  - navigating to "
            '"https://cleantruckcheck.arb.ca.gov/Fleet/Detail/223138", '
            'waiting until "domcontentloaded"\n'
        )
        ctc_client = AsyncMock()
        ctc_client.get_compliance_document = AsyncMock(
            side_effect=PlaywrightTimeoutError(raw)
        )
        ctc_client_class = MagicMock(return_value=ctc_client)

        captured: dict = {}

        async def fake_save_failure_proof(**kwargs):
            captured.update(kwargs)
            return {
                "success": False,
                "error": kwargs["error"],
                "message": kwargs["message"],
                "failure": kwargs.get("failure"),
            }

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "fleetmule_core.integrations.permits.california_ctc_http.CaliforniaCTCClient",
                ctc_client_class,
            ),
            patch(
                "src.workers.tasks.permit_automation._save_failure_proof",
                new=fake_save_failure_proof,
            ),
        ):
            from src.workers.tasks.permit_automation import _get_document_browser

            # Must NOT raise — the timeout is caught and classified.
            result = await _get_document_browser(
                carrier.id, "california_ctc", vehicle.id, user_id=1
            )

        summary = captured["failure"]
        assert summary is not None
        assert (
            summary["portal_issue"] == "California DMV CTC portal has some issues now"
        )
        # The raw Playwright dump must never reach the user-facing detail.
        assert "Timeout 30000ms" not in summary["detail"]
        assert "Call log" not in summary["detail"]
        assert result["failure"] == summary
