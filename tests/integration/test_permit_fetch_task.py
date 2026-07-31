"""Integration tests for the ``fetch_full_inventory`` worker (permit_sync).

Drives the async implementation ``_fetch_full_inventory`` directly (bypassing the
Celery/run_async wrapper) with:

* ``get_async_db`` patched to yield the test transaction (same pattern as
  tests/integration/test_permit_automation_task.py),
* the portal client stubbed via ``_get_portal_client`` so no browser/HTTP session
  is opened (a plain object is not a ``BaseHTTPPermitClient`` → ensure_session is
  skipped),
* ``attach_permit_document`` patched so no S3 upload happens.

Covers the success path (snapshot + match + document), the missing-config
failure path, and cooperative pre-loop cancellation.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.integrations.permits.http_base import PermitFailureSummary
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
from fleetmule_core.models.credential import ClientCredential
from fleetmule_core.models.driver import Vehicle
from fleetmule_core.models.permit import (
    PermitFetchStatus,
    PermitInventoryFetch,
    PermitPortalVehicle,
    PermitStatus,
    PermitType,
    VehiclePermit,
)
from sqlalchemy import select
from sqlmodel.ext.asyncio.session import AsyncSession

_PATCH_DB = "src.workers.tasks.permit_sync.get_async_db"
_PATCH_GET_CLIENT = "src.workers.tasks.permit_sync._get_portal_client"
_PATCH_GET_BROWSER = "src.workers.tasks.permit_sync._get_browser_automation"
_PATCH_ATTACH = "src.services.permit_document_service.attach_permit_document"

MATCH_VIN = "1HGCM82633A123456"


class _FakePortalClient:
    """Stand-in portal client exposing list_vehicles + get_permit_document.

    Deliberately NOT a subclass of BaseHTTPPermitClient so the worker skips the
    ensure_session() login branch.
    """

    def __init__(self, vehicles: list[dict], doc_bytes: bytes | None = b"%PDF-1.4"):
        self._vehicles = vehicles
        self._doc_bytes = doc_bytes
        self.list_calls = 0
        self.doc_calls: list[tuple] = []

    async def list_vehicles(self):
        self.list_calls += 1
        return self._vehicles

    async def get_permit_document(self, vin, unit_number=None):
        self.doc_calls.append((vin, unit_number))
        return self._doc_bytes


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


async def _create_carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(
        name="Fetch Task Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


async def _create_config_and_credential(
    db: AsyncSession, carrier_id: int
) -> CarrierPermitConfig:
    credential = ClientCredential(
        client_id=carrier_id,
        portal_name="kentucky_permit_portal",
        username="ky_user",
        password="ky_pass",
    )
    await credential.save(db)
    config = CarrierPermitConfig(
        client_id=carrier_id,
        permit_type=PermitType.kentucky,
        credential_id=credential.id,
        is_active=True,
        config_data={},
    )
    await config.save(db)
    return config


async def _create_fetch(
    db: AsyncSession,
    carrier_id: int,
    *,
    cancel_requested: bool = False,
) -> PermitInventoryFetch:
    fetch = PermitInventoryFetch(
        client_id=carrier_id,
        permit_type=PermitType.kentucky,
        status=PermitFetchStatus.pending,
        cancel_requested=cancel_requested,
        notify_on_complete=False,
    )
    await fetch.save(db)
    return fetch


def _db_ctx(db: AsyncSession):
    @asynccontextmanager
    async def mock_get_async_db():
        yield db

    return mock_get_async_db


def _second_session_ctx(db: AsyncSession):
    """``get_async_db`` stand-in yielding a *distinct* session, as in production.

    The worker's reconnect path only helps if the retry lands on a session other
    than the one that died, so tests of it can't reuse the caller's session.
    Bound to the same connection to stay inside the test transaction.
    """

    @asynccontextmanager
    async def mock_get_async_db():
        other = AsyncSession(bind=await db.connection(), expire_on_commit=False)
        try:
            yield other
        finally:
            await other.close()

    return mock_get_async_db


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestFetchFullInventorySuccess:
    async def test_snapshots_all_units_and_downloads_matched_doc(self, db):
        """Two portal units, one matching a local vehicle → completed run with a
        snapshot row per unit, a synced VehiclePermit + document for the match."""
        carrier = await _create_carrier(db, "FT000001")
        await _create_config_and_credential(db, carrier.id)
        vehicle = Vehicle(
            client_id=carrier.id, unit_number="T-1", type="tractor", vin=MATCH_VIN
        )
        await vehicle.save(db)
        fetch = await _create_fetch(db, carrier.id)

        portal_client = _FakePortalClient(
            vehicles=[
                {"VIN": MATCH_VIN, "UnitNumber": "T-1", "MakeDescription": "Kenworth"},
                {"VIN": "2FMDK3GC4BB222222", "UnitNumber": "T-2", "Make": "Volvo"},
            ]
        )

        from src.workers.tasks.permit_sync import _fetch_full_inventory

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_CLIENT, return_value=portal_client),
            patch(_PATCH_GET_BROWSER, return_value=None),
            patch(
                _PATCH_ATTACH,
                new_callable=AsyncMock,
                return_value=SimpleNamespace(id=999),
            ) as mock_attach,
        ):
            result = await _fetch_full_inventory(
                fetch.id, carrier.id, "kentucky", user_id=None
            )

        assert result["success"] is True
        assert result["total"] == 2
        assert result["matched"] == 1
        assert result["documents"] == 1

        await db.refresh(fetch)
        assert fetch.status == PermitFetchStatus.completed
        assert fetch.total_count == 2
        assert fetch.matched_count == 1
        assert fetch.document_count == 1
        assert fetch.completed_at is not None

        # One snapshot row per portal unit.
        snap = (
            (
                await db.execute(
                    select(PermitPortalVehicle).where(
                        PermitPortalVehicle.fetch_id == fetch.id
                    )
                )
            )
            .scalars()
            .all()
        )
        assert len(snap) == 2
        by_vin = {s.vin: s for s in snap}
        assert by_vin[MATCH_VIN].is_matched is True
        assert by_vin[MATCH_VIN].matched_vehicle_id == vehicle.id
        assert by_vin[MATCH_VIN].document_id == 999
        assert by_vin[MATCH_VIN].make == "Kenworth"
        assert by_vin["2FMDK3GC4BB222222"].is_matched is False
        assert by_vin["2FMDK3GC4BB222222"].matched_vehicle_id is None

        # A synced VehiclePermit was upserted for the matched vehicle.
        permit = (
            (
                await db.execute(
                    select(VehiclePermit).where(VehiclePermit.vehicle_id == vehicle.id)
                )
            )
            .scalars()
            .first()
        )
        assert permit is not None
        assert permit.status == PermitStatus.synced

        # The document was attached exactly once (for the matched unit only).
        mock_attach.assert_awaited_once()
        assert portal_client.doc_calls == [(MATCH_VIN, "T-1")]

    async def test_dedupes_repeated_portal_units(self, db):
        """A unit returned twice by the portal is snapshotted (and downloaded) once."""
        carrier = await _create_carrier(db, "FT000002")
        await _create_config_and_credential(db, carrier.id)
        vehicle = Vehicle(
            client_id=carrier.id, unit_number="T-1", type="tractor", vin=MATCH_VIN
        )
        await vehicle.save(db)
        fetch = await _create_fetch(db, carrier.id)

        portal_client = _FakePortalClient(
            vehicles=[
                {"VIN": MATCH_VIN, "UnitNumber": "T-1"},
                {"VIN": MATCH_VIN.lower(), "UnitNumber": "T-1 (dup)"},
            ]
        )

        from src.workers.tasks.permit_sync import _fetch_full_inventory

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_CLIENT, return_value=portal_client),
            patch(_PATCH_GET_BROWSER, return_value=None),
            patch(
                _PATCH_ATTACH,
                new_callable=AsyncMock,
                return_value=SimpleNamespace(id=1),
            ),
        ):
            result = await _fetch_full_inventory(
                fetch.id, carrier.id, "kentucky", user_id=None
            )

        assert result["total"] == 1
        assert result["matched"] == 1
        assert portal_client.doc_calls == [(MATCH_VIN, "T-1")]


class TestFetchFullInventoryFailure:
    async def test_no_active_config_marks_failed(self, db):
        """A fetch with no active permit config lands in the failed state."""
        carrier = await _create_carrier(db, "FT000003")
        # No config created.
        fetch = await _create_fetch(db, carrier.id)

        from src.workers.tasks.permit_sync import _fetch_full_inventory

        with patch(_PATCH_DB, _db_ctx(db)):
            result = await _fetch_full_inventory(
                fetch.id, carrier.id, "kentucky", user_id=None
            )

        assert result["success"] is False
        await db.refresh(fetch)
        assert fetch.status == PermitFetchStatus.failed
        # The run stores a structured, user-facing failure the UI renders in its
        # permit failure modal.
        assert fetch.failure_summary
        assert fetch.failure_summary["category"] == "not_configured"
        assert fetch.failure_summary["suggested_action"]
        assert fetch.error_message == fetch.failure_summary["title"]

    async def test_portal_exception_is_not_surfaced_raw(self, db):
        """A raw portal/automation exception never reaches the user-facing copy."""
        carrier = await _create_carrier(db, "FT000009")
        await _create_config_and_credential(db, carrier.id)
        fetch = await _create_fetch(db, carrier.id)

        raw = "TOTP code input not found on attempt 3"

        class _ExplodingClient(_FakePortalClient):
            async def list_vehicles(self):
                raise RuntimeError(raw)

        portal_client = _ExplodingClient(vehicles=[])

        from src.workers.tasks.permit_sync import _fetch_full_inventory

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_CLIENT, return_value=portal_client),
        ):
            result = await _fetch_full_inventory(
                fetch.id, carrier.id, "kentucky", user_id=None
            )

        assert result["success"] is False
        await db.refresh(fetch)
        assert fetch.status == PermitFetchStatus.failed
        summary = fetch.failure_summary
        assert summary
        # Headline, body and action are curated copy; the exception text is kept
        # only as evidence for support.
        assert raw not in fetch.error_message
        assert raw not in summary["title"]
        assert raw not in summary["detail"]
        assert raw in summary["evidence"]["raw_error"]
        assert summary["portal_issue"]

    async def test_portal_side_failure_reads_as_a_portal_outage(self, db):
        """A portal-caused run failure blames the portal, not us, and says retry.

        ``error_message`` is the one line the settings banner and the "fetch
        done" notification show. For a portal-side failure the step-level title
        ("could not read the inventory") reads like a Fleetmule bug, so the
        portal-issue line is what gets persisted; the full title and detail stay
        in ``failure_summary`` for the modal.
        """
        carrier = await _create_carrier(db, "FT000011")
        config = await _create_config_and_credential(db, carrier.id)
        fetch = await _create_fetch(db, carrier.id)

        class _ExplodingClient(_FakePortalClient):
            async def list_vehicles(self):
                raise RuntimeError("portal returned a 502")

        from src.workers.tasks.permit_sync import _fetch_full_inventory

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_CLIENT, return_value=_ExplodingClient(vehicles=[])),
        ):
            await _fetch_full_inventory(fetch.id, carrier.id, "kentucky", user_id=None)

        await db.refresh(fetch)
        assert fetch.error_message == (
            "The Kentucky KYU portal did not return the vehicle list "
            "— please try again later."
        )
        # The specifics are still there for the modal.
        assert (
            fetch.failure_summary["title"]
            == "Could not read the Kentucky KYU inventory"
        )

        # The settings banner reads off the config, so it says the same thing.
        await db.refresh(config)
        assert config.last_sync_error == fetch.error_message


class TestFetchFullInventoryCancellation:
    async def test_precancel_before_login_marks_cancelled(self, db):
        """cancel_requested set before the run → cancelled, list_vehicles never called."""
        carrier = await _create_carrier(db, "FT000004")
        await _create_config_and_credential(db, carrier.id)
        fetch = await _create_fetch(db, carrier.id, cancel_requested=True)

        portal_client = _FakePortalClient(vehicles=[{"VIN": MATCH_VIN}])

        from src.workers.tasks.permit_sync import _fetch_full_inventory

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_CLIENT, return_value=portal_client),
            patch(_PATCH_GET_BROWSER, return_value=None),
        ):
            result = await _fetch_full_inventory(
                fetch.id, carrier.id, "kentucky", user_id=None
            )

        assert result["status"] == "cancelled"
        assert portal_client.list_calls == 0
        await db.refresh(fetch)
        assert fetch.status == PermitFetchStatus.cancelled
        # No snapshot rows were written.
        snap = (
            (
                await db.execute(
                    select(PermitPortalVehicle).where(
                        PermitPortalVehicle.fetch_id == fetch.id
                    )
                )
            )
            .scalars()
            .all()
        )
        assert snap == []


class TestTerminalWriteSurvivesDroppedConnection:
    """A portal run outlives its DB connection; the write that records the
    outcome must not be the thing that loses it."""

    async def test_failure_is_recorded_when_the_connection_died(self, db):
        """A dead connection on the failure write is retried on a fresh session.

        The worker holds one connection for the whole task while the portal
        login/listing runs for minutes, so the terminal write is the one that
        discovers the connection is gone. Before this was handled, the
        ``InterfaceError`` replaced the portal's own failure with a raw
        SQLAlchemy dump — and left the job showing "in progress".
        """
        from sqlalchemy.exc import InterfaceError

        from src.workers.tasks.permit_sync import _finalize_failed

        carrier = await _create_carrier(db, "FT000010")
        fetch = await _create_fetch(db, carrier.id)
        fetch.status = PermitFetchStatus.in_progress
        await fetch.save(db)

        failure = PermitFailureSummary(
            title="Kentucky login could not finish single sign-on",
            detail="Sign-in was accepted but the SSO redirect never finished.",
            category="sso_incomplete",
            suggested_action="Retry in a minute.",
        )

        real_save = PermitInventoryFetch.save
        saves = []

        async def _die_on_first_save(self, session):
            saves.append(session)
            if len(saves) == 1:
                raise InterfaceError(
                    "UPDATE permit_inventory_fetches SET status=$1",
                    {},
                    Exception("connection is closed"),
                )
            return await real_save(self, session)

        with (
            patch(_PATCH_DB, _second_session_ctx(db)),
            patch.object(PermitInventoryFetch, "save", _die_on_first_save),
        ):
            result = await _finalize_failed(db, fetch, failure, "Kentucky KYU")

        assert result["error"] == "sso_incomplete"
        # Retried, and on a different session than the one that died.
        assert len(saves) == 2
        assert saves[1] is not saves[0]

        # The instance stays usable after the retry — callers read it for the
        # completion alert and the next progress write.
        assert fetch.status == PermitFetchStatus.failed
        assert fetch.error_message == failure.title

        # Re-read from the database (not the identity map) — the point of the
        # retry is that the row itself carries the outcome.
        await db.refresh(fetch)
        assert fetch.status == PermitFetchStatus.failed
        assert fetch.completed_at is not None
        # The portal's own failure survived, not the database error.
        assert fetch.error_message == failure.title
        assert fetch.failure_summary["category"] == "sso_incomplete"
        assert "connection is closed" not in (fetch.error_message or "")


pytestmark = pytest.mark.asyncio
