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
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.integrations.permits.http_base import PermitFailureSummary
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
from fleetmule_core.models.credential import ClientCredential
from fleetmule_core.models.driver import Vehicle, VehicleStatus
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

    @pytest.mark.parametrize(
        ("status", "archived"),
        [
            (VehicleStatus.inactive, False),
            (VehicleStatus.maintenance, False),
            (VehicleStatus.out_of_service, False),
            (VehicleStatus.active, True),
        ],
        ids=["inactive", "maintenance", "out-of-service", "archived"],
    )
    async def test_a_unit_that_is_not_in_service_is_not_a_match(
        self, db, status, archived
    ):
        """The portal still lists the truck; the fleet no longer runs it.

        Matching it anyway reported the row "in fleet" on a screen whose other
        number (``fleet_tractors_missing``) had already excluded that vehicle,
        and minted a synced ``VehiclePermit`` for a truck the carrier retired.
        """
        carrier = await _create_carrier(db, f"FT10{int(archived)}{status.value[:3]}")
        await _create_config_and_credential(db, carrier.id)
        vehicle = Vehicle(
            client_id=carrier.id,
            unit_number="T-1",
            type="tractor",
            vin=MATCH_VIN,
            status=status,
            archived_at=datetime.now(UTC) if archived else None,
        )
        await vehicle.save(db)
        fetch = await _create_fetch(db, carrier.id)

        portal_client = _FakePortalClient(
            vehicles=[{"VIN": MATCH_VIN, "UnitNumber": "T-1"}]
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
            ) as mock_attach,
        ):
            result = await _fetch_full_inventory(
                fetch.id, carrier.id, "kentucky", user_id=None
            )

        # Still snapshotted — the portal really does list it, and hiding that
        # would lose the only signal that a retired unit is still enrolled.
        assert result["total"] == 1
        assert result["matched"] == 0

        row = (
            (
                await db.execute(
                    select(PermitPortalVehicle).where(
                        PermitPortalVehicle.fetch_id == fetch.id
                    )
                )
            )
            .scalars()
            .one()
        )
        assert row.is_matched is False
        assert row.matched_vehicle_id is None

        # No permit row, and no document fetched for a unit nobody drives.
        permits = (
            (
                await db.execute(
                    select(VehiclePermit).where(VehiclePermit.client_id == carrier.id)
                )
            )
            .scalars()
            .all()
        )
        assert permits == []
        mock_attach.assert_not_awaited()
        assert portal_client.doc_calls == []

    async def test_an_in_service_unit_still_matches_by_unit_number(self, db):
        # The status filter narrows *which* vehicles are candidates; it must not
        # disturb the VIN-then-unit-number fallback itself.
        carrier = await _create_carrier(db, "FT000004")
        await _create_config_and_credential(db, carrier.id)
        vehicle = Vehicle(
            client_id=carrier.id, unit_number="T-9", type="tractor", vin=None
        )
        await vehicle.save(db)
        fetch = await _create_fetch(db, carrier.id)

        portal_client = _FakePortalClient(vehicles=[{"UnitNumber": "t-9"}])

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

        assert result["matched"] == 1

    async def _run_fetch(self, db, carrier_id, portal_rows):
        fetch = await _create_fetch(db, carrier_id)
        portal_client = _FakePortalClient(vehicles=portal_rows)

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
                fetch.id, carrier_id, "kentucky", user_id=None
            )
        rows = (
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
        return result, {r.vin or r.unit_number: r for r in rows}

    async def test_unit_number_does_not_override_a_different_vin(self, db):
        # Same number, different truck: the portal's VIN is not the fleet's.
        carrier = await _create_carrier(db, "FT000005")
        await _create_config_and_credential(db, carrier.id)
        await Vehicle(
            client_id=carrier.id, unit_number="1029", type="tractor", vin=MATCH_VIN
        ).save(db)

        result, rows = await self._run_fetch(
            db, carrier.id, [{"VIN": "4V4NC9EHXLN247358", "UnitNumber": "1029"}]
        )

        assert result["matched"] == 0
        assert rows["4V4NC9EHXLN247358"].matched_vehicle_id is None

    async def test_one_truck_is_not_matched_by_two_portal_rows(self, db):
        # The unit-only row comes first so a first-come claim would take it.
        carrier = await _create_carrier(db, "FT000006")
        await _create_config_and_credential(db, carrier.id)
        vehicle = Vehicle(
            client_id=carrier.id, unit_number="T-1", type="tractor", vin=MATCH_VIN
        )
        await vehicle.save(db)

        result, rows = await self._run_fetch(
            db,
            carrier.id,
            [{"UnitNumber": "T-1"}, {"VIN": MATCH_VIN, "UnitNumber": "OTHER"}],
        )

        assert result["matched"] == 1
        assert rows[MATCH_VIN].matched_vehicle_id == vehicle.id
        assert rows["T-1"].matched_vehicle_id is None

    async def test_shared_unit_number_prefers_the_tractor(self, db):
        carrier = await _create_carrier(db, "FT000007")
        await _create_config_and_credential(db, carrier.id)
        tractor = Vehicle(client_id=carrier.id, unit_number="77", type="tractor")
        await tractor.save(db)
        await Vehicle(client_id=carrier.id, unit_number="77", type="trailer").save(db)

        result, rows = await self._run_fetch(db, carrier.id, [{"UnitNumber": "77"}])

        assert result["matched"] == 1
        assert rows["77"].matched_vehicle_id == tractor.id


class TestFetchDoesNotAccumulatePermitDocuments:
    """ENG-756 — re-running a fetch must not leave a new copy of the permit.

    Runs the real ``attach_permit_document`` (S3 stubbed) so the assertion is
    about what lands in the database, not about how the worker calls it.
    """

    async def test_second_fetch_refreshes_the_same_document(self, db):
        from unittest.mock import MagicMock

        from fleetmule_core.models.document import (
            DocumentStatus,
            EntityDocument,
            EntityDocumentFile,
            EntityType,
        )

        carrier = await _create_carrier(db, "FT000010")
        await _create_config_and_credential(db, carrier.id)
        vehicle = Vehicle(
            client_id=carrier.id, unit_number="T-1", type="tractor", vin=MATCH_VIN
        )
        await vehicle.save(db)

        from src.workers.tasks.permit_sync import _fetch_full_inventory

        for run, doc_bytes in enumerate((b"%PDF-1.4 run one", b"%PDF-1.4 run two"), 1):
            fetch = await _create_fetch(db, carrier.id)
            portal_client = _FakePortalClient(
                vehicles=[{"VIN": MATCH_VIN, "UnitNumber": "T-1"}],
                doc_bytes=doc_bytes,
            )
            with (
                patch(_PATCH_DB, _db_ctx(db)),
                patch(_PATCH_GET_CLIENT, return_value=portal_client),
                patch(_PATCH_GET_BROWSER, return_value=None),
                patch(
                    "src.services.permit_document_service.get_s3_service",
                    lambda: MagicMock(),
                ),
            ):
                result = await _fetch_full_inventory(
                    fetch.id, carrier.id, "kentucky", user_id=None
                )
            assert result["documents"] == 1, f"run {run}"

        docs = (
            (
                await db.execute(
                    select(EntityDocument).where(
                        EntityDocument.client_id == carrier.id,
                        EntityDocument.entity_type == EntityType.vehicle,
                        EntityDocument.entity_id == vehicle.id,
                    )
                )
            )
            .scalars()
            .all()
        )
        assert len(docs) == 1
        assert docs[0].status == DocumentStatus.pending_review

        files = (
            (
                await db.execute(
                    select(EntityDocumentFile).where(
                        EntityDocumentFile.document_id == docs[0].id
                    )
                )
            )
            .scalars()
            .all()
        )
        assert len(files) == 1
        assert files[0].size_bytes == len(b"%PDF-1.4 run two")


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


class TestFetchFullInventoryClosedRow:
    async def test_task_delivered_after_the_row_was_closed_does_nothing(self, db):
        """A task that reaches a worker after its run was already closed (the
        endpoint cancelled it, or the sweeper wrote it off) must not reopen it —
        by then a newer run may own the portal."""
        carrier = await _create_carrier(db, "FT000005")
        await _create_config_and_credential(db, carrier.id)
        fetch = await _create_fetch(db, carrier.id)
        fetch.status = PermitFetchStatus.cancelled
        fetch.cancel_requested = True
        await fetch.save(db)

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


class TestClosedRunStaysClosed:
    """Cancelling returns the portal to "available" in the request, while the
    worker may still be winding down. Nothing it writes afterwards may put the
    run back on screen as active."""

    async def test_progress_write_does_not_reopen_a_cancelled_run(self, db):
        """The worker's periodic progress save still carries ``in_progress`` in
        memory; it must yield to the cancel the endpoint already committed."""
        carrier = await _create_carrier(db, "FT000030")
        fetch = await _create_fetch(db, carrier.id)
        fetch.status = PermitFetchStatus.in_progress
        await fetch.save(db)

        from src.workers.tasks.permit_sync import _save_fetch

        # Endpoint-side cancel lands on a second session, as in production.
        async with AsyncSession(
            bind=await db.connection(), expire_on_commit=False
        ) as other:
            row = await other.get(PermitInventoryFetch, fetch.id)
            row.status = PermitFetchStatus.cancelled
            row.cancel_requested = True
            await row.save(other)

        # Worker writes the progress it accumulated before noticing.
        fetch.processed_count = 5
        with patch(_PATCH_DB, _second_session_ctx(db)):
            await _save_fetch(db, fetch)

        await db.refresh(fetch)
        assert fetch.status == PermitFetchStatus.cancelled
        assert fetch.processed_count == 5

    async def test_failure_yields_to_a_cancel_that_already_closed_the_run(self, db):
        """A login that fails as the operator cancels must not raise a red
        banner for the run they just stopped."""
        carrier = await _create_carrier(db, "FT000031")
        fetch = await _create_fetch(db, carrier.id)
        fetch.status = PermitFetchStatus.cancelled
        fetch.cancel_requested = True
        await fetch.save(db)

        from src.workers.tasks.permit_sync import _finalize_failed

        failure = PermitFailureSummary(
            title="Kentucky KYU login failed",
            detail="The portal rejected the credentials.",
            category="invalid_credentials",
        )
        with patch(_PATCH_DB, _db_ctx(db)):
            result = await _finalize_failed(db, fetch, failure, "Kentucky KYU")

        assert result["status"] == "cancelled"
        await db.refresh(fetch)
        assert fetch.status == PermitFetchStatus.cancelled
        assert fetch.error_message is None
        assert fetch.failure_summary is None


class TestSweepStaleInventoryFetches:
    """The backstop for runs nothing is executing any more.

    Only the task that owns a run moves it out of pending/in_progress, so a task
    that was revoked while queued or whose worker died leaves the row live —
    "Queued…" in the UI and a 409 on every later fetch for that portal.
    """

    async def test_closes_cancel_no_worker_ever_acknowledged(self, db):
        """Queued + cancel_requested, untouched for hours → cancelled."""
        carrier = await _create_carrier(db, "FT000020")
        stale = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.new_mexico,
            status=PermitFetchStatus.pending,
            cancel_requested=True,
            created_at=datetime.now(UTC) - timedelta(days=2),
            updated_at=datetime.now(UTC) - timedelta(days=2),
        )
        await stale.save(db)

        from src.workers.tasks.permit_sync import _sweep_stale_inventory_fetches

        with patch(_PATCH_DB, _db_ctx(db)):
            result = await _sweep_stale_inventory_fetches()

        assert result["swept"] == {"cancel_unacknowledged": 1}
        await db.refresh(stale)
        assert stale.status == PermitFetchStatus.cancelled
        assert stale.completed_at is not None

    async def test_fails_run_whose_worker_died_mid_fetch(self, db):
        """in_progress past the task's own hard time limit → failed, and flagged
        so a late resurrection of the task cannot start a second run."""
        carrier = await _create_carrier(db, "FT000021")
        zombie = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.in_progress,
            started_at=datetime.now(UTC) - timedelta(hours=3),
        )
        await zombie.save(db)

        from src.workers.tasks.permit_sync import _sweep_stale_inventory_fetches

        with patch(_PATCH_DB, _db_ctx(db)):
            result = await _sweep_stale_inventory_fetches()

        assert result["swept"] == {"worker_lost": 1}
        await db.refresh(zombie)
        assert zombie.status == PermitFetchStatus.failed
        assert zombie.failure_summary["category"] == "worker_lost"
        assert zombie.cancel_requested is True

    async def test_startup_sweep_clears_the_run_and_the_portal_banner(self, db):
        """The reconciliation the API runs at startup — what actually clears a
        run that has been sitting on "Cancelling…" since before the deploy.

        Closing the row is only half of "back to normal": the portal card reads
        the config's sync status, so the error the dead run left behind has to
        go with it.
        """
        carrier = await _create_carrier(db, "FT000023")
        config = await _create_config_and_credential(db, carrier.id)
        config.last_sync_status = "failed"
        config.last_sync_error = "Portal login failed: TOTP code input not found"
        await config.save(db)

        stuck = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.pending,
            cancel_requested=True,
            created_at=datetime.now(UTC) - timedelta(days=2),
            updated_at=datetime.now(UTC) - timedelta(days=2),
        )
        await stuck.save(db)

        from src.services.permit_fetch_service import sweep_stale_fetches

        closed = await sweep_stale_fetches(db)

        assert [reason for _f, reason in closed] == ["cancel_unacknowledged"]
        await db.refresh(stuck)
        assert stuck.status == PermitFetchStatus.cancelled
        assert stuck.completed_at is not None
        await db.refresh(config)
        assert config.last_sync_status == "cancelled"
        assert config.last_sync_error is None

        # Idempotent — the beat sweeper running right after finds nothing left.
        assert await sweep_stale_fetches(db) == []

    async def test_leaves_live_and_new_york_runs_alone(self, db):
        """A queued run waiting its turn, one actively fetching, and a NY run
        parked waiting for its CSV email are all untouched."""
        carrier = await _create_carrier(db, "FT000022")
        queued = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.pending,
        )
        await queued.save(db)
        running = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.oregon,
            status=PermitFetchStatus.in_progress,
            started_at=datetime.now(UTC) - timedelta(minutes=20),
        )
        await running.save(db)
        # NY parks in_progress for hours awaiting OSCAR's email — its own
        # timeout sweeper owns it.
        new_york = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.new_york,
            status=PermitFetchStatus.in_progress,
            started_at=datetime.now(UTC) - timedelta(hours=4),
        )
        await new_york.save(db)

        from src.workers.tasks.permit_sync import _sweep_stale_inventory_fetches

        with patch(_PATCH_DB, _db_ctx(db)):
            result = await _sweep_stale_inventory_fetches()

        assert result["swept"] == {}
        for row in (queued, running, new_york):
            await db.refresh(row)
            assert row.status in (
                PermitFetchStatus.pending,
                PermitFetchStatus.in_progress,
            )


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
        # Retried, and on a different session than the one that died: save #1
        # dies, save #2 is the reconnect retry. Save #3 is
        # `_finalize_failed`'s follow-up write of the (here: disabled/no-op)
        # dev-alert result onto the now-terminal row — see
        # `permit_dev_alert_service.report_permit_failure`.
        assert len(saves) == 3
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
