"""Integration tests for the permit-cancellation worker path (permit_sync).

Drives ``_remove_vehicle`` directly (bypassing the Celery/run_async wrapper),
with ``get_async_db`` patched to yield the test transaction and the portal
client stubbed so no browser opens.

``permit_sync`` is imported lazily rather than at module scope — importing it
at collection time pulls the Celery app in ahead of the suites that configure
the agent stack, and those then fail. The sibling worker tests take the same
precaution.

The behaviour under test is what the user sees *after* the portal says yes: a
cancelled permit has to stop reading as active, or the vehicle's permit tab
still shows a permit the state no longer holds and the renewal sweep re-orders
it.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from unittest.mock import patch

import pytest
from fleetmule_core.integrations.permits.http_base import PermitOperationResult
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
from sqlmodel.ext.asyncio.session import AsyncSession

_PATCH_DB = "src.workers.tasks.permit_sync.get_async_db"
_PATCH_GET_CLIENT = "src.workers.tasks.permit_sync._get_portal_client"
_PATCH_GET_NM = "src.workers.tasks.permit_sync._get_new_mexico_automation"
_PATCH_GET_BROWSER = "src.workers.tasks.permit_sync._get_browser_automation"

VIN = "3AKJHHDR4NSMX8204"


class _FakePortalClient:
    """Portal client stand-in. Not a BaseHTTPPermitClient, so no login runs."""

    def __init__(
        self, result: PermitOperationResult, listing: list[dict] | None = None
    ):
        self._result = result
        self._listing = listing or []
        self.calls: list[tuple] = []

    async def remove_vehicle(self, vin, vehicle_id=""):
        self.calls.append((vin, vehicle_id))
        return self._result

    async def ensure_session(self, **kwargs):
        return None

    async def list_vehicles(self):
        return self._listing


def _ok(message: str = "Permit cancelled.") -> PermitOperationResult:
    return PermitOperationResult(success=True, message=message)


def _remove_vehicle(*args, **kwargs):
    """Call the worker's implementation, importing it only when needed."""
    from src.workers.tasks.permit_sync import _remove_vehicle as impl

    return impl(*args, **kwargs)


def _sync_inventory(*args):
    """Call the worker's inventory sync, importing it only when needed."""
    from src.workers.tasks.permit_sync import _sync_inventory as impl

    return impl(*args)


def _db_ctx(db: AsyncSession):
    @asynccontextmanager
    async def mock_get_async_db():
        yield db

    return mock_get_async_db


async def _setup(
    db: AsyncSession,
    usdot: str,
    *,
    permit_type: PermitType = PermitType.new_mexico,
    permit_status: PermitStatus = PermitStatus.completed,
    vin: str = VIN,
    vehicle_status: VehicleStatus = VehicleStatus.active,
    archived: bool = False,
    with_permit: bool = True,
) -> tuple[Client, Vehicle, VehiclePermit | None]:
    carrier = Client(
        name="Cancel Task Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)

    credential = ClientCredential(
        client_id=carrier.id,
        portal_name=f"{permit_type.value}_permit_portal",
        username="portal_user",
        password="portal_pass",
    )
    await credential.save(db)
    config = CarrierPermitConfig(
        client_id=carrier.id,
        permit_type=permit_type,
        credential_id=credential.id,
        is_active=True,
        config_data={},
    )
    await config.save(db)

    vehicle = Vehicle(
        client_id=carrier.id,
        unit_number="6623",
        vin=vin,
        status=vehicle_status,
        archived_at=datetime.now(UTC) if archived else None,
    )
    await vehicle.save(db)

    permit = None
    if with_permit:
        permit = VehiclePermit(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=permit_type,
            status=permit_status,
        )
        await permit.save(db)

    fetch = PermitInventoryFetch(
        client_id=carrier.id,
        permit_type=permit_type,
        status=PermitFetchStatus.completed,
        notify_on_complete=False,
    )
    await fetch.save(db)
    snapshot = PermitPortalVehicle(
        fetch_id=fetch.id,
        client_id=carrier.id,
        permit_type=permit_type,
        vin=vin,
        unit_number="6623",
    )
    await snapshot.save(db)

    return carrier, vehicle, permit


class TestPermitRecordAfterCancellation:
    @pytest.mark.asyncio
    async def test_successful_cancellation_marks_the_permit_cancelled(
        self, db: AsyncSession
    ):
        carrier, _vehicle, permit = await _setup(db, "9700001")
        fake = _FakePortalClient(_ok())

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=fake),
        ):
            result = await _remove_vehicle(
                carrier.id, PermitType.new_mexico.value, VIN, "", None
            )

        assert result["success"] is True
        await db.refresh(permit)
        assert permit.status == PermitStatus.cancelled

    @pytest.mark.asyncio
    async def test_successful_cancellation_clears_the_inventory_snapshot(
        self, db: AsyncSession
    ):
        carrier, _vehicle, _permit = await _setup(db, "9700002")
        fake = _FakePortalClient(_ok())

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=fake),
        ):
            await _remove_vehicle(
                carrier.id, PermitType.new_mexico.value, VIN, "", None
            )

        from sqlmodel import select

        rows = (
            (
                await db.execute(
                    select(PermitPortalVehicle).where(
                        PermitPortalVehicle.client_id == carrier.id
                    )
                )
            )
            .scalars()
            .all()
        )
        assert rows == []

    @pytest.mark.asyncio
    async def test_a_synced_permit_is_also_cancelled(self, db: AsyncSession):
        carrier, _vehicle, permit = await _setup(
            db, "9700003", permit_status=PermitStatus.synced
        )
        fake = _FakePortalClient(_ok())

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=fake),
        ):
            await _remove_vehicle(
                carrier.id, PermitType.new_mexico.value, VIN, "", None
            )

        await db.refresh(permit)
        assert permit.status == PermitStatus.cancelled

    @pytest.mark.asyncio
    async def test_a_failed_permit_keeps_its_status(self, db: AsyncSession):
        """Rewriting a terminal failure would erase why the permit ended."""
        carrier, _vehicle, permit = await _setup(
            db, "9700004", permit_status=PermitStatus.failed
        )
        fake = _FakePortalClient(_ok())

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=fake),
        ):
            await _remove_vehicle(
                carrier.id, PermitType.new_mexico.value, VIN, "", None
            )

        await db.refresh(permit)
        assert permit.status == PermitStatus.failed

    @pytest.mark.asyncio
    async def test_a_failed_cancellation_leaves_the_permit_active(
        self, db: AsyncSession
    ):
        """The portal said no — the permit is still real and must stay active."""
        carrier, _vehicle, permit = await _setup(db, "9700005")
        fake = _FakePortalClient(
            PermitOperationResult(
                success=False,
                message="No certificate found.",
                error="not_found_on_portal",
            )
        )

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=fake),
        ):
            result = await _remove_vehicle(
                carrier.id, PermitType.new_mexico.value, VIN, "", None
            )

        assert result["success"] is False
        await db.refresh(permit)
        assert permit.status == PermitStatus.completed

    @pytest.mark.asyncio
    async def test_another_carriers_permit_on_the_same_vin_is_untouched(
        self, db: AsyncSession
    ):
        """A VIN can repeat across tenants; cancellation must not cross over."""
        carrier_a, _va, permit_a = await _setup(db, "9700006")
        _carrier_b, _vb, permit_b = await _setup(db, "9700007")
        fake = _FakePortalClient(_ok())

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=fake),
        ):
            await _remove_vehicle(
                carrier_a.id, PermitType.new_mexico.value, VIN, "", None
            )

        await db.refresh(permit_a)
        await db.refresh(permit_b)
        assert permit_a.status == PermitStatus.cancelled
        assert permit_b.status == PermitStatus.completed

    @pytest.mark.asyncio
    async def test_a_permit_for_another_state_is_untouched(self, db: AsyncSession):
        """Cancelling New Mexico must not touch the same vehicle's Oregon permit."""
        carrier, vehicle, nm_permit = await _setup(db, "9700008")
        or_permit = VehiclePermit(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.oregon,
            status=PermitStatus.completed,
        )
        await or_permit.save(db)
        fake = _FakePortalClient(_ok())

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=fake),
        ):
            await _remove_vehicle(
                carrier.id, PermitType.new_mexico.value, VIN, "", None
            )

        await db.refresh(nm_permit)
        await db.refresh(or_permit)
        assert nm_permit.status == PermitStatus.cancelled
        assert or_permit.status == PermitStatus.completed

    @pytest.mark.asyncio
    async def test_a_vin_with_no_matching_vehicle_still_succeeds(
        self, db: AsyncSession
    ):
        """Cancelling a portal unit we hold no vehicle for is a valid cleanup."""
        carrier, _vehicle, permit = await _setup(db, "9700009")
        fake = _FakePortalClient(_ok())

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=fake),
        ):
            result = await _remove_vehicle(
                carrier.id, PermitType.new_mexico.value, "1FUJGLDR5CLBP8834", "", None
            )

        assert result["success"] is True
        await db.refresh(permit)
        assert permit.status == PermitStatus.completed


class TestNewYorkReachesItsAutomation:
    @pytest.mark.asyncio
    async def test_new_york_falls_back_to_the_browser_automation(
        self, db: AsyncSession
    ):
        """NY has no HTTP client; without the browser fallback it never cancels."""
        carrier, _vehicle, permit = await _setup(
            db, "9700010", permit_type=PermitType.new_york
        )
        fake = _FakePortalClient(_ok("HUT/AFC certificate cancelled."))

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=None),
            patch(_PATCH_GET_BROWSER, return_value=fake) as browser,
        ):
            result = await _remove_vehicle(
                carrier.id, PermitType.new_york.value, VIN, "", None
            )

        assert result["success"] is True
        browser.assert_called_once()
        assert fake.calls == [(VIN, "")]
        await db.refresh(permit)
        assert permit.status == PermitStatus.cancelled

    @pytest.mark.asyncio
    async def test_a_portal_with_no_client_at_all_still_reports_cleanly(
        self, db: AsyncSession
    ):
        carrier, _vehicle, _permit = await _setup(db, "9700011")

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=None),
            patch(_PATCH_GET_BROWSER, return_value=None),
        ):
            result = await _remove_vehicle(
                carrier.id, PermitType.new_mexico.value, VIN, "", None
            )

        assert result["success"] is False
        assert "No client" in result["error"]


class TestBookkeepingFailureDoesNotRetryThePortal:
    """A database error after the portal has cancelled must not escape.

    The Celery task retries on any exception, and the portal step is
    irreversible — letting a bookkeeping error propagate would ask the state
    to cancel a second time. The cancellation is reported as the success it
    was, with ``records_updated`` false so the surface can flag the stale row.
    """

    @pytest.mark.asyncio
    async def test_bookkeeping_error_is_swallowed_and_flagged(self, db: AsyncSession):
        carrier, _vehicle, permit = await _setup(db, "9700012")
        fake = _FakePortalClient(_ok())

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=fake),
            patch(
                "src.workers.tasks.permit_sync._mark_permits_cancelled",
                side_effect=RuntimeError("database is gone"),
            ),
        ):
            result = await _remove_vehicle(
                carrier.id, PermitType.new_mexico.value, VIN, "", None
            )

        assert result["success"] is True
        assert result["records_updated"] is False

    @pytest.mark.asyncio
    async def test_a_clean_run_reports_records_updated(self, db: AsyncSession):
        carrier, _vehicle, _permit = await _setup(db, "9700013")
        fake = _FakePortalClient(_ok())

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=fake),
        ):
            result = await _remove_vehicle(
                carrier.id, PermitType.new_mexico.value, VIN, "", None
            )

        assert result["records_updated"] is True

    @pytest.mark.asyncio
    async def test_a_failing_rollback_does_not_escape(self, db: AsyncSession):
        """The rollback is part of the swallowing, so it is swallowed too.

        What sends the handler here is usually a connection that did not
        survive the multi-minute browser call, and rolling back a dead
        connection raises again. That second exception leaves the guard the
        same way an unguarded bookkeeping error would — into Celery's retry,
        and back to a portal that has already irreversibly cancelled.
        """
        carrier, _vehicle, _permit = await _setup(db, "9700015")
        fake = _FakePortalClient(_ok())

        async def _dead_rollback():
            raise RuntimeError("connection already closed")

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=fake),
            patch(
                "src.workers.tasks.permit_sync._mark_permits_cancelled",
                side_effect=RuntimeError("database is gone"),
            ),
            patch.object(db, "rollback", _dead_rollback),
        ):
            result = await _remove_vehicle(
                carrier.id, PermitType.new_mexico.value, VIN, "", None
            )

        # Returned rather than raised: the portal is not asked a second time.
        assert result["success"] is True
        assert result["records_updated"] is False
        assert len(fake.calls) == 1


class TestInventorySyncDoesNotResurrectACancelledPermit:
    """The two writers of ``permit.status`` must not disagree.

    A portal inventory answers "is this vehicle registered", which is not the
    same question as "what is this permit's status". Several states keep
    listing a cancelled vehicle until its term runs out, so an upsert that
    reads the listing as ``synced`` flips the cancel straight back — and the
    cancel path flips it again on the next run. The permit reads as live on
    the vehicle's permit tab and to the renewal sweep, which re-orders the
    permit the carrier deliberately ended.
    """

    @staticmethod
    def _listing(vin: str = VIN) -> list[dict]:
        return [{"VIN": vin, "Guid": "portal-guid-1"}]

    @pytest.mark.asyncio
    async def test_a_cancelled_permit_survives_the_next_sync(self, db: AsyncSession):
        carrier, _vehicle, permit = await _setup(
            db,
            "9700020",
            permit_type=PermitType.kentucky,
            permit_status=PermitStatus.cancelled,
        )

        fake = _FakePortalClient(_ok(), listing=self._listing())
        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_CLIENT, return_value=fake),
            patch("src.workers.tasks.permit_sync._get_cookie_cache", return_value=None),
            patch("src.workers.tasks.permit_sync._release_db", return_value=None),
        ):
            result = await _sync_inventory(carrier.id, PermitType.kentucky.value, None)

        assert result["success"] is True
        await db.refresh(permit)
        assert permit.status == PermitStatus.cancelled

    @pytest.mark.asyncio
    async def test_the_sync_still_refreshes_what_the_listing_does_say(
        self, db: AsyncSession
    ):
        """Preserving the status must not stop the row recording the listing."""
        carrier, _vehicle, permit = await _setup(
            db,
            "9700021",
            permit_type=PermitType.kentucky,
            permit_status=PermitStatus.cancelled,
        )

        fake = _FakePortalClient(_ok(), listing=self._listing())
        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_CLIENT, return_value=fake),
            patch("src.workers.tasks.permit_sync._get_cookie_cache", return_value=None),
            patch("src.workers.tasks.permit_sync._release_db", return_value=None),
        ):
            await _sync_inventory(carrier.id, PermitType.kentucky.value, None)

        await db.refresh(permit)
        assert permit.portal_vehicle_guid == "portal-guid-1"
        assert permit.last_synced_at is not None

    @pytest.mark.asyncio
    async def test_an_active_permit_is_still_marked_synced(self, db: AsyncSession):
        """The guard is scoped: a normal permit still tracks the portal."""
        carrier, _vehicle, permit = await _setup(
            db,
            "9700022",
            permit_type=PermitType.kentucky,
            permit_status=PermitStatus.completed,
        )

        fake = _FakePortalClient(_ok(), listing=self._listing())
        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_CLIENT, return_value=fake),
            patch("src.workers.tasks.permit_sync._get_cookie_cache", return_value=None),
            patch("src.workers.tasks.permit_sync._release_db", return_value=None),
        ):
            await _sync_inventory(carrier.id, PermitType.kentucky.value, None)

        await db.refresh(permit)
        assert permit.status == PermitStatus.synced

    @pytest.mark.asyncio
    async def test_cancel_then_sync_then_cancel_is_stable(self, db: AsyncSession):
        """Walk the loop the two writers would otherwise ping-pong around."""
        carrier, _vehicle, permit = await _setup(
            db,
            "9700023",
            permit_type=PermitType.kentucky,
            permit_status=PermitStatus.synced,
        )

        fake = _FakePortalClient(_ok(), listing=self._listing())
        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=fake),
            patch("src.workers.tasks.permit_sync._get_cookie_cache", return_value=None),
            patch("src.workers.tasks.permit_sync._release_db", return_value=None),
        ):
            await _remove_vehicle(
                carrier.id, PermitType.kentucky.value, VIN, "portal-guid-1", None
            )
            await db.refresh(permit)
            assert permit.status == PermitStatus.cancelled

            # The portal goes on listing the vehicle until its term ends.
            await _sync_inventory(carrier.id, PermitType.kentucky.value, None)

        await db.refresh(permit)
        assert permit.status == PermitStatus.cancelled


class TestInventorySyncMatchesInServiceUnitsOnly:
    """The scheduled sync matches the portal against in-service units only.

    ``_fetch_full_inventory``'s half of this narrowing is covered in
    ``test_permit_fetch_task``. This is the other writer — the one that runs on
    a schedule per carrier — where a portal row naming a truck the carrier had
    retired used to mint a synced ``VehiclePermit`` for a unit nobody drives.
    """

    @staticmethod
    def _listing(vin: str = VIN) -> list[dict]:
        return [{"VIN": vin, "Guid": "portal-guid-1"}]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("vehicle_status", "archived"),
        [
            (VehicleStatus.inactive, False),
            (VehicleStatus.maintenance, False),
            (VehicleStatus.out_of_service, False),
            (VehicleStatus.active, True),
        ],
        ids=["inactive", "maintenance", "out-of-service", "archived"],
    )
    async def test_a_unit_the_carrier_does_not_run_mints_no_permit(
        self, db: AsyncSession, vehicle_status: VehicleStatus, archived: bool
    ):
        carrier, _vehicle, _permit = await _setup(
            db,
            f"97001{int(archived)}{vehicle_status.value[:2]}",
            permit_type=PermitType.kentucky,
            vehicle_status=vehicle_status,
            archived=archived,
            with_permit=False,
        )

        fake = _FakePortalClient(_ok(), listing=self._listing())
        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_CLIENT, return_value=fake),
            patch("src.workers.tasks.permit_sync._get_cookie_cache", return_value=None),
            patch("src.workers.tasks.permit_sync._release_db", return_value=None),
        ):
            result = await _sync_inventory(carrier.id, PermitType.kentucky.value, None)

        # The portal really does list the unit — that is the only signal the
        # carrier is still enrolled — but it is no longer a match.
        assert result["success"] is True
        assert result["total_portal"] == 1
        assert result["synced"] == 0

        from sqlmodel import select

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

    @pytest.mark.asyncio
    async def test_an_in_service_unit_is_still_synced(self, db: AsyncSession):
        """The narrowing is scoped: the sync still tracks what the fleet runs."""
        carrier, vehicle, _permit = await _setup(
            db,
            "9700124",
            permit_type=PermitType.kentucky,
            with_permit=False,
        )

        fake = _FakePortalClient(_ok(), listing=self._listing())
        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_CLIENT, return_value=fake),
            patch("src.workers.tasks.permit_sync._get_cookie_cache", return_value=None),
            patch("src.workers.tasks.permit_sync._release_db", return_value=None),
        ):
            result = await _sync_inventory(carrier.id, PermitType.kentucky.value, None)

        assert result["synced"] == 1

        from sqlmodel import select

        permit = (
            (
                await db.execute(
                    select(VehiclePermit).where(VehiclePermit.client_id == carrier.id)
                )
            )
            .scalars()
            .one()
        )
        assert permit.vehicle_id == vehicle.id
        assert permit.status == PermitStatus.synced

    @pytest.mark.asyncio
    async def test_a_permit_on_a_retired_unit_stops_being_refreshed(
        self, db: AsyncSession
    ):
        """A row the bug already minted is left alone rather than re-stamped.

        Nothing retires it — that would need a backfill — but the sync stops
        pretending it is still tracking a truck the carrier has taken off the
        road, so ``last_synced_at`` freezes instead of advancing nightly.
        """
        carrier, _vehicle, permit = await _setup(
            db,
            "9700125",
            permit_type=PermitType.kentucky,
            permit_status=PermitStatus.synced,
            vehicle_status=VehicleStatus.inactive,
        )
        assert permit is not None
        last_synced_before = permit.last_synced_at

        fake = _FakePortalClient(_ok(), listing=self._listing())
        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_CLIENT, return_value=fake),
            patch("src.workers.tasks.permit_sync._get_cookie_cache", return_value=None),
            patch("src.workers.tasks.permit_sync._release_db", return_value=None),
        ):
            result = await _sync_inventory(carrier.id, PermitType.kentucky.value, None)

        assert result["synced"] == 0
        await db.refresh(permit)
        assert permit.last_synced_at == last_synced_before
        assert permit.portal_vehicle_guid is None


class TestUnsupportedClientFailsCleanly:
    @pytest.mark.asyncio
    async def test_a_client_without_a_cancel_flow_is_refused(self, db: AsyncSession):
        """An AttributeError here would be retried against a live portal."""
        carrier, _vehicle, permit = await _setup(db, "9700014")

        class _NoCancel:
            """Stands in for a browser automation that only verifies logins."""

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=None),
            patch(_PATCH_GET_BROWSER, return_value=_NoCancel()),
        ):
            result = await _remove_vehicle(
                carrier.id, PermitType.new_mexico.value, VIN, "", None
            )

        assert result["success"] is False
        assert "No client" in result["error"]
        await db.refresh(permit)
        assert permit.status == PermitStatus.completed


class TestAVinStoredUnnormalizedStillMatches:
    """The VIN the caller sends is normalized; the one on the row is not.

    The endpoint upper-cases and strips the VIN before dispatch, but nothing
    validates ``vehicles.vin`` or ``permit_portal_vehicles.vin`` on write. An
    exact comparison therefore cancels with the state and then quietly fails
    to mark the permit cancelled — and the renewal sweep, which selects on
    exactly that status, re-orders and re-charges the permit the carrier just
    cancelled.
    """

    @pytest.mark.asyncio
    async def test_a_padded_lowercase_vin_is_still_marked_cancelled(
        self, db: AsyncSession
    ):
        carrier, _vehicle, permit = await _setup(db, "9700020", vin=f"  {VIN.lower()} ")
        fake = _FakePortalClient(_ok())

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=fake),
        ):
            result = await _remove_vehicle(
                carrier.id, PermitType.new_mexico.value, VIN, "", None
            )

        assert result["success"] is True
        assert result["records_updated"] is True
        await db.refresh(permit)
        assert permit.status == PermitStatus.cancelled

    @pytest.mark.asyncio
    async def test_a_padded_vin_still_leaves_another_carrier_alone(
        self, db: AsyncSession
    ):
        """Normalizing must not widen the match past the carrier."""
        carrier, _v, permit = await _setup(db, "9700021", vin=f" {VIN.lower()}")
        other, _ov, other_permit = await _setup(db, "9700022", vin=VIN)
        fake = _FakePortalClient(_ok())

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=fake),
        ):
            await _remove_vehicle(
                carrier.id, PermitType.new_mexico.value, VIN, "", None
            )

        await db.refresh(permit)
        await db.refresh(other_permit)
        assert permit.status == PermitStatus.cancelled
        assert other_permit.status == PermitStatus.completed


class TestAnUnclassifiedFailureIsNotCalledHarmless:
    """What the operator is told turns on whether the portal was reached.

    Both surfaces read this payload and act on it. "Try again" after a
    cancellation that may already have landed is how a re-bought permit gets
    cancelled a second time, so the ambiguous case must say so instead.
    """

    @pytest.mark.asyncio
    async def test_a_browser_timeout_reports_an_unknown_outcome(self, db: AsyncSession):
        carrier, _vehicle, permit = await _setup(db, "9700030")

        class _TimingOutClient(_FakePortalClient):
            async def remove_vehicle(self, vin, vehicle_id=""):
                raise TimeoutError("page.wait_for_selector timed out")

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=_TimingOutClient(_ok())),
        ):
            result = await _remove_vehicle(
                carrier.id, PermitType.new_mexico.value, VIN, "", None
            )

        assert result["success"] is False
        assert result["failure"]["retry_eligible"] is False
        assert "unknown" in result["message"].lower()
        assert "state portal" in result["failure"]["suggested_action"].lower()
        # The permit is untouched: we do not know what the portal did.
        await db.refresh(permit)
        assert permit.status == PermitStatus.completed

    @pytest.mark.asyncio
    async def test_a_failure_before_the_portal_says_nothing_was_sent(self):
        from src.workers.tasks.permit_sync import _unknown_cancellation_outcome

        result = _unknown_cancellation_outcome(portal_call_attempted=False)

        assert "unchanged" in result["message"]
        assert "Try again" in result["failure"]["suggested_action"]

    @pytest.mark.asyncio
    async def test_the_flag_is_set_before_the_portal_call_not_after(
        self, db: AsyncSession
    ):
        """The window that matters is the await never returning.

        Setting the flag after the call would report "nothing was sent" for
        exactly the failure this exists to describe.
        """
        carrier, _vehicle, _permit = await _setup(db, "9700031")
        progress: dict[str, bool] = {"portal_call_attempted": False}

        class _HangingClient(_FakePortalClient):
            async def remove_vehicle(self, vin, vehicle_id=""):
                assert progress["portal_call_attempted"] is True
                raise RuntimeError("connection lost mid-wizard")

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_NM, return_value=None),
            patch(_PATCH_GET_CLIENT, return_value=_HangingClient(_ok())),
        ):
            await _remove_vehicle(
                carrier.id,
                PermitType.new_mexico.value,
                VIN,
                "",
                None,
                progress=progress,
            )

        assert progress["portal_call_attempted"] is True


class TestTheCancelTaskNeverRetriesItself:
    """Celery's retry cannot tell "never reached the portal" from "may have"."""

    def test_the_task_declares_no_retries(self):
        from src.workers.tasks.permit_sync import remove_vehicle_from_portal

        assert remove_vehicle_from_portal.max_retries == 0

    def test_no_sibling_permit_task_lost_its_retries(self):
        """The choice is this task's, not a blanket policy — pin the contrast."""
        from src.workers.tasks.permit_sync import sync_permit_inventory

        assert sync_permit_inventory.max_retries != 0
