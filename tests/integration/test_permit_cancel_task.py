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
from unittest.mock import patch

import pytest
from fleetmule_core.integrations.permits.http_base import PermitOperationResult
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


def _remove_vehicle(*args):
    """Call the worker's implementation, importing it only when needed."""
    from src.workers.tasks.permit_sync import _remove_vehicle as impl

    return impl(*args)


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
) -> tuple[Client, Vehicle, VehiclePermit]:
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

    vehicle = Vehicle(client_id=carrier.id, unit_number="6623", vin=vin)
    await vehicle.save(db)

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
