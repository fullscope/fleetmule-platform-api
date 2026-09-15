"""Integration tests for the NY OSCAR HUT two-phase fetch (permit_sync).

Drives the async implementations directly (bypassing the Celery wrappers),
mirroring tests/integration/test_permit_fetch_task.py:

* ``get_async_db`` patched to yield the test transaction,
* ``_get_browser_automation`` stubbed with a fake NY automation (no browser),
* ``_download_resend_attachment`` stubbed to return CSV bytes (no Resend call),
* ``attach_permit_document`` patched so no S3 upload happens.

Covers phase 1 (request → awaiting_email), phase 2 (CSV ingest → snapshot +
matched permit + doc), ingest idempotency, and the stale-request sweeper.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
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
_PATCH_GET_BROWSER = "src.workers.tasks.permit_sync._get_browser_automation"
_PATCH_ATTACH = "src.services.permit_document_service.attach_permit_document"
_PATCH_DOWNLOAD = "src.workers.tasks.permit_sync._download_resend_attachment"

MATCH_VIN = "3AKJJHDR1VSXC4755"

_CSV = (
    "Series,Permit Number,VIN,Vehicle Make,Vehicle Year,Unloaded Weight,"
    "Gross Weight,Owner Equip Number,License Plate Jur,License Plate Number,"
    "Permit Issue Date\n"
    f"25,#G24282,{MATCH_VIN},FRTLIN,2027,18000,80000,,OH,PXF9375,07/15/2026\n"
    "25,#F98508,3AKJHHDR4RSLK4596,FRTLIN,2024,19000,80000,4596,OH,PXF9195,06/22/2026\n"
).encode()


class _FakeNYAutomation:
    """Stand-in NewYorkPermitAutomation for both phases (no browser)."""

    def __init__(
        self, *, request_ok: bool = True, doc_bytes: bytes | None = b"%PDF-1.4"
    ):
        self._request_ok = request_ok
        self._doc_bytes = doc_bytes
        self.requested_email: str | None = None
        self.doc_calls: list = []

    async def request_vehicle_list(self, reply_email, series=None):
        self.requested_email = reply_email
        if not self._request_ok:
            return {"success": False, "message": "OSCAR rejected: bad email"}
        return {"success": True, "series": "25", "email": reply_email}

    async def get_permit_document(self, vin, unit_number=None):
        self.doc_calls.append((vin, unit_number))
        return self._doc_bytes


async def _create_carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(
        name="HUT Task Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


async def _create_ny_config(db: AsyncSession, carrier_id: int) -> CarrierPermitConfig:
    credential = ClientCredential(
        client_id=carrier_id,
        portal_name="new_york_oscar",
        username="3452424",
        password="pw",
        secondary_identifier="1234567890",
    )
    await credential.save(db)
    config = CarrierPermitConfig(
        client_id=carrier_id,
        permit_type=PermitType.new_york,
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
    status: PermitFetchStatus = PermitFetchStatus.pending,
    started_at: datetime | None = None,
) -> PermitInventoryFetch:
    fetch = PermitInventoryFetch(
        client_id=carrier_id,
        permit_type=PermitType.new_york,
        status=status,
        notify_on_complete=False,
        started_at=started_at,
    )
    await fetch.save(db)
    return fetch


def _db_ctx(db: AsyncSession):
    @asynccontextmanager
    async def mock_get_async_db():
        yield db

    return mock_get_async_db


class TestRequestHutVehicleList:
    async def test_success_leaves_in_progress(self, db):
        carrier = await _create_carrier(db, "HUT00001")
        await _create_ny_config(db, carrier.id)
        fetch = await _create_fetch(db, carrier.id)
        automation = _FakeNYAutomation()

        from src.services.permit_hut_service import hut_reply_address
        from src.workers.tasks.permit_sync import _request_hut_vehicle_list

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_BROWSER, return_value=automation),
        ):
            result = await _request_hut_vehicle_list(fetch.id, carrier.id)

        assert result["success"] is True
        await db.refresh(fetch)
        # The fetch waits for OSCAR's email while sitting in_progress.
        assert fetch.status == PermitFetchStatus.in_progress
        # Reply address is keyed by carrier id (routes the CSV back per-carrier).
        assert automation.requested_email == hut_reply_address(carrier.id)
        assert "+hut-" in automation.requested_email
        assert fetch.started_at is not None

    async def test_automation_failure_marks_failed(self, db):
        carrier = await _create_carrier(db, "HUT00002")
        await _create_ny_config(db, carrier.id)
        fetch = await _create_fetch(db, carrier.id)
        automation = _FakeNYAutomation(request_ok=False)

        from src.workers.tasks.permit_sync import _request_hut_vehicle_list

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_BROWSER, return_value=automation),
        ):
            result = await _request_hut_vehicle_list(fetch.id, carrier.id)

        assert result["success"] is False
        await db.refresh(fetch)
        assert fetch.status == PermitFetchStatus.failed
        assert fetch.failure_summary
        assert fetch.failure_summary["category"] == "portal_rejected"
        # PERM-LEAK-02 split these on purpose: ``failure_summary`` is the
        # public view a carrier sees and ``error_message`` the internal one,
        # so the title must NOT be the internal text.
        assert fetch.error_message
        assert fetch.failure_summary["title"] != fetch.error_message

    async def test_no_config_marks_failed(self, db):
        carrier = await _create_carrier(db, "HUT00003")
        fetch = await _create_fetch(db, carrier.id)  # no config

        from src.workers.tasks.permit_sync import _request_hut_vehicle_list

        with patch(_PATCH_DB, _db_ctx(db)):
            result = await _request_hut_vehicle_list(fetch.id, carrier.id)

        assert result["success"] is False
        await db.refresh(fetch)
        assert fetch.status == PermitFetchStatus.failed


class TestIngestHutVehicleList:
    async def test_ingests_csv_snapshot_and_matched_doc(self, db):
        carrier = await _create_carrier(db, "HUT00010")
        await _create_ny_config(db, carrier.id)
        vehicle = Vehicle(
            client_id=carrier.id, unit_number="T-1", type="tractor", vin=MATCH_VIN
        )
        await vehicle.save(db)
        fetch = await _create_fetch(
            db, carrier.id, status=PermitFetchStatus.in_progress
        )
        automation = _FakeNYAutomation()

        from src.workers.tasks.permit_sync import _ingest_hut_vehicle_list

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_GET_BROWSER, return_value=automation),
            patch(_PATCH_DOWNLOAD, new_callable=AsyncMock, return_value=_CSV),
            patch(
                _PATCH_ATTACH,
                new_callable=AsyncMock,
                return_value=SimpleNamespace(id=555),
            ) as mock_attach,
        ):
            result = await _ingest_hut_vehicle_list(carrier.id, "re_1", "att_1")

        assert result["success"] is True
        assert result["total"] == 2
        assert result["matched"] == 1
        assert result["documents"] == 1

        await db.refresh(fetch)
        assert fetch.status == PermitFetchStatus.completed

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
        matched = by_vin[MATCH_VIN]
        assert matched.is_matched is True
        assert matched.matched_vehicle_id == vehicle.id
        assert matched.make == "FRTLIN"
        assert matched.model_year == "2027"
        assert matched.registered_state == "OH"
        assert matched.plate_number == "PXF9375"
        assert matched.document_id == 555
        # Extras preserved in portal_data.
        assert matched.portal_data["Permit Number"] == "#G24282"
        assert matched.portal_data["Gross Weight"] == "80000"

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
        mock_attach.assert_awaited_once()
        assert automation.doc_calls == [(MATCH_VIN, None)]

    async def test_idempotent_when_already_completed(self, db):
        """A CSV arriving after the job finished is dropped, not re-ingested."""
        carrier = await _create_carrier(db, "HUT00011")
        await _create_ny_config(db, carrier.id)
        await _create_fetch(db, carrier.id, status=PermitFetchStatus.completed)

        from src.workers.tasks.permit_sync import _ingest_hut_vehicle_list

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_DOWNLOAD, new_callable=AsyncMock, return_value=_CSV) as dl,
        ):
            result = await _ingest_hut_vehicle_list(carrier.id, "re_1", "att_1")

        assert result.get("skipped") is True
        dl.assert_not_awaited()  # bailed before downloading anything

    async def test_empty_download_marks_failed(self, db):
        carrier = await _create_carrier(db, "HUT00012")
        await _create_ny_config(db, carrier.id)
        fetch = await _create_fetch(
            db, carrier.id, status=PermitFetchStatus.in_progress
        )

        from src.workers.tasks.permit_sync import _ingest_hut_vehicle_list

        with (
            patch(_PATCH_DB, _db_ctx(db)),
            patch(_PATCH_DOWNLOAD, new_callable=AsyncMock, return_value=None),
        ):
            result = await _ingest_hut_vehicle_list(carrier.id, "re_1", "att_1")

        assert result["success"] is False
        await db.refresh(fetch)
        assert fetch.status == PermitFetchStatus.failed


class TestSweepStaleHutRequests:
    async def test_fails_stale_in_progress_and_leaves_others(self, db):
        carrier = await _create_carrier(db, "HUT00020")
        # NY, in_progress, older than the 72h default timeout → swept.
        stale = await _create_fetch(
            db,
            carrier.id,
            status=PermitFetchStatus.in_progress,
            started_at=datetime.now(UTC) - timedelta(hours=96),
        )
        # NY, in_progress, just started → left alone.
        fresh = await _create_fetch(
            db,
            carrier.id,
            status=PermitFetchStatus.in_progress,
            started_at=datetime.now(UTC) - timedelta(minutes=5),
        )
        # A non-NY portal in_progress + old must NOT be swept (scoped to NY —
        # those portals run to completion synchronously within the task).
        other = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.in_progress,
            started_at=datetime.now(UTC) - timedelta(hours=96),
        )
        await other.save(db)

        from src.workers.tasks.permit_sync import _sweep_stale_hut_requests

        with patch(_PATCH_DB, _db_ctx(db)):
            result = await _sweep_stale_hut_requests()

        assert result["swept"] == 1
        await db.refresh(stale)
        await db.refresh(fresh)
        await db.refresh(other)
        assert stale.status == PermitFetchStatus.failed
        assert stale.failure_summary
        assert stale.failure_summary["category"] == "portal_timeout"
        # PERM-LEAK-02 split these on purpose: ``failure_summary`` is the
        # public view a carrier sees and ``error_message`` the internal one,
        # so the title must NOT be the internal text.
        assert stale.error_message
        assert stale.failure_summary["title"] != stale.error_message
        assert fresh.status == PermitFetchStatus.in_progress
        assert other.status == PermitFetchStatus.in_progress


pytestmark = pytest.mark.asyncio
