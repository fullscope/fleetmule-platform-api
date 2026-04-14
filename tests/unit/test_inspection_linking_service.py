"""
Unit tests for inspection_linking_service.py.

Covers:
  - _match_vehicle         (pure function)
  - _match_driver_cdl      (pure function)
  - _build_cdl_map         (async, needs DB)
  - _build_vin_map         (async, needs DB)
  - _match_driver_employment (async, needs DB)
  - link_inspections_for_client (async, full integration, needs DB)
"""

from datetime import UTC, date, datetime

from fleetmule_core.models.client import Client
from fleetmule_core.models.driver import (
    AssignmentRole,
    AssignmentStatus,
    Driver,
    DriverStatus,
    Vehicle,
    VehicleAssignment,
)
from fleetmule_core.models.fmcsa import FmcsaInspection
from src.services.inspection_linking_service import (
    _build_cdl_map,
    _build_vin_map,
    _match_driver_cdl,
    _match_driver_employment,
    _match_vehicle,
    link_inspections_for_client,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_inspection(**kwargs) -> FmcsaInspection:
    """Return an unsaved FmcsaInspection with sensible defaults."""
    defaults: dict = {
        "client_id": 1,
        "carrier_usdot": "123456",
        "report_number": "RPT-TEST",
        "inspection_date": date(2025, 1, 15),
    }
    defaults.update(kwargs)
    return FmcsaInspection(**defaults)


async def _make_client(db, usdot: str = "100001") -> Client:
    """Persist and return a Client."""
    c = Client(name="Test Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0)
    await c.save(db)
    return c


async def _make_driver(db, client_id: int, **kwargs) -> Driver:
    """Persist and return a Driver."""
    defaults: dict = {
        "client_id": client_id,
        "first_name": "Test",
        "last_name": "Driver",
        "status": DriverStatus.active,
    }
    defaults.update(kwargs)
    d = Driver(**defaults)
    await d.save(db)
    return d


async def _make_vehicle(db, client_id: int, **kwargs) -> Vehicle:
    """Persist and return a Vehicle."""
    defaults: dict = {
        "client_id": client_id,
        "unit_number": "UNIT-1",
    }
    defaults.update(kwargs)
    v = Vehicle(**defaults)
    await v.save(db)
    return v


# ---------------------------------------------------------------------------
# TestMatchVehicle
# ---------------------------------------------------------------------------


class TestMatchVehicle:
    """Pure function tests — no DB needed."""

    async def test_match_vehicle_exact_vin(self):
        insp = _make_inspection(vin="1HGBH41JXMN109186")
        vin_map = {"1HGBH41JXMN109186": 42}
        assert _match_vehicle(insp, vin_map) == 42

    async def test_match_vehicle_vin2_fallback(self):
        insp = _make_inspection(vin="NOT_IN_MAP", vin2="TRAILERVIN001")
        vin_map = {"TRAILERVIN001": 77}
        assert _match_vehicle(insp, vin_map) == 77

    async def test_match_vehicle_no_match(self):
        insp = _make_inspection(vin="AAAAA", vin2="BBBBB")
        vin_map = {"CCCCC": 99}
        assert _match_vehicle(insp, vin_map) is None

    async def test_match_vehicle_null_vins(self):
        insp = _make_inspection(vin=None, vin2=None)
        vin_map = {"ANYTHING": 1}
        assert _match_vehicle(insp, vin_map) is None

    async def test_match_vehicle_case_insensitive(self):
        insp = _make_inspection(vin="abc123def456xyz78")
        vin_map = {"ABC123DEF456XYZ78": 55}
        assert _match_vehicle(insp, vin_map) == 55


# ---------------------------------------------------------------------------
# TestMatchDriverCdl
# ---------------------------------------------------------------------------


class TestMatchDriverCdl:
    """Pure function tests — no DB needed."""

    async def test_cdl_match_exact(self):
        insp = _make_inspection(
            raw_payload={"license_number": "CDL123456", "license_state": "TX"}
        )
        cdl_map = {("CDL123456", "TX"): 10}
        assert _match_driver_cdl(insp, cdl_map, set()) == 10

    async def test_cdl_match_case_insensitive(self):
        insp = _make_inspection(
            raw_payload={"license_number": "cdl123456", "license_state": "tx"}
        )
        cdl_map = {("CDL123456", "TX"): 10}
        assert _match_driver_cdl(insp, cdl_map, set()) == 10

    async def test_cdl_match_no_raw_payload(self):
        insp = _make_inspection(raw_payload=None)
        cdl_map = {("CDL123456", "TX"): 10}
        assert _match_driver_cdl(insp, cdl_map, set()) is None

    async def test_cdl_match_missing_license_number(self):
        insp = _make_inspection(raw_payload={"license_state": "TX"})
        cdl_map = {("CDL123456", "TX"): 10}
        assert _match_driver_cdl(insp, cdl_map, set()) is None

    async def test_cdl_match_missing_license_state(self):
        insp = _make_inspection(raw_payload={"license_number": "CDL123456"})
        cdl_map = {("CDL123456", "TX"): 10}
        assert _match_driver_cdl(insp, cdl_map, set()) is None

    async def test_cdl_match_duplicate_excluded(self):
        insp = _make_inspection(
            raw_payload={"license_number": "CDL999", "license_state": "CA"}
        )
        cdl_map = {}  # excluded from map because it's a duplicate
        duplicate_cdls = {("CDL999", "CA")}
        assert _match_driver_cdl(insp, cdl_map, duplicate_cdls) is None

    async def test_cdl_match_no_match(self):
        insp = _make_inspection(
            raw_payload={"license_number": "UNKNOWN", "license_state": "FL"}
        )
        cdl_map = {("CDL123456", "TX"): 10}
        assert _match_driver_cdl(insp, cdl_map, set()) is None


# ---------------------------------------------------------------------------
# TestBuildCdlMap
# ---------------------------------------------------------------------------


class TestBuildCdlMap:
    """Async DB tests for _build_cdl_map."""

    async def test_build_cdl_map_normal(self, db):
        c = await _make_client(db, usdot="200001")
        d1 = await _make_driver(db, c.id, license_number="CDL-AAA", license_state="TX")
        d2 = await _make_driver(db, c.id, license_number="CDL-BBB", license_state="TX")

        cdl_map, duplicates = await _build_cdl_map(db, c.id)

        assert ("CDL-AAA", "TX") in cdl_map
        assert ("CDL-BBB", "TX") in cdl_map
        assert cdl_map[("CDL-AAA", "TX")] == d1.id
        assert cdl_map[("CDL-BBB", "TX")] == d2.id
        assert len(duplicates) == 0

    async def test_build_cdl_map_duplicate_cdl(self, db):
        c = await _make_client(db, usdot="200002")
        await _make_driver(db, c.id, license_number="CDL-DUP", license_state="CA")
        await _make_driver(db, c.id, license_number="CDL-DUP", license_state="CA")

        cdl_map, duplicates = await _build_cdl_map(db, c.id)

        assert ("CDL-DUP", "CA") not in cdl_map
        assert ("CDL-DUP", "CA") in duplicates

    async def test_build_cdl_map_ignores_archived(self, db):
        c = await _make_client(db, usdot="200003")
        await _make_driver(
            db,
            c.id,
            license_number="CDL-ARCH",
            license_state="NV",
            archived_at=datetime.now(UTC),
        )

        cdl_map, duplicates = await _build_cdl_map(db, c.id)

        assert ("CDL-ARCH", "NV") not in cdl_map
        assert len(duplicates) == 0

    async def test_build_cdl_map_ignores_null_cdl(self, db):
        c = await _make_client(db, usdot="200004")
        await _make_driver(db, c.id, license_number=None, license_state=None)

        cdl_map, duplicates = await _build_cdl_map(db, c.id)

        assert len(cdl_map) == 0
        assert len(duplicates) == 0


# ---------------------------------------------------------------------------
# TestBuildVinMap
# ---------------------------------------------------------------------------


class TestBuildVinMap:
    """Async DB tests for _build_vin_map."""

    async def test_build_vin_map_normal(self, db):
        c = await _make_client(db, usdot="300001")
        v1 = await _make_vehicle(db, c.id, unit_number="T-1", vin="VIN0000000000001")
        v2 = await _make_vehicle(db, c.id, unit_number="T-2", vin="VIN0000000000002")

        vin_map = await _build_vin_map(db, c.id)

        assert "VIN0000000000001" in vin_map
        assert "VIN0000000000002" in vin_map
        assert vin_map["VIN0000000000001"] == v1.id
        assert vin_map["VIN0000000000002"] == v2.id

    async def test_build_vin_map_ignores_null_vin(self, db):
        c = await _make_client(db, usdot="300002")
        await _make_vehicle(db, c.id, unit_number="T-NULL", vin=None)

        vin_map = await _build_vin_map(db, c.id)

        assert len(vin_map) == 0

    async def test_build_vin_map_case_normalization(self, db):
        c = await _make_client(db, usdot="300003")
        v = await _make_vehicle(db, c.id, unit_number="T-LC", vin="abc123def456xyz7")

        vin_map = await _build_vin_map(db, c.id)

        assert "ABC123DEF456XYZ7" in vin_map
        assert vin_map["ABC123DEF456XYZ7"] == v.id


# ---------------------------------------------------------------------------
# TestMatchDriverEmployment
# ---------------------------------------------------------------------------


class TestMatchDriverEmployment:
    """Async DB tests for _match_driver_employment."""

    async def test_employment_match_single_driver(self, db):
        c = await _make_client(db, usdot="400001")
        d = await _make_driver(
            db,
            c.id,
            date_of_hire=datetime(2024, 6, 1, tzinfo=UTC),
            status=DriverStatus.active,
        )

        result = await _match_driver_employment(db, c.id, date(2025, 1, 15))

        assert result == d.id

    async def test_employment_match_multiple_drivers(self, db):
        c = await _make_client(db, usdot="400002")
        await _make_driver(
            db,
            c.id,
            date_of_hire=datetime(2024, 1, 1, tzinfo=UTC),
            status=DriverStatus.active,
        )
        await _make_driver(
            db,
            c.id,
            date_of_hire=datetime(2024, 3, 1, tzinfo=UTC),
            status=DriverStatus.active,
        )

        result = await _match_driver_employment(db, c.id, date(2025, 1, 15))

        assert result is None

    async def test_employment_match_no_drivers(self, db):
        c = await _make_client(db, usdot="400003")

        result = await _match_driver_employment(db, c.id, date(2025, 1, 15))

        assert result is None

    async def test_employment_match_via_vehicle_assignment(self, db):
        c = await _make_client(db, usdot="400004")
        # Driver has no date_of_hire, so hire-date path won't pick them up
        d = await _make_driver(db, c.id, date_of_hire=None)
        v = await _make_vehicle(db, c.id, unit_number="T-VA")
        assignment = VehicleAssignment(
            vehicle_id=v.id,
            driver_id=d.id,
            client_id=c.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
            start_date=datetime(2024, 12, 1, tzinfo=UTC),
            end_date=None,
        )
        await assignment.save(db)

        result = await _match_driver_employment(db, c.id, date(2025, 1, 15))

        assert result == d.id

    async def test_employment_match_terminated_before_date(self, db):
        c = await _make_client(db, usdot="400005")
        # Driver terminated; updated_at will be set before inspection_date
        # We set updated_at explicitly by touching the row before the insp date.
        # The service filters: status != terminated OR updated_at >= insp_dt.
        # A terminated driver whose updated_at is before insp_dt is excluded.
        inspection_date = date(2025, 6, 1)

        d = await _make_driver(
            db,
            c.id,
            date_of_hire=datetime(2024, 1, 1, tzinfo=UTC),
            status=DriverStatus.terminated,
        )
        # Force updated_at to a date BEFORE the inspection
        import sqlalchemy as sa

        await db.execute(
            sa.text("UPDATE drivers SET updated_at = :dt WHERE id = :id"),
            {"dt": datetime(2025, 1, 1, tzinfo=UTC).isoformat(), "id": d.id},
        )

        result = await _match_driver_employment(db, c.id, inspection_date)

        assert result is None


# ---------------------------------------------------------------------------
# TestLinkInspectionsForClient
# ---------------------------------------------------------------------------


class TestLinkInspectionsForClient:
    """Full integration tests for the main entry point."""

    async def _save_inspection(self, db, **kwargs) -> FmcsaInspection:
        insp = _make_inspection(**kwargs)
        await insp.save(db)
        return insp

    async def test_link_skips_manual(self, db):
        c = await _make_client(db, usdot="500001")
        insp = await self._save_inspection(
            db,
            client_id=c.id,
            report_number="RPT-MANUAL",
            link_method="manual",
            driver_id=None,
            vehicle_id=None,
        )

        result = await link_inspections_for_client(c.id, db)

        # Manual inspection is not in the query result, so counts are zero
        assert result["driver_linked"] == 0
        assert result["vehicle_linked"] == 0

        # Reload — must be untouched
        from sqlmodel import select as sqlmodel_select

        from fleetmule_core.models.fmcsa import FmcsaInspection as FI

        refreshed = (
            (await db.execute(sqlmodel_select(FI).where(FI.id == insp.id)))
            .scalars()
            .first()
        )
        assert refreshed.link_method == "manual"
        assert refreshed.driver_id is None
        assert refreshed.vehicle_id is None

    async def test_link_vin_match_sets_auto_vin(self, db):
        c = await _make_client(db, usdot="500002")
        vehicle = await _make_vehicle(
            db, c.id, unit_number="T-VIN", vin="VINMATCH0000001"
        )
        insp = await self._save_inspection(
            db,
            client_id=c.id,
            report_number="RPT-VIN",
            vin="VINMATCH0000001",
            vehicle_id=None,
            driver_id=None,
        )

        result = await link_inspections_for_client(c.id, db, inspection_ids=[insp.id])

        assert result["vehicle_linked"] == 1

        from sqlmodel import select as sqlmodel_select

        from fleetmule_core.models.fmcsa import FmcsaInspection as FI

        refreshed = (
            (await db.execute(sqlmodel_select(FI).where(FI.id == insp.id)))
            .scalars()
            .first()
        )
        assert refreshed.vehicle_id == vehicle.id
        assert refreshed.link_method == "auto_vin"

    async def test_link_cdl_then_employment_fallback(self, db):
        """CDL miss falls through to employment date match."""
        c = await _make_client(db, usdot="500003")
        # Driver with hire date but NO cdl
        d = await _make_driver(
            db,
            c.id,
            date_of_hire=datetime(2024, 1, 1, tzinfo=UTC),
            status=DriverStatus.active,
            license_number=None,
            license_state=None,
        )
        # Inspection with a CDL that won't match anyone
        insp = await self._save_inspection(
            db,
            client_id=c.id,
            report_number="RPT-EMP",
            raw_payload={"license_number": "NOMATCH", "license_state": "ZZ"},
            driver_id=None,
            vehicle_id=None,
        )

        result = await link_inspections_for_client(c.id, db, inspection_ids=[insp.id])

        # CDL won't match; employment should match the single hired driver
        assert result["driver_linked"] == 1

        from sqlmodel import select as sqlmodel_select

        from fleetmule_core.models.fmcsa import FmcsaInspection as FI

        refreshed = (
            (await db.execute(sqlmodel_select(FI).where(FI.id == insp.id)))
            .scalars()
            .first()
        )
        assert refreshed.driver_id == d.id
        assert refreshed.link_method == "auto_employment"
