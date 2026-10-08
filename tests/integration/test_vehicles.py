"""
Integration tests for Vehicle CRUD endpoints under carriers.

Covers: list, create, get detail, update, archive, restore, assign driver,
unassign driver, registration/cab card scan — all routed under
/api/v1/carriers/{client_id}/vehicles.
"""

import asyncio
import logging
import threading
from datetime import UTC, date, datetime
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import (
    VEHICLE_UNIT_NUMBER_MAX_LENGTH,
    AssignmentRole,
    AssignmentStatus,
    Driver,
    DriverStatus,
    Vehicle,
    VehicleAssignment,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from tests.conftest import (
    ENG809_IN_CORE,
    requires_eng615_core,
    requires_eng809_core,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_client(db: AsyncSession, usdot: str, name: str) -> Client:
    c = Client(name=name, usdot_number=usdot, driver_count=0, vehicle_count=0)
    await c.save(db)
    return c


async def _add_membership(db: AsyncSession, user: User, client: Client) -> None:
    m = UserClientMembership(user_id=user.id, client_id=client.id, access_scope="full")
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=client)


async def _make_vehicle(
    db: AsyncSession,
    client_id: int,
    unit_number: str = "UNIT-1",
    vin: str | None = None,
    archived: bool = False,
) -> Vehicle:
    v = Vehicle(
        client_id=client_id,
        unit_number=unit_number,
        type="tractor",
        status="active",
        vin=vin,
    )
    if archived:
        v.archived_at = datetime.now(UTC)
        v.archived_reason = "test archive"
        v.status = "inactive"
    await v.save(db)
    return v


async def _make_driver(
    db: AsyncSession, client_id: int, first_name: str = "Test", email: str = "d@x.com"
) -> Driver:
    d = Driver(
        client_id=client_id,
        first_name=first_name,
        last_name="Driver",
        email=email,
        driver_type="company",
        status=DriverStatus.active,
    )
    await d.save(db)
    return d


def _fail_the_flush(carrier_id: int):
    """Return a service stand-in that fails at the database on its own session.

    ``unit_number`` is NOT NULL and ``Vehicle`` is a table model, so SQLModel
    runs no validation on it: this passes Python and fails the flush, which is
    the shape the over-length VIN had in production (ENG-849). Not the VIN
    itself, because SQLite ignores VARCHAR widths and the truncation that
    PostgreSQL raises cannot be reproduced here at all — what has to be
    reproduced is the *session* a failed flush leaves behind, and any failed
    flush leaves the same one. A mocked ``RuntimeError`` will not do it: that
    leaves the session healthy, which is the one thing it must not be.
    """

    async def _side_effect(session: AsyncSession, **kwargs):
        session.add(Vehicle(client_id=carrier_id, unit_number=None))
        await session.commit()

    return _side_effect


def _logged_event(caplog: pytest.LogCaptureFixture, event: str) -> dict:
    """The one structlog record named *event*, as the event dict it built.

    structlog is wired to stdlib logging here, so ``record.msg`` is that dict,
    ``exception`` included. Callers read the real logger through this rather
    than patching it, on purpose: a patched logger shows the arguments were
    computable and says nothing about whether the logging call itself survives
    a broken session, which is the other half of what those tests are for.
    """
    found = [
        r.msg
        for r in caplog.records
        if isinstance(r.msg, dict) and r.msg.get("event") == event
    ]
    assert len(found) == 1, f"expected one {event!r} record, got {len(found)}"
    return found[0]


# ---------------------------------------------------------------------------
# TestVehiclesListEndpoint
# ---------------------------------------------------------------------------


class TestVehiclesListEndpoint:
    """GET /api/v1/carriers/{client_id}/vehicles/"""

    @pytest.mark.asyncio
    async def test_list_vehicles_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns vehicles belonging to the client."""
        tc = await _make_client(db, "VL111111", "List Vehicles Happy")
        await _add_membership(db, admin_user, tc)
        await _make_vehicle(db, tc.id, "T-001")
        await _make_vehicle(db, tc.id, "T-002")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "items" in data
        unit_numbers = [v["unit_number"] for v in data["items"]]
        assert "T-001" in unit_numbers
        assert "T-002" in unit_numbers

    @pytest.mark.asyncio
    async def test_list_vehicles_carries_the_license_plate(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The list's Plate column needs the plate and its state on each row."""
        tc = await _make_client(db, "VL111112", "List Vehicles Plate")
        await _add_membership(db, admin_user, tc)
        plated = await _make_vehicle(db, tc.id, "T-001")
        plated.license_plate = "ABC1234"
        plated.license_plate_state = "CA"
        await plated.save(db)
        await _make_vehicle(db, tc.id, "T-002")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        by_unit = {v["unit_number"]: v for v in response.json()["items"]}
        assert by_unit["T-001"]["license_plate"] == "ABC1234"
        assert by_unit["T-001"]["license_plate_state"] == "CA"
        assert by_unit["T-002"]["license_plate"] is None
        assert by_unit["T-002"]["license_plate_state"] is None

    @pytest.mark.asyncio
    async def test_list_vehicles_pagination(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Pagination params limit the result set (uses fastapi_pagination size/page)."""
        tc = await _make_client(db, "VL222222", "List Vehicles Pagination")
        await _add_membership(db, admin_user, tc)
        for i in range(5):
            await _make_vehicle(db, tc.id, f"PAG-{i}")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            params={"size": 2, "page": 1},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 2
        assert data["total"] >= 5

    @pytest.mark.asyncio
    async def test_list_vehicles_tenant_isolation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Vehicles from another client do not appear in the list.

        Admin can access any client, so we verify that the list for client A
        does not contain vehicles created under client B even though the admin
        could also access client B.
        """
        tc_a = await _make_client(db, "VL333333", "TenantA")
        tc_b = await _make_client(db, "VL444444", "TenantB")
        await _add_membership(db, admin_user, tc_a)

        await _make_vehicle(db, tc_a.id, "TENANT-A-1")
        await _make_vehicle(db, tc_b.id, "TENANT-B-1")

        response = await client.get(
            f"/api/v1/carriers/{tc_a.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        unit_numbers = [v["unit_number"] for v in response.json()["items"]]
        assert "TENANT-A-1" in unit_numbers
        assert "TENANT-B-1" not in unit_numbers

    @pytest.mark.asyncio
    async def test_list_vehicles_default_excludes_archived(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Default listing must not include archived vehicles."""
        tc = await _make_client(db, "VL555555", "Archived Exclusion")
        await _add_membership(db, admin_user, tc)
        await _make_vehicle(db, tc.id, "ACTIVE-V")
        await _make_vehicle(db, tc.id, "ARCH-V", archived=True)

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        unit_numbers = [v["unit_number"] for v in response.json()["items"]]
        assert "ACTIVE-V" in unit_numbers
        assert "ARCH-V" not in unit_numbers

    @pytest.mark.asyncio
    async def test_list_vehicles_includes_current_driver_when_assigned(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """List endpoint populates current_driver for vehicles with an active primary assignment."""
        tc = await _make_client(db, "VL666666", "List With Driver")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "DRV-V001")
        driver = await _make_driver(db, tc.id, "CurrentDriver", "curdrv@example.com")

        assignment = VehicleAssignment(
            vehicle_id=vehicle.id,
            driver_id=driver.id,
            client_id=tc.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
            start_date=datetime.now(UTC),
        )
        await assignment.save(db)

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()["items"]
        matched = [v for v in items if v["unit_number"] == "DRV-V001"]
        assert len(matched) == 1
        current_driver = matched[0]["current_driver"]
        assert current_driver is not None
        assert current_driver["id"] == driver.id
        assert current_driver["first_name"] == "CurrentDriver"
        # No co-driver assigned — field must be null
        assert matched[0]["co_driver"] is None

    @pytest.mark.asyncio
    async def test_list_vehicles_includes_co_driver_when_both_assigned(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """List endpoint populates both current_driver and co_driver when both roles are active."""
        tc = await _make_client(db, "VL888888", "List With Co-Driver")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "CODRV-V001")
        primary = await _make_driver(db, tc.id, "PrimaryDriver", "primary@example.com")
        co = await _make_driver(db, tc.id, "CoDriver", "co@example.com")

        primary_assignment = VehicleAssignment(
            vehicle_id=vehicle.id,
            driver_id=primary.id,
            client_id=tc.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
            start_date=datetime.now(UTC),
        )
        await primary_assignment.save(db)

        co_assignment = VehicleAssignment(
            vehicle_id=vehicle.id,
            driver_id=co.id,
            client_id=tc.id,
            role=AssignmentRole.co_driver,
            status=AssignmentStatus.active,
            start_date=datetime.now(UTC),
        )
        await co_assignment.save(db)

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()["items"]
        matched = [v for v in items if v["unit_number"] == "CODRV-V001"]
        assert len(matched) == 1
        vehicle_item = matched[0]

        current_driver = vehicle_item["current_driver"]
        assert current_driver is not None
        assert current_driver["id"] == primary.id
        assert current_driver["first_name"] == "PrimaryDriver"
        assert current_driver["last_name"] == "Driver"

        co_driver = vehicle_item["co_driver"]
        assert co_driver is not None
        assert co_driver["id"] == co.id
        assert co_driver["first_name"] == "CoDriver"
        assert co_driver["last_name"] == "Driver"

    @pytest.mark.asyncio
    async def test_list_vehicles_current_driver_null_when_unassigned(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """List endpoint returns current_driver as null for vehicles with no active primary assignment."""
        tc = await _make_client(db, "VL777777", "List No Driver")
        await _add_membership(db, admin_user, tc)
        await _make_vehicle(db, tc.id, "NODRV-V001")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()["items"]
        matched = [v for v in items if v["unit_number"] == "NODRV-V001"]
        assert len(matched) == 1
        assert matched[0]["current_driver"] is None

    @pytest.mark.asyncio
    async def test_list_vehicles_with_active_driver_floats_to_top(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """SUP-19: vehicles with an active driver assignment sort ahead of
        unassigned vehicles, even when the assigned vehicle is OLDER than the
        unassigned one.

        NOTE: the original version of this test created the unassigned
        vehicle first and the assigned vehicle second. Since the default
        sort_order is "desc" and the default tiebreaker column is
        created_at, that setup passed regardless of whether the
        has_active_driver ordering was applied at all -- created_at DESC
        alone already puts the more-recently-created (assigned) vehicle on
        top, so the assertion was a false positive that couldn't catch a
        regression. This version creates the assigned vehicle FIRST (older)
        so the assertion can only pass if has_active_driver genuinely
        outranks created_at.
        """
        tc = await _make_client(db, "VL999999", "Driver Floats Top")
        await _add_membership(db, admin_user, tc)

        assigned = await _make_vehicle(db, tc.id, "HAS-DRIVER")
        driver = await _make_driver(db, tc.id, "FloatDriver", "float@example.com")
        assignment = VehicleAssignment(
            vehicle_id=assigned.id,
            driver_id=driver.id,
            client_id=tc.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
            start_date=datetime.now(UTC),
        )
        await assignment.save(db)

        # Created AFTER the assigned vehicle, so it is newer -- under a bare
        # created_at DESC sort it would rank first. It must NOT.
        await _make_vehicle(db, tc.id, "NO-DRIVER")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        unit_numbers = [v["unit_number"] for v in response.json()["items"]]
        assert unit_numbers.index("HAS-DRIVER") < unit_numbers.index("NO-DRIVER")

    @pytest.mark.asyncio
    async def test_list_vehicles_older_assigned_floats_above_newer_unassigned(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Reproduces the QA-reported repro shape directly: an older,
        currently-assigned truck (T-AL-1006 w/ a driver) must float above
        newer, unassigned trucks (QA-TEST-001/002) created after it -- even
        though the unassigned trucks are more recent and would otherwise
        win under the default created_at DESC sort."""
        tc = await _make_client(db, "VLQAREPRO", "QA Repro Order")
        await _add_membership(db, admin_user, tc)

        assigned = await _make_vehicle(db, tc.id, "T-AL-1006")
        driver = await _make_driver(db, tc.id, "Jennifer", "jennifer@example.com")
        assignment = VehicleAssignment(
            vehicle_id=assigned.id,
            driver_id=driver.id,
            client_id=tc.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
            start_date=datetime.now(UTC),
        )
        await assignment.save(db)

        await _make_vehicle(db, tc.id, "QA-TEST-001")
        await _make_vehicle(db, tc.id, "QA-TEST-002")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()["items"]
        unit_numbers = [v["unit_number"] for v in items]
        assert unit_numbers.index("T-AL-1006") < unit_numbers.index("QA-TEST-001")
        assert unit_numbers.index("T-AL-1006") < unit_numbers.index("QA-TEST-002")


# ---------------------------------------------------------------------------
# TestVehiclesListByNotes — ENG-809
# ---------------------------------------------------------------------------


@requires_eng809_core
class TestVehiclesListByNotes:
    """A unit's notes are where a carrier records why it came and went.

    Every assertion below compares the *whole* page, not a membership or an
    index: the carrier holds two units, so deleting the predicate under test
    returns both and the equality fails. An `in` check would pass over exactly
    that, and the list's default order (created_at DESC) puts the noted unit
    first anyway, so ordering protects nothing here.
    """

    async def _fleet(self, db, admin_user, usdot: str, name: str) -> Client:
        """A carrier with one unit carrying a note and one without."""
        tc = await _make_client(db, usdot, name)
        await _add_membership(db, admin_user, tc)
        await _make_vehicle(db, tc.id, "100100")
        noted = await _make_vehicle(db, tc.id, "541106")
        noted.notes = "Akbar returned unit"
        await noted.save(db)
        return tc

    @pytest.mark.asyncio
    async def test_search_finds_the_unit_by_its_note(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The reported failure, end to end through the endpoint Molly calls."""
        tc = await self._fleet(db, admin_user, "VLNOTE01", "Notes Search")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            params={"search": "Akbar returned"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()["items"]
        assert [v["unit_number"] for v in items] == ["541106"]

    @pytest.mark.asyncio
    async def test_the_matched_note_comes_back_on_the_row(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """VehicleListItem carries the note, so a caller can see why the row
        matched. Without it the search answers with a bare unit number and no
        way to tell it apart from a unit-number hit."""
        tc = await self._fleet(db, admin_user, "VLNOTE02", "Notes On Row")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            params={"search": "Akbar returned"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        (row,) = response.json()["items"]
        assert row["notes"] == "Akbar returned unit"

    @pytest.mark.asyncio
    async def test_has_notes_narrows_to_the_units_carrying_one(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The ask itself, as a filter: get me the unit which has notes."""
        tc = await self._fleet(db, admin_user, "VLNOTE03", "Has Notes")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            params={"has_notes": "true"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert [v["unit_number"] for v in response.json()["items"]] == ["541106"]

    @pytest.mark.asyncio
    async def test_has_notes_false_returns_the_units_without_one(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The exempt side of the filter. A conditional that is only ever
        tested in the direction it refuses cannot show which side it is on."""
        tc = await self._fleet(db, admin_user, "VLNOTE04", "No Notes")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            params={"has_notes": "false"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert [v["unit_number"] for v in response.json()["items"]] == ["100100"]


class TestHasNotesInThePinWindow:
    """Between fm-core's release and this repo's pin bump there is no filter to
    run, so the schema must not offer one.

    Not tidiness: ``has_notes`` in the schema is what fleetmule-agents keys
    Molly's notes routing on, so offering it while the service cannot honour it
    turns the routing on and makes every call fail. These run on both sides of
    the window — neither skips, so neither can pass by not executing.
    """

    def test_the_schema_offers_the_filter_exactly_when_it_can_run(self):
        """One equality across the window, which is why it needs no skip."""
        from src.main import app

        params = {
            parameter["name"]
            for operations in app.openapi()["paths"].values()
            for operation in operations.values()
            if operation.get("operationId") == "list_vehicles"
            for parameter in operation.get("parameters", [])
        }
        assert params, "list_vehicles was not found in the schema"
        assert ("has_notes" in params) is ENG809_IN_CORE
        # The neighbouring filter is unconditional, so its absence would mean
        # the probe is reading the wrong operation rather than the right answer.
        assert "has_chains" in params

    @pytest.mark.asyncio
    async def test_the_list_still_lists_whichever_core_is_installed(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The half that must not change: a call naming no filter."""
        tc = await _make_client(db, "VLNOTE07", "Pin Window List")
        await _add_membership(db, admin_user, tc)
        await _make_vehicle(db, tc.id, "100100")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert [v["unit_number"] for v in response.json()["items"]] == ["100100"]


class TestVehiclesListSortContract:
    """ENG-809: the sort parameter says what it takes.

    Production has the fleet agent asking for ``updated_at`` against a
    description reading only "Column to sort by", getting ``created_at``
    silently, and presenting creation order as recency.
    """

    def test_the_description_names_every_column_sort_by_accepts(self):
        """Derived from the mapping the endpoint hands ``apply_sorting``, so a
        column added to one and not the other fails here."""
        from src.api.v1.endpoints.vehicles import (
            _PERMITS_SORT_KEY,
            _VEHICLE_SORT_COLUMNS,
            VehicleSortParams,
        )

        described = VehicleSortParams.__dataclass_fields__[
            "sort_by"
        ].default.description

        for name in [*_VEHICLE_SORT_COLUMNS, _PERMITS_SORT_KEY]:
            assert name in described, (
                f"{name} is sortable but sort_by's description never names it, "
                f"so a caller can only guess it exists"
            )
        assert "sorts by created_at" in described

    def test_every_nullable_sort_column_orders_its_nulls_last(self):
        """A nullable sort column without nulls_last leads a descending page
        on PostgreSQL with the rows that have no value — and SQLite orders the
        opposite way, so no behavioural test in this suite could show it.

        Compared as sets in both directions: one-way containment passes over
        exactly the gap that matters, a nullable column nobody listed.
        """
        from src.api.v1.endpoints.vehicles import (
            _VEHICLE_NULLS_LAST,
            _VEHICLE_SORT_COLUMNS,
        )

        nullable = {
            name
            for name, column in _VEHICLE_SORT_COLUMNS.items()
            if getattr(column, "nullable", False)
        }
        assert nullable, "no column read as nullable — the probe is wrong"
        assert nullable == set(_VEHICLE_NULLS_LAST)

    @pytest.mark.asyncio
    async def test_sorting_by_moved_to_active_at_is_accepted(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Answers "which units came back recently" — the structured half of
        the history a note records."""
        tc = await _make_client(db, "VLSORT01", "Returned Order")
        await _add_membership(db, admin_user, tc)

        # The returned unit is created FIRST, so it is the older row: under the
        # default created_at DESC it comes second, and the assertion below can
        # only pass if moved_to_active_at was honoured. Created last, this test
        # would pass with sort_by ignored entirely — the same false positive
        # test_list_vehicles_with_active_driver_floats_to_top documents above.
        back = await _make_vehicle(db, tc.id, "CAME-BACK")
        back.moved_to_active_at = datetime.now(UTC)
        await back.save(db)
        never = await _make_vehicle(db, tc.id, "NEVER-LEFT")
        assert never.moved_to_active_at is None

        default_order = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert [v["unit_number"] for v in default_order.json()["items"]] == [
            "NEVER-LEFT",
            "CAME-BACK",
        ], "the fixture no longer distinguishes the two orders"

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            params={"sort_by": "moved_to_active_at", "sort_order": "desc"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        units = [v["unit_number"] for v in response.json()["items"]]
        assert units == ["CAME-BACK", "NEVER-LEFT"]


# ---------------------------------------------------------------------------
# TestVehiclesCreateEndpoint
# ---------------------------------------------------------------------------


class TestVehiclesCreateEndpoint:
    """POST /api/v1/carriers/{client_id}/vehicles/"""

    @pytest.mark.asyncio
    async def test_create_vehicle_happy_path(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Admin can create a vehicle and gets the created resource back."""
        tc = await _make_client(db, "VC111111", "Create Vehicle Happy")
        await _add_membership(db, admin_user, tc)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "unit_number": "NEW-001",
                "vin": "1FTFW1ET0EKE12345",
                "type": "tractor",
                "status": "active",
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["unit_number"] == "NEW-001"
        assert data["vin"] == "1FTFW1ET0EKE12345"
        assert data["client_id"] == tc.id

    @pytest.mark.asyncio
    async def test_create_vehicle_missing_unit_number_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """unit_number is required; omitting it must return 422."""
        tc = await _make_client(db, "VC222222", "Create Vehicle Validation")
        await _add_membership(db, admin_user, tc)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vin": "NOUNITNUMBER12345"},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_vehicle_bounds_the_scanned_vin_and_normalises_the_state(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The values from the ENG-849 incident, at the route that 500d on them.

        The bounds themselves are fleetmule-core's, and pinned there against
        ``Vehicle.__table__``. This is here because they reach production
        through a *pin*: the route is what the incident was reported against,
        and nothing in this repo would notice the day that pin moved back.
        It drives what the fleet agent actually sent. An over-length VIN is
        now a 422 naming ``vin`` — which the agent's own error mapping reads
        as a retryable ``[ERROR:VALIDATION]`` rather than the
        ``[ERROR:INTERNAL]`` its prompt tells it never to retry — and the full
        state name it retried with is stored as its 2-letter code instead of
        overrunning VARCHAR(5).
        """
        tc = await _make_client(db, "CEH555555", "Scanned Values")
        await _add_membership(db, admin_user, tc)
        carrier_id = tc.id
        headers = {"Authorization": f"Bearer {admin_token}"}

        # 20, 19 and 18 characters against a VARCHAR(17).
        for i, vin in enumerate(
            ("3AKJHHDR4SSVP5396r23", "1M1AW07Y7GM05652111", "3AKJGLD57GSGV09141")
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier_id}/vehicles/",
                headers=headers,
                json={"unit_number": f"SCAN-{i}", "vin": vin},
            )
            assert response.status_code == 422, vin
            assert any(
                "vin" in err.get("loc", []) for err in response.json()["detail"]
            ), response.json()

        # The other direction, on the retry the agent actually sent: the VIN
        # corrected to 17 characters is accepted rather than swept up by the
        # bound, and the full state name is stored as its code.
        response = await client.post(
            f"/api/v1/carriers/{carrier_id}/vehicles/",
            headers=headers,
            json={
                "unit_number": "SCAN-STATE",
                "vin": "3AKJHHDR4SSVP5396",
                "license_plate_state": "Tennessee",
            },
        )
        assert response.status_code == 201, response.json()
        assert response.json()["vin"] == "3AKJHHDR4SSVP5396"
        assert response.json()["license_plate_state"] == "TN"


# ---------------------------------------------------------------------------
# TestVehiclesGetEndpoint
# ---------------------------------------------------------------------------


class TestVehiclesGetEndpoint:
    """GET /api/v1/carriers/{client_id}/vehicles/{vehicle_id}"""

    @pytest.mark.asyncio
    async def test_get_vehicle_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Fetching an existing vehicle returns the full resource."""
        tc = await _make_client(db, "VG111111", "Get Vehicle Happy")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "GET-001", vin="GETVIN0000000001")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == vehicle.id
        assert data["unit_number"] == "GET-001"
        assert data["vin"] == "GETVIN0000000001"

    @pytest.mark.asyncio
    async def test_get_vehicle_other_tenant_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A vehicle that belongs to client B, looked up under client A, must return 404."""
        tc_a = await _make_client(db, "VG222222", "GetA")
        tc_b = await _make_client(db, "VG333333", "GetB")
        await _add_membership(db, admin_user, tc_a)

        vehicle_b = await _make_vehicle(db, tc_b.id, "OTHER-GET-001")

        # Admin can access tc_a, but vehicle_b belongs to tc_b — VehicleDep rejects it
        response = await client.get(
            f"/api/v1/carriers/{tc_a.id}/vehicles/{vehicle_b.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_vehicle_detail_with_legacy_null_driver_fields_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Bug #5 regression: vehicle whose fleet_service returns a driver dict with
        legacy NULL values for contact_attempts, application_progress, and
        status must still return 200, not an unhandled exception that
        strips CORS headers.

        Older production rows (e.g. IDs 1173-1176) were created before defaults
        were enforced on those DB columns. In Postgres (unlike SQLite), NOT NULL
        constraints added by a later migration leave pre-existing rows as NULL
        until a backfill migration is run. DriverRead previously declared those
        fields as bare ``int`` / ``DriverStatus`` with no Python default, so
        Pydantic raised a ValidationError during response serialization. That
        exception escaped the handler (which had no try/except) and bypassed
        CORSMiddleware, producing ``net::ERR_FAILED`` in the browser.

        We simulate the Postgres-only NULL scenario via a mock that bypasses
        the SQLite NOT NULL constraint (which prevents raw-SQL NULL injection
        in the test database).
        """
        from unittest.mock import AsyncMock, patch

        tc = await _make_client(db, "VG444444", "Get Legacy Driver")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "LEGACY-001")

        # Build a response_data dict that mimics what get_vehicle_with_current_driver
        # would return for a legacy row with NULL in the formerly non-optional fields.
        legacy_driver_dict = {
            "id": 9999,
            "client_id": tc.id,
            "first_name": "Legacy",
            "last_name": "Driver",
            "email": "legacy@example.com",
            "driver_type": "company",
            # These were non-optional fields with no default in DriverRead — NULL
            # in old Postgres rows caused a Pydantic ValidationError.
            "contact_attempts": None,
            "application_progress": None,
            "status": None,
            # All other DriverRead fields that need defaults
            "has_password": False,
            "middle_name": None,
            "phone": None,
            "license_number": None,
            "license_state": None,
            "license_class": None,
            "license_expiry": None,
            "date_of_birth": None,
            "date_of_hire": None,
            "notes": None,
            "emergency_contact": None,
            "archived_at": None,
            "archived_reason": None,
            "created_at": None,
            "updated_at": None,
            "moved_to_active_at": None,
            "recruiter_assigned": None,
            "recruiter_user_id": None,
            "last_contact_date": None,
            "application_consent_status": None,
            "application_consent_last_sent_at": None,
            "application_consent_sent_count": 0,
            "application_consent_last_sent_via": None,
            "application_status": None,
            "application_link_last_sent_at": None,
            "application_link_sent_count": 0,
            "application_link_last_sent_via": None,
            "application_token": None,
            "drug_test_status": None,
            "drug_test_notes": None,
            "orientation_status": None,
            "orientation_date": None,
            "orientation_notes": None,
            "road_test_status": None,
            "road_test_date": None,
            "road_test_notes": None,
            "contract_status": None,
            "hired_date": None,
            "source": None,
            "insurance_notification_status": None,
            "insurance_notification_sent_at": None,
            "insurance_notification_sent_count": 0,
            "insurance_notification_notes": None,
            "insurance_notification_response": None,
            "insurance_notification_responded_at": None,
            "checkr_candidate_id": None,
            "checkr_report_id": None,
            "checkr_mvr_status": None,
            "checkr_mvr_result": None,
            "checkr_background_status": None,
            "checkr_background_result": None,
            "checkr_ordered_at": None,
            "mvr_provider": None,
            "mvr_order_id": None,
            "mvr_applicant_id": None,
            "mvr_status": None,
            "mvr_result": None,
            "mvr_ordered_at": None,
            "mvr_completed_at": None,
            "mvr_report_url": None,
            "clearinghouse_status": None,
            "clearinghouse_queried_at": None,
            "clearinghouse_submission_status": None,
            "clearinghouse_result": None,
            "clearinghouse_query_type": None,
            "clearinghouse_requested_at": None,
            "clearinghouse_completed_at": None,
            "clearinghouse_query_id": None,
            "clearinghouse_limited_status": None,
            "clearinghouse_limited_result": None,
            "clearinghouse_limited_submission_status": None,
            "clearinghouse_limited_completed_at": None,
            "clearinghouse_limited_query_id": None,
            "clearinghouse_screenshot_s3_key": None,
            "clearinghouse_limited_screenshot_s3_key": None,
            "cdl_review_status": None,
            "cdl_review_notes": None,
            "psp_provider": None,
            "psp_order_id": None,
            "psp_status": None,
            "psp_result": None,
            "psp_ordered_at": None,
            "psp_completed_at": None,
            "psp_report_url": None,
            "psp_inspection_count": None,
            "psp_violation_count": None,
            "psp_crash_count": None,
            "psp_oos_rate": None,
            "psp_report_document_id": None,
            "mvr_report_document_id": None,
            "ai_screening_reviews": None,
            "safety_score_samsara": None,
            "safety_score_samsara_updated_at": None,
            "safety_score_mvr": None,
            "safety_score_psp": None,
            "safety_score_roadside_inspection": None,
            "safety_score_roadside_inspection_updated_at": None,
            "overall_driver_score": None,
            "overall_score_updated_at": None,
            "is_reviewed": False,
            "reviewed_at": None,
            "reviewed_by": None,
            "next_review_date": None,
            "review_frequency": None,
            "current_vehicle_id": None,
            "current_vehicle_unit_number": None,
        }

        vehicle_data = vehicle.model_dump()
        vehicle_data["current_driver"] = legacy_driver_dict

        with patch("src.api.v1.endpoints.vehicles.fleet_service") as mock_fleet:
            mock_fleet.get_vehicle_with_current_driver = AsyncMock(
                return_value=vehicle_data
            )

            response = await client.get(
                f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        # Must be 200 with the full vehicle resource — not an unhandled crash.
        # With the fix, DriverRead defaults contact_attempts=0, application_progress=0,
        # status=DriverStatus.lead when the DB value is None/NULL.
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == vehicle.id
        assert data["unit_number"] == "LEGACY-001"
        assert data["current_driver"] is not None
        assert data["current_driver"]["first_name"] == "Legacy"
        # Confirm defaults were applied for the legacy-NULL fields
        assert data["current_driver"]["contact_attempts"] == 0
        assert data["current_driver"]["application_progress"] == 0


# ---------------------------------------------------------------------------
# TestGetVehicleDetailErrorHardening
# ---------------------------------------------------------------------------


class TestGetVehicleDetailErrorHardening:
    """GET /api/v1/carriers/{client_id}/vehicles/{vehicle_id} — CORS error-hardening.

    An unhandled exception in get_vehicle_detail previously bypassed
    CORSMiddleware, causing the browser to see ``net::ERR_FAILED`` with a
    missing ``Access-Control-Allow-Origin`` header instead of an error JSON
    body (Bug #5).  The handler now wraps its body in try/except so that any
    exception is converted to an HTTPException and travels through the full
    middleware stack, preserving CORS headers.
    """

    @pytest.mark.asyncio
    async def test_get_vehicle_detail_generic_exception_returns_500_json(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """RuntimeError from fleet_service.get_vehicle_with_current_driver
        becomes a 500 JSON response (not an unhandled exception that would
        strip CORS headers).
        """
        from unittest.mock import AsyncMock, patch

        tc = await _make_client(db, "GEH111111", "Get Detail Error 500")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "GEH-001")

        with patch("src.api.v1.endpoints.vehicles.fleet_service") as mock_fleet:
            mock_fleet.get_vehicle_with_current_driver = AsyncMock(
                side_effect=RuntimeError("unexpected serialization failure")
            )

            response = await client.get(
                f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        # Must be a proper 500 JSON response with a ``detail`` key — not an
        # unhandled exception that would strip CORS headers.
        assert response.status_code == 500
        data = response.json()
        assert "detail" in data
        # Exact, and deliberately not the exception's own text: ``str(exc)``
        # on a database error carries the statement and its bound parameters.
        assert data["detail"] == "Failed to load vehicle"
        assert "unexpected serialization failure" not in data["detail"]


# ---------------------------------------------------------------------------
# TestVehiclesUpdateEndpoint
# ---------------------------------------------------------------------------


class TestVehiclesUpdateEndpoint:
    """PATCH /api/v1/carriers/{client_id}/vehicles/{vehicle_id}"""

    @pytest.mark.asyncio
    async def test_update_vehicle_success(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Partial update changes only the supplied fields."""
        tc = await _make_client(db, "VU111111", "Update Vehicle")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "UPD-001")

        response = await client.patch(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"unit_number": "UPD-002", "notes": "updated note"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["unit_number"] == "UPD-002"
        assert data["notes"] == "updated note"


# ---------------------------------------------------------------------------
# TestVehiclesArchiveEndpoint
# ---------------------------------------------------------------------------


class TestVehiclesArchiveEndpoint:
    """POST /api/v1/carriers/{client_id}/vehicles/{vehicle_id}/archive"""

    @pytest.mark.asyncio
    async def test_archive_vehicle_success(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Archiving a vehicle sets archived_at and returns the updated resource."""
        tc = await _make_client(db, "VA111111", "Archive Vehicle")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "ARCH-001")

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/archive",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"reason": "decommissioned"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["archived_at"] is not None
        assert data["archived_reason"] == "decommissioned"
        assert data["status"] == "inactive"

    @pytest.mark.asyncio
    async def test_archive_vehicle_without_a_body(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """No body at all is a valid call: the reason is optional, and the agent
        surface sends nothing when it has none."""
        tc = await _make_client(db, "VA111112", "Archive Vehicle Bare")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "ARCH-002")

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/archive",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200, response.text
        data = response.json()
        assert data["archived_at"] is not None
        assert data["archived_reason"] is None


# ---------------------------------------------------------------------------
# TestVehiclesRestoreEndpoint
# ---------------------------------------------------------------------------


class TestVehiclesRestoreEndpoint:
    """POST /api/v1/carriers/{client_id}/vehicles/{vehicle_id}/restore"""

    @pytest.mark.asyncio
    async def test_restore_vehicle_success(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Restoring an archived vehicle clears archived_at."""
        tc = await _make_client(db, "VR111111", "Restore Vehicle")
        await _add_membership(db, admin_user, tc)
        # Insert an archived vehicle directly — bypass VehicleDep which rejects archived
        archived = Vehicle(
            client_id=tc.id,
            unit_number="RESTORE-001",
            type="tractor",
            status="inactive",  # realistic: archive sets status to inactive
            archived_at=datetime.now(UTC),
            archived_reason="was broken",
        )
        await archived.save(db)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{archived.id}/restore",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["archived_at"] is None
        assert data["archived_reason"] is None
        assert data["status"] == "inactive"

    @pytest.mark.asyncio
    async def test_restore_vehicle_not_found_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Restoring a non-existent vehicle returns 404."""
        tc = await _make_client(db, "VR222222", "Restore 404")
        await _add_membership(db, admin_user, tc)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/99999/restore",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


# ---------------------------------------------------------------------------
# TestVehiclesAssignEndpoint
# ---------------------------------------------------------------------------


class TestVehiclesAssignEndpoint:
    """POST /api/v1/carriers/{client_id}/vehicles/{vehicle_id}/assign"""

    @pytest.mark.asyncio
    async def test_assign_driver_success(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Assigning a driver to a vehicle creates an active assignment."""
        tc = await _make_client(db, "ASG111111", "Assign Driver")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "ASG-V001")
        driver = await _make_driver(db, tc.id, "Assign", "assign@example.com")

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/assign",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"driver_id": driver.id, "role": "primary"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["driver_id"] == driver.id
        assert data["vehicle_id"] == vehicle.id
        assert data["status"] == "active"
        assert data["role"] == "primary"

    @pytest.mark.asyncio
    async def test_assign_driver_not_found_returns_400(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Assigning a non-existent driver returns 400 (DomainNotFound mapped to 400)."""
        tc = await _make_client(db, "ASG222222", "Assign 400")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "ASG-V002")

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/assign",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"driver_id": 99999, "role": "primary"},
        )

        assert response.status_code == 400


# ---------------------------------------------------------------------------
# TestVehiclesUnassignEndpoint
# ---------------------------------------------------------------------------


class TestVehiclesUnassignEndpoint:
    """POST /api/v1/carriers/{client_id}/vehicles/{vehicle_id}/unassign"""

    @pytest.mark.asyncio
    async def test_unassign_driver_success(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Unassigning a driver ends the active assignment."""
        tc = await _make_client(db, "UNA111111", "Unassign Driver")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "UNA-V001")
        driver = await _make_driver(db, tc.id, "Unassign", "unassign@example.com")

        # Create an active assignment directly
        assignment = VehicleAssignment(
            vehicle_id=vehicle.id,
            driver_id=driver.id,
            client_id=tc.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
            start_date=datetime.now(UTC),
        )
        await assignment.save(db)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/unassign",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"driver_id": driver.id, "notes": "driver left"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["driver_id"] == driver.id
        assert data["status"] == "ended"
        assert data["notes"] == "driver left"

    @pytest.mark.asyncio
    async def test_unassign_driver_not_assigned_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Unassigning a driver with no active assignment returns 404."""
        tc = await _make_client(db, "UNA222222", "Unassign 404")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "UNA-V002")
        driver = await _make_driver(db, tc.id, "NoAssign", "noassign@example.com")

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/unassign",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"driver_id": driver.id},
        )

        assert response.status_code == 404


class TestArchivedVehicleReachable:
    """ENG-891: the vehicle page loads an archived unit, which the Archived tab
    and a driver's assignment history link to, and a driver can be taken off
    one; writes onto it are still refused."""

    async def _seated_archived(self, db: AsyncSession, admin_user: User, usdot: str):
        tc = await _make_client(db, usdot, "Archived Reach")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "6566", archived=True)
        driver = await _make_driver(db, tc.id, "Seated", f"{usdot}@example.com")
        await VehicleAssignment(
            vehicle_id=vehicle.id,
            driver_id=driver.id,
            client_id=tc.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
            start_date=datetime.now(UTC),
        ).save(db)
        return tc, vehicle, driver

    @pytest.mark.asyncio
    async def test_get_archived_vehicle_returns_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc, vehicle, _ = await self._seated_archived(db, admin_user, "ARV111111")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == vehicle.id
        assert data["archived_at"] is not None

    @pytest.mark.asyncio
    async def test_list_assignments_of_archived_vehicle(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc, vehicle, driver = await self._seated_archived(db, admin_user, "ARV222222")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/assignments",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert [a["driver_id"] for a in response.json()] == [driver.id]

    @pytest.mark.asyncio
    async def test_unassign_driver_from_archived_vehicle(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc, vehicle, driver = await self._seated_archived(db, admin_user, "ARV333333")

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/unassign",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"driver_id": driver.id},
        )

        assert response.status_code == 200
        assert response.json()["status"] == "ended"

    @pytest.mark.asyncio
    async def test_writes_to_archived_vehicle_are_still_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc, vehicle, _ = await self._seated_archived(db, admin_user, "ARV444444")
        other = await _make_driver(db, tc.id, "Other", "arv-other@example.com")
        headers = {"Authorization": f"Bearer {admin_token}"}
        base = f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}"

        assigned = await client.post(
            f"{base}/assign", headers=headers, json={"driver_id": other.id}
        )
        updated = await client.patch(base, headers=headers, json={"make": "Volvo"})

        for response in (assigned, updated):
            assert response.status_code == 400
            assert response.json()["detail"] == "Vehicle is archived"

    @pytest.mark.asyncio
    async def test_archived_vehicle_of_another_carrier_is_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        _, vehicle, driver = await self._seated_archived(db, admin_user, "ARV555555")
        mine = await _make_client(db, "ARV666666", "Archived Reach Mine")
        await _add_membership(db, admin_user, mine)
        headers = {"Authorization": f"Bearer {admin_token}"}
        base = f"/api/v1/carriers/{mine.id}/vehicles/{vehicle.id}"

        responses = [
            await client.get(base, headers=headers),
            await client.get(f"{base}/assignments", headers=headers),
            await client.post(
                f"{base}/unassign", headers=headers, json={"driver_id": driver.id}
            ),
        ]

        assert [r.status_code for r in responses] == [404, 404, 404]


# ---------------------------------------------------------------------------
# TestVehicleIsReviewedToggle
# ---------------------------------------------------------------------------


class TestVehicleIsReviewedToggle:
    """PATCH /api/v1/carriers/{client_id}/vehicles/{vehicle_id} is_reviewed toggle."""

    @pytest.mark.asyncio
    async def test_patch_vehicle_set_reviewed(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH with is_reviewed=true sets reviewed_at and reviewed_by."""
        tc = await _make_client(db, "VIR111111", "Vehicle Reviewed Set")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "VIR-001")

        response = await client.patch(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_reviewed": True},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_reviewed"] is True
        assert data["reviewed_at"] is not None
        assert data["reviewed_by"] == admin_user.email

    @pytest.mark.asyncio
    async def test_patch_vehicle_unset_reviewed(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH with is_reviewed=false clears reviewed_at and reviewed_by."""
        tc = await _make_client(db, "VIR222222", "Vehicle Reviewed Unset")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "VIR-002")

        # First set reviewed to true
        await client.patch(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_reviewed": True},
        )

        # Then unset it
        response = await client.patch(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_reviewed": False},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_reviewed"] is False
        assert data["reviewed_at"] is None
        assert data["reviewed_by"] is None

    @pytest.mark.asyncio
    async def test_patch_vehicle_without_is_reviewed_does_not_mutate(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH without is_reviewed leaves existing reviewed fields unchanged."""
        tc = await _make_client(db, "VIR333333", "Vehicle Reviewed No Mutate")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "VIR-003")

        # Set reviewed first
        await client.patch(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_reviewed": True},
        )

        # Now patch a different field without touching is_reviewed
        response = await client.patch(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"notes": "some note"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_reviewed"] is True
        assert data["reviewed_at"] is not None


# ---------------------------------------------------------------------------
# TestCreateVehicleErrorHardening
# ---------------------------------------------------------------------------


class TestCreateVehicleErrorHardening:
    """POST /api/v1/carriers/{client_id}/vehicles/ — CORS error-hardening.

    An unhandled exception in create_vehicle previously bypassed CORSMiddleware,
    causing the browser to report a CORS error instead of a real error.  These
    tests prove that any exception is converted to a proper JSON HTTPException
    (with a ``detail`` field) so FastAPI passes it through the middleware stack
    and CORS headers are attached.
    """

    @pytest.mark.asyncio
    async def test_create_vehicle_happy_path_returns_201(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Successful create returns 201 with the new vehicle resource."""
        tc = await _make_client(db, "CEH111111", "Create Error Happy")
        await _add_membership(db, admin_user, tc)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"unit_number": "CEH-001", "type": "tractor", "status": "active"},
        )

        assert response.status_code == 201
        assert response.json()["unit_number"] == "CEH-001"

    @pytest.mark.asyncio
    async def test_create_vehicle_domain_validation_error_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DomainValidationError from fleet_service.create_vehicle is surfaced as 400."""
        tc = await _make_client(db, "CEH222222", "Create Error 400")
        await _add_membership(db, admin_user, tc)

        with patch("src.api.v1.endpoints.vehicles.fleet_service") as mock_fleet:
            mock_fleet.create_vehicle = AsyncMock(
                side_effect=DomainValidationError("unit_number already exists")
            )

            response = await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"unit_number": "CEH-DUP", "type": "tractor", "status": "active"},
            )

        assert response.status_code == 400
        data = response.json()
        assert "detail" in data
        assert "unit_number already exists" in data["detail"]

    @pytest.mark.asyncio
    async def test_create_vehicle_generic_exception_returns_500_json(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """RuntimeError from fleet_service.create_vehicle becomes a 500 JSON response.

        This is the core CORS-bypass bug: an unhandled exception skips
        CORSMiddleware and the browser sees a network error instead of a JSON
        error body.  With the guard in place, the exception is caught and
        re-raised as HTTPException(500), which FastAPI routes through the full
        middleware stack (including CORSMiddleware).
        """
        tc = await _make_client(db, "CEH333333", "Create Error 500")
        await _add_membership(db, admin_user, tc)

        with patch("src.api.v1.endpoints.vehicles.fleet_service") as mock_fleet:
            mock_fleet.create_vehicle = AsyncMock(
                side_effect=RuntimeError("DB constraint violation")
            )

            response = await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"unit_number": "CEH-ERR", "type": "tractor", "status": "active"},
            )

        # Must be 500 with a JSON body — NOT an unhandled exception that would
        # strip CORS headers.
        assert response.status_code == 500
        data = response.json()
        assert "detail" in data
        # Exact, and deliberately not the exception's own text: ``str(exc)``
        # on a database error carries the statement and its bound parameters.
        assert data["detail"] == "Failed to create vehicle"
        assert "DB constraint violation" not in data["detail"]

    @pytest.mark.asyncio
    async def test_create_vehicle_database_failure_returns_handled_500_and_logs(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        caplog: pytest.LogCaptureFixture,
    ):
        """A failed *flush* still returns the handled 500, with the line why.

        ``test_create_vehicle_generic_exception_returns_500_json`` raises
        ``RuntimeError`` from a mock, which leaves the session healthy, so it
        passes whether or not the handler survives the failure that actually
        happens. A failed flush rolls the transaction back and expires every
        instance in the session, so reading ``client.id`` in the handler is a
        reload, and an ORM reload inside an ``except`` clause raises there.
        The caller then gets the *unhandled* 500 and nothing is logged — which
        is why ENG-849's requests are in Logfire with no
        ``create_vehicle_failed`` behind any of them.
        """
        tc = await _make_client(db, "CEH444444", "Create Error DB")
        await _add_membership(db, admin_user, tc)
        # Read the ids now: the failure below expires every instance in the
        # shared session, so reading them afterwards is the thing under test.
        carrier_id, actor_id = tc.id, admin_user.id

        with (
            patch("src.api.v1.endpoints.vehicles.fleet_service") as mock_fleet,
            caplog.at_level(logging.ERROR),
        ):
            mock_fleet.create_vehicle = AsyncMock(
                side_effect=_fail_the_flush(carrier_id)
            )

            response = await client.post(
                f"/api/v1/carriers/{carrier_id}/vehicles/",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"unit_number": "CEH-DB", "type": "tractor", "status": "active"},
            )

        assert response.status_code == 500
        assert response.json()["detail"] == "Failed to create vehicle"

        logged = _logged_event(caplog, "create_vehicle_failed")
        assert logged["client_id"] == carrier_id
        assert logged["user_id"] == actor_id
        # The cause reaches the operator, and the rendered traceback is what
        # says the whole logging call ran on the broken session rather than
        # only its arguments being computable.
        assert "unit_number" in logged["error"]
        assert "IntegrityError" in logged["exception"]

        # The request left the shared session needing one.
        await db.rollback()


# ---------------------------------------------------------------------------
# TestUpdateVehicleErrorHardening
# ---------------------------------------------------------------------------


class TestUpdateVehicleErrorHardening:
    """PATCH /api/v1/carriers/{client_id}/vehicles/{vehicle_id} — CORS error-hardening."""

    @pytest.mark.asyncio
    async def test_update_vehicle_happy_path_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Successful update returns 200 with the updated resource."""
        tc = await _make_client(db, "UEH111111", "Update Error Happy")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "UEH-001")

        response = await client.patch(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"notes": "happy path note"},
        )

        assert response.status_code == 200
        assert response.json()["notes"] == "happy path note"

    @pytest.mark.asyncio
    async def test_update_vehicle_domain_validation_error_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DomainValidationError from fleet_service.update_vehicle is surfaced as 400."""
        tc = await _make_client(db, "UEH222222", "Update Error 400")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "UEH-002")

        with patch("src.api.v1.endpoints.vehicles.fleet_service") as mock_fleet:
            mock_fleet.update_vehicle = AsyncMock(
                side_effect=DomainValidationError("invalid status transition")
            )

            response = await client.patch(
                f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"notes": "trigger error"},
            )

        assert response.status_code == 400
        data = response.json()
        assert "detail" in data
        assert "invalid status transition" in data["detail"]

    @pytest.mark.asyncio
    async def test_update_vehicle_generic_exception_returns_500_json(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """RuntimeError from fleet_service.update_vehicle becomes a 500 JSON response.

        Without the guard, this was an unhandled exception that bypassed
        CORSMiddleware.  With the guard, it is a proper HTTPException(500) that
        travels through the full middleware stack.
        """
        tc = await _make_client(db, "UEH333333", "Update Error 500")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "UEH-003")

        with patch("src.api.v1.endpoints.vehicles.fleet_service") as mock_fleet:
            mock_fleet.update_vehicle = AsyncMock(
                side_effect=RuntimeError("unexpected DB error")
            )

            response = await client.patch(
                f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"notes": "trigger error"},
            )

        assert response.status_code == 500
        data = response.json()
        assert "detail" in data
        # Exact, and deliberately not the exception's own text: ``str(exc)``
        # on a database error carries the statement and its bound parameters.
        assert data["detail"] == "Failed to update vehicle"
        assert "unexpected DB error" not in data["detail"]

    @pytest.mark.asyncio
    async def test_update_vehicle_database_failure_returns_handled_500_and_logs(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        caplog: pytest.LogCaptureFixture,
    ):
        """The write path's other half of ENG-849.

        ``update_vehicle`` reads ``vehicle.id`` in its handler, which a failed
        flush expires exactly as it expires ``client.id`` on create. See
        ``test_create_vehicle_database_failure_returns_handled_500_and_logs``
        for why a mocked ``RuntimeError`` cannot show it.
        """
        tc = await _make_client(db, "UEH444444", "Update Error DB")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "UEH-004")
        carrier_id, vehicle_id, actor_id = tc.id, vehicle.id, admin_user.id

        with (
            patch("src.api.v1.endpoints.vehicles.fleet_service") as mock_fleet,
            caplog.at_level(logging.ERROR),
        ):
            mock_fleet.update_vehicle = AsyncMock(
                side_effect=_fail_the_flush(carrier_id)
            )

            response = await client.patch(
                f"/api/v1/carriers/{carrier_id}/vehicles/{vehicle_id}",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"notes": "trigger error"},
            )

        assert response.status_code == 500
        assert response.json()["detail"] == "Failed to update vehicle"

        logged = _logged_event(caplog, "update_vehicle_failed")
        assert logged["vehicle_id"] == vehicle_id
        assert logged["user_id"] == actor_id
        assert "unit_number" in logged["error"]
        assert "IntegrityError" in logged["exception"]

        # The request left the shared session needing one.
        await db.rollback()


# ---------------------------------------------------------------------------
# TestScanRegistration
# ---------------------------------------------------------------------------


async def _add_viewer_role(db: AsyncSession, user: User, client: Client) -> None:
    """Give the user the carrier's read-only role and nothing else.

    Only the ``user_carrier_roles`` row is written: under RBAC v2 that alone
    grants carrier access, and a denial test that also handed out the legacy
    membership row would be proving less than it appears to.
    """
    from fleetmule_core.models.carrier_role import CarrierRole
    from fleetmule_core.models.user_carrier_role import UserCarrierRole
    from sqlmodel import select

    result = await db.exec(select(CarrierRole).where(CarrierRole.name == "viewer"))
    role = result.one()
    db.add(
        UserCarrierRole(user_id=user.id, carrier_id=client.id, carrier_role_id=role.id)
    )
    await db.commit()


def _patch_extractor(**kwargs):
    """Patch the extractor where the endpoint imports it from.

    The handler imports it inside the function body, so the patch has to land
    on the ``fleetmule_core`` module rather than on a name bound in ``src``.
    """
    return patch(
        "fleetmule_core.services.docs.documents.extract_vehicle_registration_data",
        **kwargs,
    )


def _extracted_registration(**overrides):
    """Build the extractor's own output type, the way the extractor builds it."""
    from fleetmule_core.services.docs.documents import (
        ExtractedVehicleRegistrationData,
    )

    fields = {
        "vin": "3akj hhdr 8nls u9999",
        "make": "  FREIGHTLINER ",
        "model": "Cascadia",
        "year": 2022,
        "unit_number": " TRK-129 ",
        "license_plate": " XYZ-7788 ",
        "license_plate_state": "Illinois",
        "vehicle_type": "tractor",
        "gross_vehicle_weight": "80,000 lb",
        # Read off the card but deliberately not returned — the form has
        # nowhere to show them, and the response asserts they are absent.
        "registration_expiry": date(2027, 3, 31),
        "registered_owner": "Ruzimboy Trucking LLC",
        "registered_address": "1 Fleet Way, Chicago IL",
        "color": "White",
        "confidence_score": 0.93,
    }
    fields.update(overrides)
    return ExtractedVehicleRegistrationData(**fields)


class TestScanRegistration:
    """POST /api/v1/carriers/{client_id}/vehicles/scan-registration"""

    @pytest.mark.asyncio
    async def test_scan_registration_returns_prefill_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A cab card scan comes back as form fields, normalised, with no writes."""
        tc = await _make_client(db, "SR111111", "Scan Registration Happy")
        await _add_membership(db, admin_user, tc)

        with _patch_extractor(new=AsyncMock(return_value=_extracted_registration())):
            response = await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/scan-registration",
                files={
                    "file": (
                        "cabcard.jpg",
                        b"\xff\xd8\xff-not-a-real-jpeg",
                        "image/jpeg",
                    )
                },
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["vin"] == "3AKJHHDR8NLSU9999"
        assert data["make"] == "FREIGHTLINER"
        assert data["model"] == "Cascadia"
        assert data["year"] == 2022
        assert data["license_plate"] == "XYZ-7788"
        assert data["license_plate_state"] == "IL"
        assert data["gvwr"] == "80,000 lb"
        assert data["unit_number"] == "TRK-129"
        assert data["confidence_score"] == 0.93
        # The extractor returned these too; the form has nowhere to show them,
        # so nothing unreviewable travels toward a create call.
        assert "registration_expiry" not in data
        assert "registered_owner" not in data
        assert "registered_address" not in data
        assert "color" not in data

        # Nothing is persisted — the user reviews the fields first.
        from sqlmodel import select

        rows = await db.exec(select(Vehicle).where(Vehicle.client_id == tc.id))
        assert rows.all() == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("dot", "read", "expected"),
        [
            ("SR222221", None, None),
            ("SR222222", "   ", None),
            ("SR222223", "X" * (VEHICLE_UNIT_NUMBER_MAX_LENGTH + 1), None),
            (
                "SR222224",
                "X" * VEHICLE_UNIT_NUMBER_MAX_LENGTH,
                "X" * VEHICLE_UNIT_NUMBER_MAX_LENGTH,
            ),
            ("SR222225", " TRK-129 ", "TRK-129"),
        ],
        ids=["absent", "blank", "wider-than-the-column", "at-the-limit", "padded"],
    )
    async def test_unit_number_normalisation(
        self,
        dot: str,
        read: str | None,
        expected: str | None,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """What the endpoint does with each shape of unit number it can read.

        Absence has one spelling on the way out: the response type promises
        ``string | null``, and a blank read returned as ``""`` would be a
        second one, which a consumer testing ``!== null`` reads as a value.

        A read wider than the column is dropped rather than truncated, the
        same rule the year and the plate state already follow — the form
        prefills what comes back, the user has no reason to doubt it, and
        this is the field they cannot submit without.
        """
        tc = await _make_client(db, dot, f"Scan Unit {dot}")
        await _add_membership(db, admin_user, tc)

        with _patch_extractor(
            new=AsyncMock(return_value=_extracted_registration(unit_number=read))
        ):
            response = await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/scan-registration",
                files={
                    "file": (
                        "cabcard.jpg",
                        b"\xff\xd8\xff-not-a-real-jpeg",
                        "image/jpeg",
                    )
                },
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        assert response.json()["unit_number"] == expected

    @pytest.mark.asyncio
    async def test_scan_registration_accepts_a_pdf_cab_card(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Cab cards arrive as PDFs as often as photographs, and the reported
        one was a PDF. The resize step must hand those straight back.
        """
        tc = await _make_client(db, "SR999999", "Scan Registration PDF")
        await _add_membership(db, admin_user, tc)

        extractor = AsyncMock(return_value=_extracted_registration())
        with _patch_extractor(new=extractor):
            response = await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/scan-registration",
                files={
                    "file": ("f2504.pdf", b"%PDF-1.7\n1 0 obj\n", "application/pdf")
                },
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        assert response.json()["make"] == "FREIGHTLINER"
        sent = extractor.await_args.args[0]
        assert sent.startswith(b"%PDF"), "a PDF must reach the extractor as a PDF"

    @pytest.mark.asyncio
    async def test_scan_registration_drops_unresolvable_plate_state(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A state that will not reduce to a code comes back null; the column
        is max_length=5, so passing one through would fail at creation.
        """
        tc = await _make_client(db, "SR222222", "Scan Registration State")
        await _add_membership(db, admin_user, tc)

        with _patch_extractor(
            new=AsyncMock(
                return_value=_extracted_registration(
                    license_plate_state="Baja California"
                )
            )
        ):
            response = await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/scan-registration",
                files={"file": ("cabcard.jpg", b"bytes", "image/jpeg")},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        assert response.json()["license_plate_state"] is None

    @pytest.mark.asyncio
    async def test_scan_registration_drops_an_impossible_year(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A year no vehicle can hold comes back null rather than on the form."""
        tc = await _make_client(db, "SR121212", "Scan Registration Year")
        await _add_membership(db, admin_user, tc)

        with _patch_extractor(
            new=AsyncMock(return_value=_extracted_registration(year=223))
        ):
            response = await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/scan-registration",
                files={"file": ("cabcard.jpg", b"bytes", "image/jpeg")},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        assert response.json()["year"] is None

    @pytest.mark.asyncio
    async def test_scan_registration_rejects_unreadable_media_type(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A file the vision model cannot read is refused before it is sent.

        Typed from the bytes, so renaming a document to .jpg does not get it in.
        """
        tc = await _make_client(db, "SR666666", "Scan Registration Media")
        await _add_membership(db, admin_user, tc)

        extractor = AsyncMock(return_value=_extracted_registration())
        with _patch_extractor(new=extractor):
            response = await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/scan-registration",
                files={
                    "file": (
                        "cabcard.docx",
                        b"PK-not-a-document",
                        "application/vnd.openxmlformats-officedocument"
                        ".wordprocessingml.document",
                    )
                },
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 400
        extractor.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_scan_registration_accepts_an_untyped_upload(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A phone often sends a photo as application/octet-stream.

        The bytes say JPEG, and that is what the check goes on.
        """
        tc = await _make_client(db, "SR141414", "Scan Registration Untyped")
        await _add_membership(db, admin_user, tc)

        with _patch_extractor(new=AsyncMock(return_value=_extracted_registration())):
            response = await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/scan-registration",
                files={
                    "file": (
                        "cabcard",
                        b"\xff\xd8\xff\xe0 not really a jpeg body",
                        "application/octet-stream",
                    )
                },
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        assert response.json()["make"] == "FREIGHTLINER"

    @pytest.mark.asyncio
    async def test_scan_registration_empty_file_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """An empty upload is rejected before the vision call."""
        tc = await _make_client(db, "SR333333", "Scan Registration Empty")
        await _add_membership(db, admin_user, tc)

        extractor = AsyncMock(return_value=_extracted_registration())
        with _patch_extractor(new=extractor):
            response = await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/scan-registration",
                files={"file": ("empty.jpg", b"", "image/jpeg")},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 400
        extractor.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_scan_registration_oversized_file_returns_413(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Too large is refused, and refused before the vision call."""
        tc = await _make_client(db, "SR888888", "Scan Registration Oversize")
        await _add_membership(db, admin_user, tc)

        extractor = AsyncMock(return_value=_extracted_registration())
        with (
            patch("src.api.v1.endpoints.vehicles.MAX_REGISTRATION_FILE_SIZE", 8),
            _patch_extractor(new=extractor),
        ):
            response = await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/scan-registration",
                files={"file": ("cabcard.jpg", b"far too many bytes", "image/jpeg")},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 413
        extractor.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_scan_registration_extraction_failure_returns_502(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A vision failure answers 502 with a message the user can act on.

        The deadline case is covered separately; this one carries a message.
        """
        tc = await _make_client(db, "SR444444", "Scan Registration Failure")
        await _add_membership(db, admin_user, tc)

        with _patch_extractor(
            new=AsyncMock(side_effect=RuntimeError("vision provider rejected request"))
        ):
            response = await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/scan-registration",
                files={"file": ("cabcard.jpg", b"bytes", "image/jpeg")},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 502
        assert "by hand" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_scan_registration_resizes_off_the_event_loop(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The resize is CPU-bound, so it must not run on the loop thread.

        Asserted by identity rather than by wall clock: a timing test of this
        would be one more flaky one.
        """
        tc = await _make_client(db, "SR131313", "Scan Registration Thread")
        await _add_membership(db, admin_user, tc)

        ran_on = {}

        def _record_thread(content: bytes) -> bytes:
            ran_on["thread"] = threading.get_ident()
            return content

        with (
            patch(
                "fleetmule_core.services.docs.documents.preprocess_image",
                new=_record_thread,
            ),
            _patch_extractor(new=AsyncMock(return_value=_extracted_registration())),
        ):
            response = await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/scan-registration",
                files={"file": ("cabcard.jpg", b"bytes", "image/jpeg")},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        assert ran_on["thread"] != threading.get_ident()

    @pytest.mark.asyncio
    async def test_scan_registration_times_out_rather_than_hanging(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The vision agent has no deadline of its own, so this one bounds it.

        A call cancelled this way carries no message, which is why the handler
        logs the exception type as its own field.
        """
        tc = await _make_client(db, "SR777777", "Scan Registration Timeout")
        await _add_membership(db, admin_user, tc)

        async def _never_answers(*_args, **_kwargs):
            await asyncio.Event().wait()

        with (
            patch(
                "src.api.v1.endpoints.vehicles.REGISTRATION_SCAN_TIMEOUT_SECONDS",
                0.05,
            ),
            _patch_extractor(new=_never_answers),
        ):
            # Bounded so a regression fails here in seconds rather than sitting
            # on the suite's 120s budget.
            response = await asyncio.wait_for(
                client.post(
                    f"/api/v1/carriers/{tc.id}/vehicles/scan-registration",
                    files={"file": ("cabcard.jpg", b"bytes", "image/jpeg")},
                    headers={"Authorization": f"Bearer {admin_token}"},
                ),
                timeout=5,
            )

        assert response.status_code == 502
        assert "by hand" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_scan_registration_requires_fleet_manage(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """A viewer on this carrier is refused the scan.

        The read-only call is the control: without it a 403 could just as well
        mean the caller cannot reach the carrier at all.
        """
        tc = await _make_client(db, "SR555555", "Scan Registration Viewer")
        await _add_viewer_role(db, test_user, tc)

        readable = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert readable.status_code == 200

        extractor = AsyncMock(return_value=_extracted_registration())
        with _patch_extractor(new=extractor):
            response = await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/scan-registration",
                files={"file": ("cabcard.jpg", b"bytes", "image/jpeg")},
                headers={"Authorization": f"Bearer {test_token}"},
            )

        assert response.status_code == 403
        extractor.assert_not_awaited()


# ---------------------------------------------------------------------------
# TestVehiclesListExcludingAStatus — ENG-615
# ---------------------------------------------------------------------------


@requires_eng615_core
class TestVehiclesListExcludingAStatus:
    """The fleet list's "Active" tab is not one status.

    It asked for ``status=active`` exactly, so a unit parked on
    ``maintenance`` or ``out_of_service`` matched none of the three tabs and
    was reachable only through search — reported against unit 0500. Every
    assertion compares the whole page: the carrier holds four units, so
    dropping the predicate under test returns all of them and the equality
    fails, which an ``in`` check would pass over.
    """

    async def _fleet(self, db, admin_user, usdot: str, name: str) -> Client:
        """A carrier with one unit in each status."""
        tc = await _make_client(db, usdot, name)
        await _add_membership(db, admin_user, tc)
        for unit_number, unit_status in (
            ("0100", "active"),
            ("0500", "maintenance"),
            ("0600", "out_of_service"),
            ("0700", "inactive"),
        ):
            vehicle = await _make_vehicle(db, tc.id, unit_number)
            vehicle.status = unit_status
            await vehicle.save(db)
        return tc

    async def _list(self, client, admin_token, tc, **params) -> list[str]:
        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            params={"sort_by": "unit_number", "sort_order": "asc", **params},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        return [v["unit_number"] for v in response.json()["items"]]

    @pytest.mark.asyncio
    async def test_excluding_inactive_lists_the_unit_in_the_shop(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The reported failure, end to end: unit 0500 belongs in the fleet."""
        tc = await self._fleet(db, admin_user, "VLXSTA01", "Exclude Inactive")

        assert await self._list(client, admin_token, tc, exclude_status="inactive") == [
            "0100",
            "0500",
            "0600",
        ]

    @pytest.mark.asyncio
    async def test_status_still_narrows_to_exactly_one(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The new parameter must not cost the old one its meaning."""
        tc = await self._fleet(db, admin_user, "VLXSTA02", "Status Still Narrows")

        assert await self._list(client, admin_token, tc, status="active") == ["0100"]

    @pytest.mark.asyncio
    async def test_an_unknown_status_is_refused_rather_than_ignored(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A typo that fell through as "exclude nothing" would answer a
        narrowed question with the whole fleet and look like it worked."""
        tc = await self._fleet(db, admin_user, "VLXSTA03", "Unknown Status")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/",
            params={"exclude_status": "retired"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422
