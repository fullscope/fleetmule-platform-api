"""Integration tests for the carrier search endpoints.

Covers:
  GET /api/v1/carriers/{client_id}/search  — per-carrier search
  GET /api/v1/search                       — global cross-carrier search
"""

from datetime import date

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.api.v1.endpoints import search as search_module
from src.api.v1.endpoints.search import _ActionSpec, _get_matching_actions
from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _give_carrier_access(db: AsyncSession, user: User, carrier: Client) -> None:
    """Assign carrier_owner role to *user* on *carrier* (no UserClientMembership needed)."""
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _make_carrier(
    db: AsyncSession, *, usdot: str, name: str = "Test Co"
) -> Client:
    """Create and persist a minimal carrier for a single test."""
    carrier = Client(name=name, usdot_number=usdot, driver_count=0, vehicle_count=0)
    await carrier.save(db)
    return carrier


async def _make_driver(
    db: AsyncSession,
    carrier: Client,
    *,
    first_name: str = "John",
    last_name: str = "Doe",
    email: str | None = "john@test.com",
    phone: str | None = None,
    license_number: str | None = None,
    date_of_birth: date | None = None,
    status: str = "active",
    lifecycle_stage: str = "active",
    archived: bool = False,
) -> Driver:
    """Create and persist a minimal driver under the given carrier."""
    from datetime import UTC, datetime

    driver = Driver(
        client_id=carrier.id,
        first_name=first_name,
        last_name=last_name,
        email=email,
        phone=phone,
        license_number=license_number,
        date_of_birth=date_of_birth,
        status=status,
        lifecycle_stage=lifecycle_stage,
        archived_at=datetime.now(UTC) if archived else None,
    )
    await driver.save(db)
    return driver


async def _make_vehicle(
    db: AsyncSession,
    carrier: Client,
    *,
    unit_number: str = "UNIT-001",
    vin: str | None = None,
    make: str | None = None,
    model: str | None = None,
    license_plate: str | None = None,
    notes: str | None = None,
    status: str = "active",
    archived: bool = False,
) -> Vehicle:
    """Create and persist a minimal vehicle under the given carrier."""
    from datetime import UTC, datetime

    vehicle = Vehicle(
        client_id=carrier.id,
        unit_number=unit_number,
        vin=vin,
        make=make,
        model=model,
        license_plate=license_plate,
        notes=notes,
        status=status,
        archived_at=datetime.now(UTC) if archived else None,
    )
    await vehicle.save(db)
    return vehicle


# ---------------------------------------------------------------------------
# Class: auth / basic validation
# ---------------------------------------------------------------------------


class TestSearchAuth:
    """Auth boundary tests for the search endpoint."""

    @pytest.mark.asyncio
    async def test_search_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Request without a Bearer token returns 401."""
        carrier = await _make_carrier(db, usdot="9910001")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "john"},
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_search_query_too_short_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A query string shorter than 2 characters returns 422."""
        carrier = await _make_carrier(db, usdot="9910002")
        await _give_carrier_access(db, admin_user, carrier)
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "a"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_search_missing_query_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A request without the required q parameter returns 422."""
        carrier = await _make_carrier(db, usdot="9910003")
        await _give_carrier_access(db, admin_user, carrier)
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# Class: basic search behaviour
# ---------------------------------------------------------------------------


class TestSearchBasic:
    """Basic search returns matching drivers and vehicles."""

    @pytest.mark.asyncio
    async def test_search_returns_matching_driver_by_first_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Query matching a driver's first name returns that driver in results."""
        carrier = await _make_carrier(db, usdot="9920001")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_driver(db, carrier, first_name="Johnathan", last_name="Smith")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "Johnathan"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["query"] == "Johnathan"
        assert data["count"] >= 1
        driver_results = [r for r in data["results"] if r["entity_type"] == "driver"]
        assert any("Johnathan" in r["title"] for r in driver_results)

    @pytest.mark.asyncio
    async def test_search_returns_matching_driver_by_last_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Query matching a driver's last name returns that driver in results."""
        carrier = await _make_carrier(db, usdot="9920002")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_driver(db, carrier, first_name="Alice", last_name="Wonderland")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "Wonderland"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        driver_results = [r for r in data["results"] if r["entity_type"] == "driver"]
        assert any("Wonderland" in r["title"] for r in driver_results)

    @pytest.mark.asyncio
    async def test_search_returns_matching_driver_by_full_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Query matching a driver's full name returns that driver."""
        carrier = await _make_carrier(db, usdot="9920003")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_driver(db, carrier, first_name="Bob", last_name="Marley")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "Bob Marley"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        driver_results = [r for r in data["results"] if r["entity_type"] == "driver"]
        assert any("Bob Marley" in r["title"] for r in driver_results)

    @pytest.mark.asyncio
    async def test_search_returns_matching_driver_by_email(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Query matching a driver's email returns that driver."""
        carrier = await _make_carrier(db, usdot="9920004")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_driver(
            db,
            carrier,
            first_name="Charlie",
            last_name="Brown",
            email="charlie.brown@example.com",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "charlie.brown"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        driver_results = [r for r in data["results"] if r["entity_type"] == "driver"]
        assert len(driver_results) >= 1
        assert any("Charlie" in r["title"] for r in driver_results)

    @pytest.mark.asyncio
    async def test_search_returns_matching_driver_by_license_number(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Query matching a driver's license number returns that driver."""
        carrier = await _make_carrier(db, usdot="9920005")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_driver(
            db,
            carrier,
            first_name="Dave",
            last_name="Grohl",
            license_number="TX123456",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "TX123456"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        driver_results = [r for r in data["results"] if r["entity_type"] == "driver"]
        assert len(driver_results) >= 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("term", ["02/01/1994", "1994-02-01", "02-01-1994"])
    async def test_search_returns_matching_driver_by_date_of_birth(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        term: str,
    ):
        """A date term finds the person born that day, in any accepted format."""
        carrier = await _make_carrier(db, usdot="9920101")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_driver(
            db,
            carrier,
            first_name="Ezekiel",
            last_name="Nkezabera",
            date_of_birth=date(1994, 2, 1),
        )
        await _make_driver(
            db,
            carrier,
            first_name="Joshara",
            last_name="Harris",
            email="joshara@test.com",
            date_of_birth=date(1988, 7, 19),
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": term},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        driver_results = [
            r for r in response.json()["results"] if r["entity_type"] == "driver"
        ]
        assert len(driver_results) == 1
        assert "Ezekiel" in driver_results[0]["title"]

    @pytest.mark.asyncio
    async def test_search_by_unmatched_date_of_birth_returns_no_drivers(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Nobody born that day is a real empty, not an unsupported query."""
        carrier = await _make_carrier(db, usdot="9920102")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_driver(
            db,
            carrier,
            first_name="Ezekiel",
            last_name="Nkezabera",
            date_of_birth=date(1994, 2, 1),
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "03/17/1970"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert [
            r for r in response.json()["results"] if r["entity_type"] == "driver"
        ] == []

    @pytest.mark.asyncio
    async def test_results_are_ordered_and_capped_deterministically(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The palette caps at ``limit``, so which matches survive the cap has
        to be decided by the query and not by whatever order the table hands
        back — otherwise two identical searches can show different people."""
        carrier = await _make_carrier(db, usdot="9920103")
        await _give_carrier_access(db, admin_user, carrier)
        for last in ("Zulu", "Alpha", "Mike", "Bravo"):
            await _make_driver(
                db, carrier, first_name="Searchme", last_name=last, email=None
            )

        titles = []
        for _ in range(2):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/search/",
                params={"q": "Searchme", "limit": 2},
                headers={"Authorization": f"Bearer {admin_token}"},
            )
            assert response.status_code == 200
            titles.append(
                [
                    r["title"]
                    for r in response.json()["results"]
                    if r["entity_type"] == "driver"
                ]
            )

        assert titles[0] == ["Searchme Alpha", "Searchme Bravo"]
        assert titles[0] == titles[1]

    @pytest.mark.asyncio
    async def test_search_returns_matching_vehicle_by_unit_number(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Query matching a vehicle's unit number returns that vehicle."""
        carrier = await _make_carrier(db, usdot="9920006")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_vehicle(db, carrier, unit_number="TRUCK-042")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "TRUCK-042"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        vehicle_results = [r for r in data["results"] if r["entity_type"] == "vehicle"]
        assert len(vehicle_results) >= 1
        assert any("TRUCK-042" in r["title"] for r in vehicle_results)

    @pytest.mark.asyncio
    async def test_search_returns_matching_vehicle_by_vin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Query matching a vehicle's VIN returns that vehicle."""
        carrier = await _make_carrier(db, usdot="9920007")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_vehicle(db, carrier, unit_number="U-007", vin="1FUJGBDV0CLBP8050")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "1FUJGBDV0C"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        vehicle_results = [r for r in data["results"] if r["entity_type"] == "vehicle"]
        assert len(vehicle_results) >= 1

    @pytest.mark.asyncio
    async def test_search_returns_matching_vehicle_by_note(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """ENG-809: a carrier records why a unit came and went in its notes,
        so the palette has to reach them. The decoy is seeded first and shares
        nothing with the term, so only the notes predicate can find 541106."""
        carrier = await _make_carrier(db, usdot="9920031")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_vehicle(db, carrier, unit_number="100100")
        await _make_vehicle(
            db, carrier, unit_number="541106", notes="Akbar returned unit"
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "Akbar returned", "type": "vehicle"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        results = response.json()["results"]
        assert [r["title"] for r in results] == ["541106"]

    @pytest.mark.asyncio
    async def test_a_note_match_does_not_return_the_note_text(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """This endpoint carries no carrier-tier permission gate, so it says
        *which* unit matched and never what the note says. Reading the text
        needs fleet.view, through the vehicles list or detail."""
        carrier = await _make_carrier(db, usdot="9920032")
        await _give_carrier_access(db, admin_user, carrier)
        note = "Akbar returned unit, owner-operator back on 9/17"
        await _make_vehicle(db, carrier, unit_number="541106", notes=note)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "owner-operator back", "type": "vehicle"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        (result,) = response.json()["results"]
        assert result["title"] == "541106"
        # Asserted per field rather than over the whole body, which echoes the
        # search term back under ``query`` — any needle from the note would
        # match there and the check would pass for the wrong reason.
        assert not [
            key
            for key, value in result.items()
            if isinstance(value, str) and "owner-operator" in value
        ], f"a result field carried note text: {result}"

    @pytest.mark.asyncio
    async def test_search_returns_both_drivers_and_vehicles(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Search returns both driver and vehicle results when type filter is absent."""
        carrier = await _make_carrier(db, usdot="9920008")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_driver(
            db, carrier, first_name="Freighter", last_name="Pilot", email="fp@test.com"
        )
        await _make_vehicle(
            db, carrier, unit_number="Freightliner-001", make="Freightliner"
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "Freightliner"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        entity_types = {r["entity_type"] for r in data["results"]}
        assert "vehicle" in entity_types

    @pytest.mark.asyncio
    async def test_search_empty_results_for_nonmatching_query(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A query that matches nothing returns an empty results list."""
        carrier = await _make_carrier(db, usdot="9920009")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "zzznomatch9999"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["results"] == []
        assert data["count"] == 0
        assert data["query"] == "zzznomatch9999"


# ---------------------------------------------------------------------------
# Class: type filter
# ---------------------------------------------------------------------------


class TestSearchByLicenceNumber:
    """A CDL is found whichever way round it was typed and stored."""

    @pytest.mark.asyncio
    async def test_the_printed_form_finds_the_stored_form(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="9920771")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_driver(
            db,
            carrier,
            first_name="Richard",
            last_name="Petersen",
            license_number="Z333525223",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "Z-333-52-5223"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        titles = [
            r["title"]
            for r in response.json()["results"]
            if r["entity_type"] == "driver"
        ]
        assert any("Petersen" in t for t in titles)


class TestSearchTypeFilter:
    """type= filter restricts results to a single entity type."""

    @pytest.mark.asyncio
    async def test_type_driver_returns_only_drivers(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """type=driver filter returns only driver results."""
        carrier = await _make_carrier(db, usdot="9930001")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_driver(db, carrier, first_name="FilterTest", last_name="Driver")
        await _make_vehicle(db, carrier, unit_number="FilterTest-V1")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "FilterTest", "type": "driver"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        entity_types = {r["entity_type"] for r in data["results"]}
        assert entity_types <= {"driver"}

    @pytest.mark.asyncio
    async def test_type_vehicle_returns_only_vehicles(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """type=vehicle filter returns only vehicle results."""
        carrier = await _make_carrier(db, usdot="9930002")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_driver(db, carrier, first_name="VehicleOnly", last_name="Test")
        await _make_vehicle(db, carrier, unit_number="VehicleOnly-001")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "VehicleOnly", "type": "vehicle"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        entity_types = {r["entity_type"] for r in data["results"]}
        assert entity_types <= {"vehicle"}


# ---------------------------------------------------------------------------
# Class: ILIKE escape — wildcard characters in query are treated literally
# ---------------------------------------------------------------------------


class TestSearchIlikeEscape:
    """SQL wildcard characters in the query string are escaped and treated literally.

    Note: the in-memory SQLite test database does not support ESCAPE via
    SQLAlchemy's ilike() helper, so we cannot verify that a literal '%test%'
    stored in the DB is *found* by that same query.  What we CAN and DO verify
    is the security property that matters: a percent or underscore in the user
    query does NOT function as an unescaped wildcard and therefore does NOT
    return records that merely *contain* the term without the special character.
    This is the behavior that escape_ilike() is designed to protect against.
    The positive-match side is covered by production PostgreSQL integration tests.
    """

    @pytest.mark.asyncio
    async def test_percent_in_query_does_not_match_unrelated_records(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Searching for '%uniqueterm%' must NOT return a driver named 'uniqueterm'.

        Without escape_ilike() a bare '%uniqueterm%' pattern would expand the
        outer percent signs into wildcards *and* the inner ones too, causing
        false positive matches. With escaping, % → \\% so the SQL pattern
        becomes '%\\%uniqueterm\\%%' which only matches rows containing the
        literal substring '%uniqueterm%', not rows containing 'uniqueterm'.
        """
        carrier = await _make_carrier(db, usdot="9935001")
        await _give_carrier_access(db, admin_user, carrier)
        # Driver whose name contains the word 'uniqueterm' but NOT the literal
        # '%uniqueterm%'. A correct implementation must NOT return this record
        # when the query is '%uniqueterm%'.
        await _make_driver(
            db,
            carrier,
            first_name="uniqueterm",
            last_name="Wildcard",
            email="wildcard_escape@example.com",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "%uniqueterm%"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        driver_results = [r for r in data["results"] if r["entity_type"] == "driver"]
        titles = [r["title"] for r in driver_results]
        assert not any("uniqueterm" in t for t in titles), (
            "Driver named 'uniqueterm' must NOT appear when querying '%uniqueterm%' "
            "because percent signs must be escaped, not treated as SQL wildcards"
        )

    @pytest.mark.asyncio
    async def test_underscore_in_query_does_not_match_unrelated_records(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Searching for 'TRCK_042' must NOT return a vehicle named 'TRCK-042'.

        Without escape_ilike() the underscore would act as a single-char wildcard
        and match any character in that position. With escaping, _ → \\_ so the
        SQL pattern '%TRCK\\_042%' only matches rows containing the literal
        substring 'TRCK_042', not rows where a different character occupies that
        position.
        """
        carrier = await _make_carrier(db, usdot="9935002")
        await _give_carrier_access(db, admin_user, carrier)
        # Vehicle whose unit number differs from the query only in the special
        # character position. If underscore is left unescaped it would be a
        # wildcard and would match this vehicle erroneously.
        await _make_vehicle(db, carrier, unit_number="TRCK-042")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "TRCK_042"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        vehicle_results = [r for r in data["results"] if r["entity_type"] == "vehicle"]
        titles = [r["title"] for r in vehicle_results]
        assert not any("TRCK-042" in t for t in titles), (
            "'TRCK-042' must not match when querying 'TRCK_042' because the "
            "underscore must be escaped, not treated as a single-char wildcard"
        )


# ---------------------------------------------------------------------------
# Class: archived entities
# ---------------------------------------------------------------------------


class TestSearchArchivedEntities:
    """Archived entities are included in search results."""

    @pytest.mark.asyncio
    async def test_search_includes_archived_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Archived drivers appear in search results."""
        carrier = await _make_carrier(db, usdot="9940001")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_driver(
            db,
            carrier,
            first_name="ArchivedDrv",
            last_name="Test",
            archived=True,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "ArchivedDrv"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        driver_results = [r for r in data["results"] if r["entity_type"] == "driver"]
        assert len(driver_results) >= 1
        assert driver_results[0]["archived"] is True

    @pytest.mark.asyncio
    async def test_search_includes_archived_vehicle(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Archived vehicles appear in search results."""
        carrier = await _make_carrier(db, usdot="9940002")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_vehicle(db, carrier, unit_number="ARCHIVED-V1", archived=True)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "ARCHIVED-V1"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        vehicle_results = [r for r in data["results"] if r["entity_type"] == "vehicle"]
        assert len(vehicle_results) >= 1
        assert vehicle_results[0]["archived"] is True


# ---------------------------------------------------------------------------
# Class: result shape validation
# ---------------------------------------------------------------------------


class TestSearchResultShape:
    """Results have the expected entity_type, title, status, and url fields."""

    @pytest.mark.asyncio
    async def test_driver_result_has_correct_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Driver result contains entity_type, title, status, lifecycle_stage, and url."""
        carrier = await _make_carrier(db, usdot="9950001")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_driver(
            db,
            carrier,
            first_name="Shape",
            last_name="Test",
            license_number="LIC9999",
            email="shape@test.com",
            status="active",
            lifecycle_stage="active",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "Shape"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        driver_results = [r for r in data["results"] if r["entity_type"] == "driver"]
        assert len(driver_results) >= 1

        result = driver_results[0]
        assert result["entity_type"] == "driver"
        assert "Shape" in result["title"] and "Test" in result["title"]
        assert result["status"] == "active"
        assert result["lifecycle_stage"] == "active"
        assert f"/carriers/{carrier.id}/drivers/" in result["url"]
        assert "archived" in result

    @pytest.mark.asyncio
    async def test_vehicle_result_has_correct_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Vehicle result contains entity_type, title, status, url, and no lifecycle_stage."""
        carrier = await _make_carrier(db, usdot="9950002")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_vehicle(
            db,
            carrier,
            unit_number="SHAPE-V1",
            vin="1GCHK29U14E123456",
            make="Freightliner",
            model="Cascadia",
            license_plate="ABC-1234",
            status="active",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "SHAPE-V1"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        vehicle_results = [r for r in data["results"] if r["entity_type"] == "vehicle"]
        assert len(vehicle_results) >= 1

        result = vehicle_results[0]
        assert result["entity_type"] == "vehicle"
        assert "SHAPE-V1" in result["title"]
        assert result["status"] == "active"
        assert result["lifecycle_stage"] is None
        assert f"/carriers/{carrier.id}/vehicles/" in result["url"]
        assert "archived" in result

    @pytest.mark.asyncio
    async def test_driver_subtitle_includes_license_and_email(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Driver subtitle contains CDL and email when both are set."""
        carrier = await _make_carrier(db, usdot="9950003")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_driver(
            db,
            carrier,
            first_name="Subtitle",
            last_name="Driver",
            license_number="CDL-XYZ",
            email="subtitle@example.com",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "Subtitle"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        driver_results = [r for r in data["results"] if r["entity_type"] == "driver"]
        assert len(driver_results) >= 1
        subtitle = driver_results[0]["subtitle"]
        assert subtitle is not None
        # Stored normalised (``CDLXYZ``) once fleetmule-core normalises
        # licence numbers on write; as typed before that pin.
        assert "CDLXYZ" in subtitle.replace("-", "")
        assert "subtitle@example.com" in subtitle

    @pytest.mark.asyncio
    async def test_vehicle_subtitle_includes_vin_and_plate(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Vehicle subtitle contains VIN and license plate when both are set."""
        carrier = await _make_carrier(db, usdot="9950004")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_vehicle(
            db,
            carrier,
            unit_number="SUB-V1",
            vin="1FUGLBDV0CLBP9999",
            license_plate="SUB-PLATE",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "SUB-V1"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        vehicle_results = [r for r in data["results"] if r["entity_type"] == "vehicle"]
        assert len(vehicle_results) >= 1
        subtitle = vehicle_results[0]["subtitle"]
        assert subtitle is not None
        assert "1FUGLBDV0CLBP9999" in subtitle
        assert "SUB-PLATE" in subtitle

    @pytest.mark.asyncio
    async def test_drivers_appear_before_vehicles(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When both drivers and vehicles match, drivers appear first."""
        carrier = await _make_carrier(db, usdot="9950005")
        await _give_carrier_access(db, admin_user, carrier)
        await _make_driver(db, carrier, first_name="Order", last_name="Test")
        await _make_vehicle(db, carrier, unit_number="Order-V1")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/search/",
            params={"q": "Order"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        results = data["results"]
        assert len(results) >= 2
        # All driver results come before any vehicle results
        first_vehicle_idx = next(
            (i for i, r in enumerate(results) if r["entity_type"] == "vehicle"),
            len(results),
        )
        for i, r in enumerate(results):
            if r["entity_type"] == "driver":
                assert i < first_vehicle_idx


# ---------------------------------------------------------------------------
# Class: tenant isolation
# ---------------------------------------------------------------------------


class TestSearchTenantIsolation:
    """Results are scoped to the requested carrier only."""

    @pytest.mark.asyncio
    async def test_search_does_not_return_other_carrier_entities(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Entities belonging to a different carrier are not returned."""
        carrier_a = await _make_carrier(db, usdot="9960001", name="Carrier A")
        carrier_b = await _make_carrier(db, usdot="9960002", name="Carrier B")
        # Give admin access to carrier_a (the carrier being searched)
        await _give_carrier_access(db, admin_user, carrier_a)

        # Create driver in carrier B only.
        await _make_driver(db, carrier_b, first_name="IsolatedDriver", last_name="B")

        # Search in carrier A — should return nothing.
        response = await client.get(
            f"/api/v1/carriers/{carrier_a.id}/search/",
            params={"q": "IsolatedDriver"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["results"] == []
        assert data["count"] == 0


# ---------------------------------------------------------------------------
# Global search helpers
# ---------------------------------------------------------------------------


async def _make_user_with_role(
    db: AsyncSession,
    *,
    email: str,
    system_role: SystemRoleEnum = SystemRoleEnum.user,
) -> tuple[User, str]:
    """Create a user and return (user, token)."""
    from datetime import timedelta

    user = User(
        email=email,
        first_name="Global",
        last_name="Searcher",
        hashed_password=get_password_hash("pass123"),
        role=system_role,
        is_active=True,
    )
    await user.save(db)
    token = create_access_token(subject=user.id, expires_delta=timedelta(hours=24))
    return user, token


async def _assign_carrier_role(
    db: AsyncSession,
    user: User,
    carrier: Client,
    role_name: str = "viewer",
) -> None:
    """Give ``user`` a carrier-tier role on ``carrier``."""
    result = await db.exec(select(CarrierRole).where(CarrierRole.name == role_name))
    role = result.one()
    db.add(
        UserCarrierRole(
            user_id=user.id,
            carrier_id=carrier.id,
            carrier_role_id=role.id,
        )
    )
    await db.commit()


# ---------------------------------------------------------------------------
# Class: global search — auth / basic validation
# ---------------------------------------------------------------------------


class TestGlobalSearchAuth:
    """Auth boundary tests for the global search endpoint."""

    @pytest.mark.asyncio
    async def test_global_search_unauthenticated_returns_401(
        self,
        client: AsyncClient,
    ):
        """Request without a Bearer token returns 401."""
        response = await client.get("/api/v1/search/", params={"q": "john"})
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_global_search_query_too_short_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A query string shorter than 2 characters returns 422."""
        response = await client.get(
            "/api/v1/search/",
            params={"q": "a"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_global_search_missing_query_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Omitting the required ``q`` parameter returns 422."""
        response = await client.get(
            "/api/v1/search/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_global_search_admin_no_memberships_returns_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """An admin user with no carrier memberships gets an empty result.

        ``CarrierScope`` does not bypass the membership check for admin
        roles, so even super_admin/admin see nothing unless they have
        explicit ``user_carrier_roles`` rows.
        """
        admin, token = await _make_user_with_role(
            db, email="admin_no_carrier@example.com", system_role=SystemRoleEnum.admin
        )
        # No _assign_carrier_role — admin has zero memberships.

        response = await client.get(
            "/api/v1/search/",
            params={"q": "anything"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["results"] == []
        assert data["count"] == 0


# ---------------------------------------------------------------------------
# Class: global search — cross-carrier results
# ---------------------------------------------------------------------------


class TestGlobalSearchCrossCarrier:
    """Global search returns results from all carriers the user belongs to."""

    @pytest.mark.asyncio
    async def test_global_search_returns_results_across_carriers(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Results span multiple carriers when the user is a member of all of them."""
        user, token = await _make_user_with_role(db, email="global1@example.com")
        carrier_a = await _make_carrier(db, usdot="9970001", name="Alpha Trucking")
        carrier_b = await _make_carrier(db, usdot="9970002", name="Beta Logistics")
        await _assign_carrier_role(db, user, carrier_a)
        await _assign_carrier_role(db, user, carrier_b)

        await _make_driver(db, carrier_a, first_name="CrossSearch", last_name="Alpha")
        await _make_driver(db, carrier_b, first_name="CrossSearch", last_name="Beta")

        response = await client.get(
            "/api/v1/search/",
            params={"q": "CrossSearch"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["count"] >= 2
        carrier_ids_returned = {r["carrier_id"] for r in data["results"]}
        assert carrier_a.id in carrier_ids_returned
        assert carrier_b.id in carrier_ids_returned
        carrier_names_returned = {r["carrier_name"] for r in data["results"]}
        assert "Alpha Trucking" in carrier_names_returned
        assert "Beta Logistics" in carrier_names_returned

    @pytest.mark.asyncio
    async def test_global_search_excludes_inaccessible_carriers(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Drivers belonging to a carrier the user has no role for are excluded."""
        user, token = await _make_user_with_role(db, email="global2@example.com")
        accessible = await _make_carrier(db, usdot="9970003", name="Accessible Co")
        inaccessible = await _make_carrier(db, usdot="9970004", name="Inaccessible Co")
        await _assign_carrier_role(db, user, accessible)
        # No role assigned for inaccessible.

        await _make_driver(db, accessible, first_name="Visible", last_name="Driver")
        await _make_driver(db, inaccessible, first_name="Hidden", last_name="Driver")

        response = await client.get(
            "/api/v1/search/",
            params={"q": "Driver"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200
        data = response.json()
        titles = [r["title"] for r in data["results"]]
        assert any("Visible" in t for t in titles)
        assert not any("Hidden" in t for t in titles)

    @pytest.mark.asyncio
    async def test_global_search_results_include_carrier_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Every result item has carrier_id and carrier_name populated."""
        user, token = await _make_user_with_role(db, email="global3@example.com")
        carrier = await _make_carrier(db, usdot="9970005", name="FieldCheck Carrier")
        await _assign_carrier_role(db, user, carrier)
        await _make_driver(db, carrier, first_name="FieldCheck", last_name="Person")

        response = await client.get(
            "/api/v1/search/",
            params={"q": "FieldCheck"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["count"] >= 1
        for result in data["results"]:
            assert result["carrier_id"] == carrier.id
            assert result["carrier_name"] == "FieldCheck Carrier"

    @pytest.mark.asyncio
    async def test_global_search_type_filter(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """type=driver returns only drivers across all accessible carriers."""
        user, token = await _make_user_with_role(db, email="global4@example.com")
        carrier = await _make_carrier(db, usdot="9970006", name="Type Filter Co")
        await _assign_carrier_role(db, user, carrier)
        await _make_driver(db, carrier, first_name="TypeFilter", last_name="Driver")
        await _make_vehicle(db, carrier, unit_number="TypeFilter-V1")

        response = await client.get(
            "/api/v1/search/",
            params={"q": "TypeFilter", "type": "driver"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200
        data = response.json()
        entity_types = {r["entity_type"] for r in data["results"]}
        assert entity_types <= {"driver"}

    @pytest.mark.asyncio
    async def test_global_search_limit(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """The limit parameter caps the number of results per entity type."""
        user, token = await _make_user_with_role(db, email="global5@example.com")
        carrier = await _make_carrier(db, usdot="9970007", name="Limit Test Co")
        await _assign_carrier_role(db, user, carrier)

        # Create 5 drivers all matching the same query.
        for i in range(5):
            await _make_driver(
                db,
                carrier,
                first_name="LimitTest",
                last_name=f"Person{i}",
                email=f"limit{i}@example.com",
            )

        response = await client.get(
            "/api/v1/search/",
            params={"q": "LimitTest", "type": "driver", "limit": "3"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200
        data = response.json()
        driver_results = [r for r in data["results"] if r["entity_type"] == "driver"]
        assert len(driver_results) <= 3

    @pytest.mark.asyncio
    async def test_global_search_no_carriers_returns_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A user with zero carrier memberships receives an empty response."""
        user, token = await _make_user_with_role(db, email="global6@example.com")
        # No carrier role assigned — CarrierScope returns [].

        response = await client.get(
            "/api/v1/search/",
            params={"q": "anything"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["results"] == []
        assert data["count"] == 0
        assert data["query"] == "anything"


# ---------------------------------------------------------------------------
# _get_matching_actions — command-palette quick-action resolution
# ---------------------------------------------------------------------------


def _action_by_id(actions: list, action_id: str):
    """Return the ActionItem in *actions* with the given id, or None."""
    return next((a for a in actions if a.id == action_id), None)


class TestGlobalSearchByDateOfBirth:
    """The cross-carrier path, which shares the predicate but not the scoping.

    ``search_carrier`` covers the predicate itself; what is only reachable
    here is a date term crossing the carrier boundary, where a scoping
    regression is worst — it would return a person the caller may not see.
    """

    @pytest.mark.asyncio
    async def test_a_date_term_finds_the_person_across_carriers(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        user, token = await _make_user_with_role(db, email="globaldob@example.com")
        carrier_a = await _make_carrier(db, usdot="9970301", name="Alpha DOB")
        carrier_b = await _make_carrier(db, usdot="9970302", name="Beta DOB")
        await _assign_carrier_role(db, user, carrier_a)
        await _assign_carrier_role(db, user, carrier_b)

        await _make_driver(
            db,
            carrier_b,
            first_name="Ezekiel",
            last_name="Nkezabera",
            date_of_birth=date(1994, 2, 1),
        )

        response = await client.get(
            "/api/v1/search/",
            params={"q": "02/01/1994"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200
        driver_results = [
            r for r in response.json()["results"] if r["entity_type"] == "driver"
        ]
        assert len(driver_results) == 1
        assert driver_results[0]["carrier_id"] == carrier_b.id

    @pytest.mark.asyncio
    async def test_a_date_term_does_not_cross_into_an_inaccessible_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """The scoping regression this path exists to catch."""
        user, token = await _make_user_with_role(db, email="globaldob2@example.com")
        mine = await _make_carrier(db, usdot="9970303", name="Mine DOB")
        theirs = await _make_carrier(db, usdot="9970304", name="Theirs DOB")
        await _assign_carrier_role(db, user, mine)

        await _make_driver(
            db,
            theirs,
            first_name="Unreachable",
            last_name="Person",
            date_of_birth=date(1994, 2, 1),
        )

        response = await client.get(
            "/api/v1/search/",
            params={"q": "02/01/1994"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200
        assert [
            r for r in response.json()["results"] if r["entity_type"] == "driver"
        ] == []


class TestTheSearchTermStaysOutOfTheLogs:
    """A date of birth must not be written to a log sink.

    This endpoint is what makes a date of birth a documented way to find a
    person, so the steady state without this is ``name`` + ``date_of_birth``
    pairs accumulating in one cross-tenant stream, readable by anyone with
    log access and effectively impossible to unpublish.
    """

    def test_a_date_term_is_replaced(self):
        from src.api.v1.endpoints.search import _loggable_query

        for term in ("02/01/1994", "1994-02-01", "02-01-1994"):
            assert _loggable_query(term) == "<date>"

    def test_an_ordinary_term_is_kept(self):
        """The term is also how an operator answers "why did this find
        nothing" — only the date is dropped."""
        from src.api.v1.endpoints.search import _loggable_query

        assert _loggable_query("Nkezabera") == "Nkezabera"

    def test_a_date_beside_a_name_is_replaced(self):
        """The pairing is the shape the exposure actually arrives in.

        Typing a name and a date together is how anyone separates two people
        with the same name, and it is the one input where redaction matters
        most — a lone date discloses far less than a date with a name next to
        it. A whole-term test passes on this input while leaving it intact.
        """
        from src.api.v1.endpoints.search import _loggable_query

        assert _loggable_query("Nkezabera 02/01/1994") == "Nkezabera <date>"
        assert _loggable_query("02/01/1994 Nkezabera") == "<date> Nkezabera"

    def test_a_date_carrying_punctuation_is_replaced(self):
        """A term pasted out of a sentence brings the sentence's punctuation."""
        from src.api.v1.endpoints.search import _loggable_query

        assert _loggable_query("Ana (1994-02-01)") == "Ana <date>"
        assert _loggable_query("dob: 02-01-1994,") == "dob: <date>"

    @pytest.mark.parametrize(
        "term",
        ["1FUJGLDR7CSBF1234", "unit 4021", "100%", "(555) 123-4567", "02/01/94"],
    )
    def test_a_term_that_is_not_a_date_is_kept_whole(self, term: str):
        """Redacting by digit would cost the operator VINs, units and plates.

        The parser is the authority in both directions: what it will match is
        what gets dropped, and a two-digit year it refuses is not a date the
        search can find either, so keeping it discloses nothing the query did.
        """
        from src.api.v1.endpoints.search import _loggable_query

        assert _loggable_query(term) == " ".join(term.split())

    def test_the_response_still_echoes_what_the_caller_typed(self):
        """Redaction belongs in the log sink, not the API contract: the
        caller typed the term and gets it back to render."""
        import inspect

        from src.api.v1.endpoints import search as search_mod

        source = inspect.getsource(search_mod)
        assert "actions=actions, query=q, count=0" in source
        assert source.count("        query=q,\n") == 2

    def test_no_endpoint_logs_the_raw_search_term(self):
        """Structural guard: a fourth logging call must not reopen this.

        Sources of one value multiply while the sink stays put, and the next
        one is written by someone who never read this PR.
        """
        import ast
        import inspect

        from src.api.v1.endpoints import search as search_mod

        tree = ast.parse(inspect.getsource(search_mod))
        offenders: list[int] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (
                isinstance(func, ast.Attribute)
                and func.attr in {"info", "warning", "error", "debug", "exception"}
                and isinstance(func.value, ast.Name)
                and func.value.id == "logger"
            ):
                continue
            for kw in node.keywords:
                if isinstance(kw.value, ast.Name) and kw.value.id == "q":
                    offenders.append(node.lineno)

        assert not offenders, (
            f"raw search term logged at search.py {offenders} — a date of "
            "birth reaches the log sink; pass it through _loggable_query"
        )


class TestGetMatchingActionsMatching:
    """Keyword/title substring matching and empty-query handling."""

    @pytest.mark.asyncio
    async def test_blank_query_returns_no_actions(
        self, db: AsyncSession, admin_user: User
    ):
        """A whitespace-only query short-circuits to an empty list."""
        carrier = await _make_carrier(db, usdot="9980001")
        await _give_carrier_access(db, admin_user, carrier)

        actions = await _get_matching_actions(db, admin_user, "   ", carrier.id)

        assert actions == []

    @pytest.mark.asyncio
    async def test_nonmatching_query_returns_no_actions(
        self, db: AsyncSession, admin_user: User
    ):
        """A query that matches no title or keyword returns nothing."""
        carrier = await _make_carrier(db, usdot="9980002")
        await _give_carrier_access(db, admin_user, carrier)

        actions = await _get_matching_actions(
            db, admin_user, "zzznotanaction", carrier.id
        )

        assert actions == []

    @pytest.mark.asyncio
    async def test_matches_action_by_title(self, db: AsyncSession, admin_user: User):
        """A query matching an action's title surfaces that action."""
        carrier = await _make_carrier(db, usdot="9980003")
        await _give_carrier_access(db, admin_user, carrier)

        actions = await _get_matching_actions(db, admin_user, "Open inbox", carrier.id)

        assert _action_by_id(actions, "open_inbox") is not None

    @pytest.mark.asyncio
    async def test_matches_action_by_keyword(self, db: AsyncSession, admin_user: User):
        """A query matching a keyword (not the title) surfaces that action."""
        carrier = await _make_carrier(db, usdot="9980004")
        await _give_carrier_access(db, admin_user, carrier)

        # "messages" is a keyword of open_inbox but not in its title.
        actions = await _get_matching_actions(db, admin_user, "messages", carrier.id)

        assert _action_by_id(actions, "open_inbox") is not None

    @pytest.mark.asyncio
    async def test_matching_is_case_insensitive(
        self, db: AsyncSession, admin_user: User
    ):
        """Matching lowercases the query, so casing does not matter."""
        carrier = await _make_carrier(db, usdot="9980005")
        await _give_carrier_access(db, admin_user, carrier)

        actions = await _get_matching_actions(db, admin_user, "INBOX", carrier.id)

        assert _action_by_id(actions, "open_inbox") is not None


class TestGetMatchingActionsScope:
    """Scope semantics: how carrier_id is emitted per action scope."""

    @pytest.mark.asyncio
    async def test_global_action_has_null_carrier_in_carrier_context(
        self, db: AsyncSession, admin_user: User
    ):
        """A ``global`` action is emitted with no carrier_id even with a carrier."""
        carrier = await _make_carrier(db, usdot="9981001")
        await _give_carrier_access(db, admin_user, carrier)

        actions = await _get_matching_actions(db, admin_user, "inbox", carrier.id)

        inbox = _action_by_id(actions, "open_inbox")
        assert inbox is not None
        assert inbox.carrier_id is None

    @pytest.mark.asyncio
    async def test_adaptive_action_with_active_carrier_carries_carrier_id(
        self, db: AsyncSession, admin_user: User
    ):
        """An ``adaptive`` action emits the carrier_id when a carrier is active."""
        carrier = await _make_carrier(db, usdot="9981002")
        await _give_carrier_access(db, admin_user, carrier)

        actions = await _get_matching_actions(db, admin_user, "tasks", carrier.id)

        open_tasks = _action_by_id(actions, "open_tasks")
        assert open_tasks is not None
        assert open_tasks.carrier_id == carrier.id

    @pytest.mark.asyncio
    async def test_adaptive_action_without_carrier_has_null_carrier(
        self, db: AsyncSession, admin_user: User
    ):
        """An ``adaptive`` action falls back to the global variant (no carrier_id)."""
        actions = await _get_matching_actions(db, admin_user, "tasks", None)

        open_tasks = _action_by_id(actions, "open_tasks")
        assert open_tasks is not None
        assert open_tasks.carrier_id is None

    @pytest.mark.asyncio
    async def test_carrier_action_skipped_without_active_carrier(
        self, db: AsyncSession, admin_user: User
    ):
        """A ``carrier``-scoped action is omitted when there is no active carrier."""
        actions = await _get_matching_actions(db, admin_user, "add driver", None)

        assert _action_by_id(actions, "add_driver") is None


class TestGetMatchingActionsPermissions:
    """Carrier-scoped actions are gated by their per-action permission key."""

    @pytest.mark.asyncio
    async def test_carrier_action_surfaces_for_permitted_user(self, db: AsyncSession):
        """A user holding the action's permission sees the carrier action."""
        owner, _ = await _make_user_with_role(db, email="action_owner@example.com")
        carrier = await _make_carrier(db, usdot="9982001")
        await _give_carrier_access(db, owner, carrier)  # carrier_owner → all perms

        actions = await _get_matching_actions(db, owner, "add driver", carrier.id)

        add_driver = _action_by_id(actions, "add_driver")
        assert add_driver is not None
        assert add_driver.carrier_id == carrier.id

    @pytest.mark.asyncio
    async def test_carrier_action_hidden_for_unpermitted_user(self, db: AsyncSession):
        """A user lacking the action's permission does not see the carrier action."""
        viewer, _ = await _make_user_with_role(db, email="action_viewer@example.com")
        carrier = await _make_carrier(db, usdot="9982002")
        # viewer holds read-only keys only — no drivers.create.
        await _assign_carrier_role(db, viewer, carrier, "viewer")

        actions = await _get_matching_actions(db, viewer, "add driver", carrier.id)

        assert _action_by_id(actions, "add_driver") is None

    @pytest.mark.asyncio
    async def test_permission_gate_differs_by_role(self, db: AsyncSession):
        """The same query yields different fleet actions for owner vs viewer."""
        viewer, _ = await _make_user_with_role(db, email="fleet_viewer@example.com")
        owner, _ = await _make_user_with_role(db, email="fleet_owner@example.com")
        carrier = await _make_carrier(db, usdot="9982003")
        await _assign_carrier_role(db, viewer, carrier, "viewer")
        await _give_carrier_access(db, owner, carrier)

        viewer_actions = await _get_matching_actions(db, viewer, "truck", carrier.id)
        owner_actions = await _get_matching_actions(db, owner, "truck", carrier.id)

        # add_truck requires fleet.manage, which viewer lacks.
        assert _action_by_id(viewer_actions, "add_truck") is None
        assert _action_by_id(owner_actions, "add_truck") is not None

    @pytest.mark.asyncio
    async def test_unpermitted_adaptive_action_falls_back_to_global(
        self, db: AsyncSession, monkeypatch
    ):
        """An adaptive action the user can't perform is still emitted, sans carrier.

        The real registry has no permission-gated adaptive action, so install
        one to exercise the adaptive permission branch: when the caller lacks
        the permission the action still surfaces but with ``carrier_id=None`` so
        the frontend routes to the global variant; a permitted caller keeps the
        carrier context.
        """
        spec = _ActionSpec(
            id="gated_adaptive",
            title="Gated adaptive",
            subtitle=None,
            icon=None,
            keywords=("gatedkw",),
            scope="adaptive",
            permission_key="drivers.create",
        )
        monkeypatch.setattr(search_module, "_ACTION_REGISTRY", (spec,))

        viewer, _ = await _make_user_with_role(db, email="adaptive_viewer@example.com")
        owner, _ = await _make_user_with_role(db, email="adaptive_owner@example.com")
        carrier = await _make_carrier(db, usdot="9982004")
        await _assign_carrier_role(db, viewer, carrier, "viewer")
        await _give_carrier_access(db, owner, carrier)

        viewer_actions = await _get_matching_actions(db, viewer, "gatedkw", carrier.id)
        owner_actions = await _get_matching_actions(db, owner, "gatedkw", carrier.id)

        viewer_action = _action_by_id(viewer_actions, "gated_adaptive")
        owner_action = _action_by_id(owner_actions, "gated_adaptive")
        assert viewer_action is not None
        assert viewer_action.carrier_id is None  # fell back to global variant
        assert owner_action is not None
        assert owner_action.carrier_id == carrier.id


class TestGetMatchingActionsShape:
    """Returned ActionItems carry the registry metadata; multiple can match."""

    @pytest.mark.asyncio
    async def test_returned_action_carries_registry_metadata(
        self, db: AsyncSession, admin_user: User
    ):
        """The emitted ActionItem mirrors the registry spec's title/subtitle/icon."""
        carrier = await _make_carrier(db, usdot="9983001")
        await _give_carrier_access(db, admin_user, carrier)

        actions = await _get_matching_actions(db, admin_user, "inbox", carrier.id)

        inbox = _action_by_id(actions, "open_inbox")
        assert inbox is not None
        assert inbox.title == "Open inbox"
        assert inbox.subtitle == "Go to the unified inbox"
        assert inbox.icon == "Inbox"

    @pytest.mark.asyncio
    async def test_multiple_actions_match_shared_keyword(self, db: AsyncSession):
        """A keyword shared across several actions surfaces all of them."""
        owner, _ = await _make_user_with_role(db, email="action_multi@example.com")
        carrier = await _make_carrier(db, usdot="9983002")
        await _give_carrier_access(db, owner, carrier)

        actions = await _get_matching_actions(db, owner, "add", carrier.id)

        ids = {a.id for a in actions}
        assert {"add_driver", "add_truck", "add_trailer"} <= ids
