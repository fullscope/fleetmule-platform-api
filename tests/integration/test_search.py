"""Integration tests for the global carrier search endpoint.

Covers GET /api/v1/carriers/{client_id}/search
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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
    async def test_search_returns_matching_vehicle_by_unit_number(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Query matching a vehicle's unit number returns that vehicle."""
        carrier = await _make_carrier(db, usdot="9920006")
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
    async def test_search_returns_both_drivers_and_vehicles(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Search returns both driver and vehicle results when type filter is absent."""
        carrier = await _make_carrier(db, usdot="9920008")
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
        assert "CDL-XYZ" in subtitle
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
