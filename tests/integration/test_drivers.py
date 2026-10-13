"""
Integration tests for Driver CRUD endpoints under clients.
"""

from datetime import UTC, date, datetime
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import (
    AssignmentRole,
    AssignmentStatus,
    Driver,
    DriverStatus,
    Vehicle,
    VehicleAssignment,
    VehicleStatus,
    VehicleType,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient, Response
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import get_password_hash
from tests.conftest import requires_eng907_core


class TestDriversListEndpoint:
    """Test GET /api/v1/carriers/{client_id}/drivers/ endpoint"""

    @pytest.mark.asyncio
    async def test_list_drivers_empty(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Test listing drivers when none exist"""
        # Create client
        test_client = Client(
            name="Empty Drivers Test",
            usdot_number="1111111",
            driver_count=0,
            vehicle_count=0,
        )
        await test_client.save(db)

        # Add membership
        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "items" in data
        assert len(data["items"]) == 0

    @pytest.mark.asyncio
    async def test_list_drivers_with_data(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Test listing drivers when data exists"""
        # Create client
        test_client = Client(
            name="Drivers Test",
            usdot_number="2222222",
            driver_count=2,
            vehicle_count=2,
        )
        await test_client.save(db)

        # Add membership
        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        # Create drivers
        driver1 = Driver(
            client_id=test_client.id,
            first_name="John",
            last_name="Doe",
            email="john@example.com",
            driver_type="company",
            status=DriverStatus.active,
        )
        driver2 = Driver(
            client_id=test_client.id,
            first_name="Jane",
            last_name="Smith",
            email="jane@example.com",
            driver_type="lease",
            status=DriverStatus.active,
        )
        await driver1.save(db)
        await driver2.save(db)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 2
        assert any(d["first_name"] == "John" for d in data["items"])
        assert any(d["first_name"] == "Jane" for d in data["items"])

    @pytest.mark.asyncio
    async def test_list_drivers_filters(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """``status=active`` is the Drivers tab's Active filter."""
        # Create client
        test_client = Client(
            name="Filter Drivers Test",
            usdot_number="3333333",
            driver_count=3,
            vehicle_count=3,
        )
        await test_client.save(db)

        # Add membership
        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        stages = [
            DriverStatus.active,
            DriverStatus.inactive,
            DriverStatus.active,
            DriverStatus.screening,
        ]
        for i, stage in enumerate(stages):
            driver = Driver(
                client_id=test_client.id,
                first_name=f"Driver{i}",
                last_name="Test",
                email=f"driver{i}@example.com",
                driver_type="company",
                status=stage,
            )
            await driver.save(db)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            params={"status": "active"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert sorted(d["first_name"] for d in data["items"]) == ["Driver0", "Driver2"]
        assert {d["status"] for d in data["items"]} == {"active"}

        # Unfiltered: the employed stages, never the candidate.
        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert sorted(d["first_name"] for d in response.json()["items"]) == [
            "Driver0",
            "Driver1",
            "Driver2",
        ]

    @pytest.mark.asyncio
    async def test_list_drivers_sort_by_license_number(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Server-side sorting honors a whitelisted column (license_number)."""
        test_client = Client(
            name="Sort Drivers Test",
            usdot_number="2929292",
            driver_count=3,
            vehicle_count=0,
        )
        await test_client.save(db)
        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        # Create out of alphabetical order so default created_at ordering differs
        for first_name, license_number in [
            ("Bravo", "B200"),
            ("Charlie", "C300"),
            ("Alpha", "A100"),
        ]:
            driver = Driver(
                client_id=test_client.id,
                first_name=first_name,
                last_name="Sort",
                email=f"{first_name.lower()}@example.com",
                license_number=license_number,
                driver_type="company",
                status=DriverStatus.active,
            )
            await driver.save(db)

        # Ascending
        resp_asc = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            params={"sort_by": "license_number", "sort_order": "asc"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp_asc.status_code == 200
        asc_numbers = [d["license_number"] for d in resp_asc.json()["items"]]
        assert asc_numbers == ["A100", "B200", "C300"]

        # Descending
        resp_desc = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            params={"sort_by": "license_number", "sort_order": "desc"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp_desc.status_code == 200
        desc_numbers = [d["license_number"] for d in resp_desc.json()["items"]]
        assert desc_numbers == ["C300", "B200", "A100"]

    @pytest.mark.asyncio
    async def test_list_drivers_sort_by_license_expiry_puts_unknown_last(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The web's CDL column sorts by ``license_expiry``.

        It was not an allowed column, so the request fell back to creation
        order and the table looked sorted by nothing. A driver with no expiry
        on file goes last either way, rather than heading one of the two.
        """
        test_client = Client(
            name="Sort By Expiry Test",
            usdot_number="2929293",
            driver_count=3,
            vehicle_count=0,
        )
        await test_client.save(db)
        await UserClientMembership(
            user_id=admin_user.id, client_id=test_client.id, access_scope="full"
        ).save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        # Created out of expiry order, so creation order is not the answer.
        for first_name, expiry in [
            ("Later", datetime(2029, 1, 23, tzinfo=UTC)),
            ("Unknown", None),
            ("Sooner", datetime(2026, 10, 1, tzinfo=UTC)),
        ]:
            await Driver(
                client_id=test_client.id,
                first_name=first_name,
                last_name="Sort",
                license_expiry=expiry,
                driver_type="company",
                status=DriverStatus.active,
            ).save(db)

        orders = {}
        for direction in ("asc", "desc"):
            resp = await client.get(
                f"/api/v1/carriers/{test_client.id}/drivers/",
                params={"sort_by": "license_expiry", "sort_order": direction},
                headers={"Authorization": f"Bearer {admin_token}"},
            )
            assert resp.status_code == 200
            orders[direction] = [d["first_name"] for d in resp.json()["items"]]

        assert orders == {
            "asc": ["Sooner", "Later", "Unknown"],
            "desc": ["Later", "Sooner", "Unknown"],
        }

    @pytest.mark.asyncio
    async def test_list_drivers_sort_by_name_orders_alphabetically(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """sort_by=name orders by first then last name, ignoring case."""
        test_client = Client(
            name="Sort Drivers By Name Test",
            usdot_number="2929293",
            driver_count=4,
            vehicle_count=0,
        )
        await test_client.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        # Created out of order; lowercase "bravo" sorts after uppercase "Alpha"
        # only when case is ignored.
        for i, (first_name, last_name) in enumerate(
            [
                ("bravo", "Young"),
                ("Alpha", "Zulu"),
                ("Alpha", "adams"),
                ("Charlie", "Brown"),
            ]
        ):
            driver = Driver(
                client_id=test_client.id,
                first_name=first_name,
                last_name=last_name,
                email=f"name-sort-{i}@example.com",
                driver_type="company",
                status=DriverStatus.active,
            )
            await driver.save(db)

        def names(resp: Response) -> list[str]:
            return [f"{d['first_name']} {d['last_name']}" for d in resp.json()["items"]]

        resp_asc = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            params={"sort_by": "name", "sort_order": "asc"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp_asc.status_code == 200
        assert names(resp_asc) == [
            "Alpha adams",
            "Alpha Zulu",
            "bravo Young",
            "Charlie Brown",
        ]

        resp_desc = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            params={"sort_by": "name", "sort_order": "desc"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp_desc.status_code == 200
        assert names(resp_desc) == [
            "Charlie Brown",
            "bravo Young",
            "Alpha Zulu",
            "Alpha adams",
        ]

    @pytest.mark.asyncio
    async def test_list_drivers_sort_by_name_same_name_stable_across_pages(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Drivers sharing a name page in id order, so none repeats or goes missing."""
        test_client = Client(
            name="Sort Drivers Same Name Test",
            usdot_number="2929294",
            driver_count=3,
            vehicle_count=0,
        )
        await test_client.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        driver_ids = []
        for i in range(3):
            driver = Driver(
                client_id=test_client.id,
                first_name="Sam",
                last_name="Lee",
                email=f"same-name-{i}@example.com",
                driver_type="company",
                status=DriverStatus.active,
            )
            await driver.save(db)
            driver_ids.append(driver.id)

        seen_ids = []
        for page in (1, 2, 3):
            resp = await client.get(
                f"/api/v1/carriers/{test_client.id}/drivers/",
                params={
                    "sort_by": "name",
                    "sort_order": "asc",
                    "page": page,
                    "size": 1,
                },
                headers={"Authorization": f"Bearer {admin_token}"},
            )
            assert resp.status_code == 200
            seen_ids.extend(d["id"] for d in resp.json()["items"])

        assert seen_ids == sorted(driver_ids)

    @pytest.mark.asyncio
    async def test_list_drivers_co_driver_resolves_current_vehicle(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """SUP-11: a driver whose only active assignment is co_driver must
        still surface the assigned unit in the list, with
        current_vehicle_role == "co_driver"."""
        test_client = Client(
            name="List Co-Driver Test",
            usdot_number="2222221",
            driver_count=0,
            vehicle_count=0,
        )
        await test_client.save(db)
        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        driver = Driver(
            client_id=test_client.id,
            first_name="ListCo",
            last_name="Driver",
            email="listco@example.com",
            driver_type="company",
            status=DriverStatus.active,
        )
        await driver.save(db)
        vehicle = Vehicle(
            client_id=test_client.id,
            unit_number="LIST-CO-001",
            type=VehicleType.tractor,
            status=VehicleStatus.active,
        )
        await vehicle.save(db)
        assignment = VehicleAssignment(
            vehicle_id=vehicle.id,
            driver_id=driver.id,
            client_id=test_client.id,
            role=AssignmentRole.co_driver,
            status=AssignmentStatus.active,
            start_date=datetime.now(UTC),
        )
        await assignment.save(db)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        items = response.json()["items"]
        matched = [d for d in items if d["id"] == driver.id]
        assert len(matched) == 1
        assert matched[0]["current_vehicle_id"] == vehicle.id
        assert matched[0]["current_vehicle_unit_number"] == "LIST-CO-001"
        assert matched[0]["current_vehicle_role"] == "co_driver"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("term", ["02/01/1994", "1994-02-01", "02-01-1994"])
    async def test_list_drivers_search_by_date_of_birth(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        term: str,
    ):
        """A date term finds the driver born that day, in any accepted format."""
        test_client = Client(
            name="DOB Search Test",
            usdot_number="7654321",
            driver_count=2,
            vehicle_count=0,
        )
        await test_client.save(db)
        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        wanted = Driver(
            client_id=test_client.id,
            first_name="Ezekiel",
            last_name="Nkezabera",
            date_of_birth=date(1994, 2, 1),
            driver_type="company",
            status=DriverStatus.active,
        )
        other = Driver(
            client_id=test_client.id,
            first_name="Joshara",
            last_name="Harris",
            date_of_birth=date(1988, 7, 19),
            driver_type="company",
            status=DriverStatus.active,
        )
        await wanted.save(db)
        await other.save(db)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            params={"search": term},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()["items"]
        assert [d["id"] for d in items] == [wanted.id]

    @pytest.mark.asyncio
    async def test_list_drivers_search_by_unmatched_date_of_birth(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Nobody born that day is a real empty, not an unsupported query."""
        test_client = Client(
            name="DOB Search Miss Test",
            usdot_number="7654322",
            driver_count=1,
            vehicle_count=0,
        )
        await test_client.save(db)
        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        driver = Driver(
            client_id=test_client.id,
            first_name="Ezekiel",
            last_name="Nkezabera",
            date_of_birth=date(1994, 2, 1),
            driver_type="company",
            status=DriverStatus.active,
        )
        await driver.save(db)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            params={"search": "03/17/1970"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["items"] == []


class TestDriversCreateEndpoint:
    """Test POST /api/v1/carriers/{client_id}/drivers/ endpoint"""

    @pytest.mark.asyncio
    async def test_create_driver_success(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Test creating a new driver"""
        # Create client
        test_client = Client(
            name="Create Driver Test",
            usdot_number="4444444",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        # Add membership
        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "Robert",
                "last_name": "Johnson",
                "email": "robert@example.com",
                "driver_type": "company",
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["first_name"] == "Robert"
        assert data["last_name"] == "Johnson"
        assert data["email"] == "robert@example.com"
        assert data["client_id"] == test_client.id

    @pytest.mark.asyncio
    async def test_create_driver_missing_required_field(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Test creating driver without required fields"""
        # Create client
        test_client = Client(
            name="Missing Field Test",
            usdot_number="5555555",
            driver_count=0,
            vehicle_count=0,
        )
        await test_client.save(db)

        # Add membership
        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "Incomplete",
                # Missing last_name, email, etc.
            },
        )

        assert response.status_code == 422  # Validation error

    @pytest.mark.asyncio
    @pytest.mark.parametrize("email", [None, "", "   ", "not-an-email"])
    async def test_create_driver_without_a_usable_contact_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        email: str | None,
    ):
        """No usable email and no phone: nobody could reach the person. Holds at
        either core pin — an older one requires the email outright, a newer one
        an email or a phone."""
        test_client = Client(
            name="No Contact Test",
            usdot_number="5555556",
            driver_count=0,
            vehicle_count=0,
        )
        await test_client.save(db)
        membership = UserClientMembership(
            user_id=admin_user.id, client_id=test_client.id, access_scope="full"
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        payload = {"first_name": "No", "last_name": "Email"}
        if email is not None:
            payload["email"] = email
        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=payload,
        )

        assert response.status_code == 422
        assert any(
            e["loc"][-1] == "email" or "email address or phone number" in e["msg"]
            for e in response.json()["detail"]
        )
        assert (
            await db.execute(select(Driver).where(Driver.client_id == test_client.id))
        ).first() is None

    @requires_eng907_core
    @pytest.mark.asyncio
    async def test_create_driver_with_only_a_phone(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """ENG-907: a recruiter often has only the driver's number."""
        test_client = Client(
            name="Phone Only Test",
            usdot_number="5555557",
            driver_count=0,
            vehicle_count=0,
        )
        await test_client.save(db)
        membership = UserClientMembership(
            user_id=admin_user.id, client_id=test_client.id, access_scope="full"
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "Phone", "last_name": "Only", "phone": "3125550188"},
        )

        assert response.status_code == 201, response.text
        body = response.json()
        assert body["phone"] == "3125550188"
        assert body.get("email") is None

    @pytest.mark.asyncio
    async def test_create_driver_client_not_found(
        self, client: AsyncClient, admin_token: str
    ):
        """Test creating driver for non-existent client"""
        response = await client.post(
            "/api/v1/carriers/99999/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "Test",
                "last_name": "Driver",
                "email": "test@example.com",
                "driver_type": "company",
            },
        )

        assert response.status_code == 404


class TestDriversGetEndpoint:
    """Test GET /api/v1/carriers/{client_id}/drivers//{driver_id} endpoint"""

    @pytest.mark.asyncio
    async def test_get_driver_success(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Test getting a specific driver"""
        # Create client
        test_client = Client(
            name="Get Driver Test",
            usdot_number="6666666",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        # Add membership
        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        # Create driver
        driver = Driver(
            client_id=test_client.id,
            first_name="Michael",
            last_name="Brown",
            email="michael@example.com",
            driver_type="company",
            status=DriverStatus.active,
        )
        await driver.save(db)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == driver.id
        assert data["first_name"] == "Michael"
        assert data["email"] == "michael@example.com"

    @pytest.mark.asyncio
    async def test_get_driver_not_found(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Test getting non-existent driver"""
        # Create client
        test_client = Client(
            name="Not Found Test",
            usdot_number="7777777",
            driver_count=0,
            vehicle_count=0,
        )
        await test_client.save(db)

        # Add membership
        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404
        assert response.json()["detail"] == "Driver not found"


class TestDriversUpdateEndpoint:
    """Test PUT/PATCH /api/v1/carriers/{client_id}/drivers//{driver_id} endpoint"""

    @pytest.mark.asyncio
    async def test_update_driver_success(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Test updating driver details"""
        # Create client
        test_client = Client(
            name="Update Driver Test",
            usdot_number="8888888",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        # Add membership
        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        # Create driver
        driver = Driver(
            client_id=test_client.id,
            first_name="Original",
            last_name="Name",
            email="original@example.com",
            driver_type="company",
            status=DriverStatus.active,
        )
        await driver.save(db)

        # Update driver
        response = await client.patch(
            f"/api/v1/carriers/{test_client.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "Updated",
                "last_name": "Name",
                "email": "updated@example.com",
                "status": "inactive",
                "driver_type": "lease",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["first_name"] == "Updated"
        assert data["email"] == "updated@example.com"
        assert data["status"] == "inactive"

    @pytest.mark.usefixtures("broker_dispatch_inline")
    @pytest.mark.asyncio
    async def test_update_compliance_field_dispatches_compliance_scan(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Updating a compliance-relevant field dispatches the background scan task."""
        test_client = Client(
            name="Dispatch Test Carrier",
            usdot_number="7777777",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        driver = Driver(
            client_id=test_client.id,
            first_name="Jane",
            last_name="Doe",
            email="jane@example.com",
            driver_type="company",
            status=DriverStatus.active,
        )
        await driver.save(db)

        with (
            patch(
                "src.workers.tasks.driver_post_save.run_compliance_scan"
            ) as mock_scan,
            patch(
                "src.workers.tasks.driver_post_save.relink_fmcsa_inspections"
            ) as mock_relink,
        ):
            response = await client.patch(
                f"/api/v1/carriers/{test_client.id}/drivers/{driver.id}",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"license_expiry": "2030-06-01"},
            )

        assert response.status_code == 200
        mock_scan.delay.assert_called_once_with(test_client.id)
        mock_relink.delay.assert_not_called()

    @pytest.mark.usefixtures("broker_dispatch_inline")
    @pytest.mark.asyncio
    async def test_update_cdl_field_dispatches_both_tasks(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Updating license_number dispatches both compliance scan and inspection relink."""
        test_client = Client(
            name="CDL Dispatch Test",
            usdot_number="6666666",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        driver = Driver(
            client_id=test_client.id,
            first_name="John",
            last_name="Smith",
            email="john@example.com",
            driver_type="company",
            status=DriverStatus.active,
        )
        await driver.save(db)

        with (
            patch(
                "src.workers.tasks.driver_post_save.run_compliance_scan"
            ) as mock_scan,
            patch(
                "src.workers.tasks.driver_post_save.relink_fmcsa_inspections"
            ) as mock_relink,
        ):
            response = await client.patch(
                f"/api/v1/carriers/{test_client.id}/drivers/{driver.id}",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"license_number": "CDL999999"},
            )

        assert response.status_code == 200
        mock_scan.delay.assert_called_once_with(test_client.id)
        mock_relink.delay.assert_called_once_with(test_client.id)

    @pytest.mark.asyncio
    async def test_update_non_compliance_field_skips_dispatch(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Updating only non-compliance fields does NOT dispatch background tasks."""
        test_client = Client(
            name="No Dispatch Test",
            usdot_number="5555555",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        driver = Driver(
            client_id=test_client.id,
            first_name="Alice",
            last_name="Brown",
            email="alice@example.com",
            driver_type="company",
            status=DriverStatus.active,
        )
        await driver.save(db)

        with (
            patch(
                "src.workers.tasks.driver_post_save.run_compliance_scan"
            ) as mock_scan,
            patch(
                "src.workers.tasks.driver_post_save.relink_fmcsa_inspections"
            ) as mock_relink,
        ):
            response = await client.patch(
                f"/api/v1/carriers/{test_client.id}/drivers/{driver.id}",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"first_name": "Alicia", "email": "alicia@example.com"},
            )

        assert response.status_code == 200
        mock_scan.delay.assert_not_called()
        mock_relink.delay.assert_not_called()


class TestDriversDeleteEndpoint:
    """Test DELETE /api/v1/carriers/{client_id}/drivers//{driver_id} endpoint"""

    @pytest.mark.asyncio
    async def test_delete_driver_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_token: str,
    ):
        """Test deleting a driver"""
        # Create client
        test_client = Client(
            name="Delete Driver Test",
            usdot_number="9999999",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        # Add membership
        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        # Create driver
        driver = Driver(
            client_id=test_client.id,
            first_name="Delete",
            last_name="Me",
            email="delete@example.com",
            driver_type="company",
            status=DriverStatus.active,
        )
        await driver.save(db)
        driver_id = driver.id

        # Delete driver
        response = await client.delete(
            f"/api/v1/carriers/{test_client.id}/drivers/{driver_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 204

        # Verify driver is archived (soft delete - still accessible but marked as archived)
        # The API uses soft delete, so the driver entry still exists but is marked archived
        verify_response = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/{driver_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        # After archiving, get should either return 404 or 200 with status archived
        assert verify_response.status_code in [200, 404]


class TestDriversArchiveFilterEndpoint:
    """Test archive-filtering query params on GET /api/v1/carriers/{client_id}/drivers/"""

    async def _setup_client_with_membership(
        self, db: AsyncSession, user: User, usdot: str, name: str
    ) -> Client:
        test_client = Client(
            name=name,
            usdot_number=usdot,
            driver_count=0,
            vehicle_count=0,
        )
        await test_client.save(db)
        membership = UserClientMembership(
            user_id=user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=user, carrier=test_client)
        return test_client

    async def _create_driver(
        self,
        db: AsyncSession,
        client_id: int,
        first_name: str,
        email: str,
        archived: bool = False,
    ) -> Driver:
        driver = Driver(
            client_id=client_id,
            first_name=first_name,
            last_name="Test",
            email=email,
            driver_type="company",
            status=DriverStatus.active,
        )
        if archived:
            driver.status = DriverStatus.archived
        await driver.save(db)
        return driver

    @pytest.mark.asyncio
    async def test_list_drivers_default_excludes_archived(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Default list (no params) must not include archived drivers."""
        test_client = await self._setup_client_with_membership(
            db, admin_user, "AF111111", "Archive Filter Default"
        )
        await self._create_driver(db, test_client.id, "Active", "active_af@example.com")
        await self._create_driver(
            db, test_client.id, "Archived", "archived_af@example.com", archived=True
        )

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        names = [d["first_name"] for d in data["items"]]
        assert "Active" in names
        assert "Archived" not in names

    @pytest.mark.asyncio
    async def test_list_drivers_archived_only_returns_only_archived(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """archived_only=true must return only archived drivers."""
        test_client = await self._setup_client_with_membership(
            db, admin_user, "AF222222", "Archive Filter Archived Only"
        )
        await self._create_driver(
            db, test_client.id, "Active2", "active2_af@example.com"
        )
        await self._create_driver(
            db, test_client.id, "Archived2", "archived2_af@example.com", archived=True
        )

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            params={"archived_only": "true"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        names = [d["first_name"] for d in data["items"]]
        assert "Archived2" in names
        assert "Active2" not in names

    @pytest.mark.asyncio
    async def test_list_drivers_include_archived_returns_all(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """include_archived=true must return both archived and non-archived drivers."""
        test_client = await self._setup_client_with_membership(
            db, admin_user, "AF333333", "Archive Filter Include All"
        )
        await self._create_driver(
            db, test_client.id, "Active3", "active3_af@example.com"
        )
        await self._create_driver(
            db, test_client.id, "Archived3", "archived3_af@example.com", archived=True
        )

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            params={"include_archived": "true"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        names = [d["first_name"] for d in data["items"]]
        assert "Active3" in names
        assert "Archived3" in names


class TestDriversRestoreEndpoint:
    """Test POST /api/v1/carriers/{client_id}/drivers/{driver_id}/restore"""

    async def _setup_client_with_membership(
        self, db: AsyncSession, user: User, usdot: str, name: str
    ) -> Client:
        test_client = Client(
            name=name,
            usdot_number=usdot,
            driver_count=0,
            vehicle_count=0,
        )
        await test_client.save(db)
        membership = UserClientMembership(
            user_id=user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=user, carrier=test_client)
        return test_client

    @pytest.mark.asyncio
    async def test_restore_driver_success(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Restore an archived driver — archived_at and archived_reason become None."""
        test_client = await self._setup_client_with_membership(
            db, admin_user, "RS111111", "Restore Test"
        )
        driver = Driver(
            client_id=test_client.id,
            first_name="Restore",
            last_name="Me",
            email="restore@example.com",
            driver_type="company",
            status=DriverStatus.archived,
        )
        await driver.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/drivers/{driver.id}/restore",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == driver.id
        assert data["archived_at"] is None
        assert data["archived_reason"] is None
        assert data["status"] == "inactive"

    @pytest.mark.asyncio
    async def test_restore_driver_not_archived_returns_400(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Restoring a non-archived driver must return 400."""
        test_client = await self._setup_client_with_membership(
            db, admin_user, "RS222222", "Restore 400 Test"
        )
        driver = Driver(
            client_id=test_client.id,
            first_name="NotArchived",
            last_name="Driver",
            email="notarchived@example.com",
            driver_type="company",
            status=DriverStatus.active,
        )
        await driver.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/drivers/{driver.id}/restore",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400
        assert "not archived" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_restore_driver_not_found_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Restoring a non-existent driver must return 404."""
        test_client = await self._setup_client_with_membership(
            db, admin_user, "RS333333", "Restore 404 Test"
        )

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/drivers/99999/restore",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_archive_driver_sets_status_archived(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Archiving a driver sets status to archived, with the time on the record."""
        test_client = await self._setup_client_with_membership(
            db, admin_user, "AS111111", "Archive Status Test"
        )
        driver = Driver(
            client_id=test_client.id,
            first_name="Archive",
            last_name="StatusTest",
            email="archive-status@example.com",
            driver_type="company",
            status=DriverStatus.active,
        )
        await driver.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/drivers/{driver.id}/archive",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 204

        await db.refresh(driver)
        assert driver.status == DriverStatus.archived

        detail = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert detail.status_code == 200
        assert detail.json()["status"] == "archived"
        assert detail.json()["archived_at"] is not None

        listed = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/",
            params={"archived_only": "true"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        (row,) = listed.json()["items"]
        assert row["id"] == driver.id
        assert row["archived_at"] is not None


class TestDriverVehicleAssignments:
    """Test GET /api/v1/carriers/{client_id}/drivers/{driver_id}/vehicle-assignments"""

    async def _setup_carrier_with_admin_membership(
        self, db: AsyncSession, user: User, usdot: str, name: str
    ) -> Client:
        carrier = Client(
            name=name,
            usdot_number=usdot,
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)
        membership = UserClientMembership(
            user_id=user.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=user, carrier=carrier)
        return carrier

    async def _create_driver(
        self, db: AsyncSession, client_id: int, email: str
    ) -> Driver:
        driver = Driver(
            client_id=client_id,
            first_name="Test",
            last_name="Driver",
            email=email,
            driver_type="company",
            status=DriverStatus.active,
        )
        await driver.save(db)
        return driver

    async def _create_vehicle(
        self, db: AsyncSession, client_id: int, unit_number: str
    ) -> Vehicle:
        vehicle = Vehicle(
            client_id=client_id,
            unit_number=unit_number,
            type=VehicleType.tractor,
            status=VehicleStatus.active,
        )
        await vehicle.save(db)
        return vehicle

    async def _create_assignment(
        self,
        db: AsyncSession,
        vehicle: Vehicle,
        driver: Driver,
        status: AssignmentStatus = AssignmentStatus.active,
    ) -> VehicleAssignment:
        assignment = VehicleAssignment(
            vehicle_id=vehicle.id,
            driver_id=driver.id,
            client_id=vehicle.client_id,
            role=AssignmentRole.primary,
            status=status,
            start_date=datetime.now(UTC),
        )
        await assignment.save(db)
        return assignment

    @pytest.mark.asyncio
    async def test_list_assignments_returns_assignment_for_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Happy path: driver with one active assignment — endpoint returns it."""
        carrier = await self._setup_carrier_with_admin_membership(
            db, admin_user, "VA111111", "Vehicle Assignment Test"
        )
        driver = await self._create_driver(db, carrier.id, "va_driver1@example.com")
        vehicle = await self._create_vehicle(db, carrier.id, "UNIT-VA-001")
        await self._create_assignment(db, vehicle, driver)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/vehicle-assignments",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 1
        row = data[0]
        assert row["driver_id"] == driver.id
        assert row["vehicle_id"] == vehicle.id
        assert row["status"] == "active"
        assert row["vehicle_unit_number"] == "UNIT-VA-001"
        assert row["driver_first_name"] == "Test"
        assert row["driver_last_name"] == "Driver"

    @pytest.mark.asyncio
    async def test_list_assignments_empty_when_driver_has_no_assignments(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Driver with no assignments returns an empty list."""
        carrier = await self._setup_carrier_with_admin_membership(
            db, admin_user, "VA222222", "Vehicle Assignment Empty Test"
        )
        driver = await self._create_driver(db, carrier.id, "va_driver2@example.com")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/vehicle-assignments",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data == []

    @pytest.mark.asyncio
    async def test_list_assignments_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated request must return 401."""
        carrier = await self._setup_carrier_with_admin_membership(
            db, admin_user, "VA333333", "Vehicle Assignment 401 Test"
        )
        driver = await self._create_driver(db, carrier.id, "va_driver3@example.com")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/vehicle-assignments",
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_list_assignments_includes_ended_assignments(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """All assignments (active and ended) for a driver are returned."""
        carrier = await self._setup_carrier_with_admin_membership(
            db, admin_user, "VA444444", "Vehicle Assignment History Test"
        )
        driver = await self._create_driver(db, carrier.id, "va_driver4@example.com")
        vehicle1 = await self._create_vehicle(db, carrier.id, "UNIT-VA-002")
        vehicle2 = await self._create_vehicle(db, carrier.id, "UNIT-VA-003")

        # Create one ended and one active assignment
        ended_assignment = VehicleAssignment(
            vehicle_id=vehicle1.id,
            driver_id=driver.id,
            client_id=carrier.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.ended,
            start_date=datetime.now(UTC),
            end_date=datetime.now(UTC),
        )
        await ended_assignment.save(db)
        await self._create_assignment(db, vehicle2, driver, AssignmentStatus.active)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/vehicle-assignments",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2
        statuses = {row["status"] for row in data}
        assert "active" in statuses
        assert "ended" in statuses

    @pytest.mark.asyncio
    async def test_list_assignments_driver_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-existent driver_id must return 404."""
        carrier = await self._setup_carrier_with_admin_membership(
            db, admin_user, "VA555555", "Vehicle Assignment 404 Test"
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/99999/vehicle-assignments",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


class TestDriverGetEnrichment:
    """Test GET /api/v1/carriers/{client_id}/drivers/{driver_id} enrichment fields."""

    async def _setup_carrier_with_admin_membership(
        self, db: AsyncSession, user: User, usdot: str, name: str
    ) -> Client:
        carrier = Client(
            name=name,
            usdot_number=usdot,
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)
        membership = UserClientMembership(
            user_id=user.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=user, carrier=carrier)
        return carrier

    @pytest.mark.asyncio
    async def test_get_driver_with_active_assignment_includes_current_vehicle_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """GET driver enriches response with current_vehicle_id when an active primary
        assignment exists."""
        carrier = await self._setup_carrier_with_admin_membership(
            db, admin_user, "DE111111", "Driver Enrichment Test"
        )
        driver = Driver(
            client_id=carrier.id,
            first_name="Enrich",
            last_name="Driver",
            email="enrich_driver@example.com",
            driver_type="company",
            status=DriverStatus.active,
        )
        await driver.save(db)

        vehicle = Vehicle(
            client_id=carrier.id,
            unit_number="ENRICH-001",
            type=VehicleType.tractor,
            status=VehicleStatus.active,
        )
        await vehicle.save(db)

        assignment = VehicleAssignment(
            vehicle_id=vehicle.id,
            driver_id=driver.id,
            client_id=carrier.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
            start_date=datetime.now(UTC),
        )
        await assignment.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == driver.id
        assert data["current_vehicle_id"] == vehicle.id
        assert data["current_vehicle_unit_number"] == "ENRICH-001"
        assert data["current_vehicle_role"] == "primary"

    @pytest.mark.asyncio
    async def test_get_driver_with_co_driver_assignment_includes_current_vehicle(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """SUP-11: co-drivers must resolve to their assigned vehicle instead of
        None, with current_vehicle_role reflecting "co_driver"."""
        carrier = await self._setup_carrier_with_admin_membership(
            db, admin_user, "DE333333", "Driver Co-Driver Enrichment Test"
        )
        driver = Driver(
            client_id=carrier.id,
            first_name="CoEnrich",
            last_name="Driver",
            email="co_enrich_driver@example.com",
            driver_type="company",
            status=DriverStatus.active,
        )
        await driver.save(db)

        vehicle = Vehicle(
            client_id=carrier.id,
            unit_number="CO-ENRICH-001",
            type=VehicleType.tractor,
            status=VehicleStatus.active,
        )
        await vehicle.save(db)

        assignment = VehicleAssignment(
            vehicle_id=vehicle.id,
            driver_id=driver.id,
            client_id=carrier.id,
            role=AssignmentRole.co_driver,
            status=AssignmentStatus.active,
            start_date=datetime.now(UTC),
        )
        await assignment.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == driver.id
        assert data["current_vehicle_id"] == vehicle.id
        assert data["current_vehicle_unit_number"] == "CO-ENRICH-001"
        assert data["current_vehicle_role"] == "co_driver"

    @pytest.mark.asyncio
    async def test_get_driver_without_assignment_current_vehicle_fields_are_none(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """GET driver with no active assignment must return None for current vehicle
        fields."""
        carrier = await self._setup_carrier_with_admin_membership(
            db, admin_user, "DE222222", "Driver Enrichment None Test"
        )
        driver = Driver(
            client_id=carrier.id,
            first_name="NoVehicle",
            last_name="Driver",
            email="no_vehicle_driver@example.com",
            driver_type="company",
            status=DriverStatus.active,
        )
        await driver.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == driver.id
        assert data["current_vehicle_id"] is None
        assert data["current_vehicle_unit_number"] is None
        assert data["current_vehicle_role"] is None


class TestDriverIsReviewedToggle:
    """Test PATCH /api/v1/carriers/{client_id}/drivers/{driver_id} is_reviewed toggle."""

    async def _setup_carrier_with_admin_membership(
        self, db: AsyncSession, user: User, usdot: str, name: str
    ) -> Client:
        carrier = Client(
            name=name,
            usdot_number=usdot,
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)
        membership = UserClientMembership(
            user_id=user.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=user, carrier=carrier)
        return carrier

    async def _create_driver(
        self, db: AsyncSession, client_id: int, email: str
    ) -> Driver:
        driver = Driver(
            client_id=client_id,
            first_name="Review",
            last_name="Driver",
            email=email,
            driver_type="company",
            status=DriverStatus.active,
        )
        await driver.save(db)
        return driver

    @pytest.mark.asyncio
    async def test_patch_driver_set_reviewed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH with is_reviewed=true sets reviewed_at and reviewed_by."""
        carrier = await self._setup_carrier_with_admin_membership(
            db, admin_user, "IR111111", "Driver Reviewed Set"
        )
        driver = await self._create_driver(db, carrier.id, "ir_driver1@example.com")

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_reviewed": True},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_reviewed"] is True
        assert data["reviewed_at"] is not None
        assert data["reviewed_by"] == admin_user.email

    @pytest.mark.asyncio
    async def test_patch_driver_unset_reviewed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH with is_reviewed=false clears reviewed_at and reviewed_by."""
        carrier = await self._setup_carrier_with_admin_membership(
            db, admin_user, "IR222222", "Driver Reviewed Unset"
        )
        driver = await self._create_driver(db, carrier.id, "ir_driver2@example.com")

        # First set reviewed to true
        await client.patch(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_reviewed": True},
        )

        # Then unset it
        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_reviewed": False},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_reviewed"] is False
        assert data["reviewed_at"] is None
        assert data["reviewed_by"] is None

    @pytest.mark.asyncio
    async def test_patch_driver_without_is_reviewed_does_not_mutate(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH without is_reviewed leaves existing reviewed fields unchanged."""
        carrier = await self._setup_carrier_with_admin_membership(
            db, admin_user, "IR333333", "Driver Reviewed No Mutate"
        )
        driver = await self._create_driver(db, carrier.id, "ir_driver3@example.com")

        # Set reviewed first
        await client.patch(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_reviewed": True},
        )

        # Now patch a different field without touching is_reviewed
        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"notes": "some note"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_reviewed"] is True
        assert data["reviewed_at"] is not None


# ---------------------------------------------------------------------------
# Recruiter assignment + filtering (drivers endpoint)
# ---------------------------------------------------------------------------


async def _make_carrier_member(
    db: AsyncSession,
    actor: User,
    carrier: Client,
    email: str,
    *,
    first_name: str = "Member",
    last_name: str = "User",
    role: str = "recruiter",
) -> User:
    user = User(
        email=email,
        first_name=first_name,
        last_name=last_name,
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    membership = UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    )
    await membership.save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name=role, actor=actor
    )
    return user


class TestDriverRecruiterAssignment:
    """Drivers POST/PATCH validate recruiter_user_id and denormalize the name."""

    @pytest.mark.asyncio
    async def test_create_with_recruiter_user_id_denormalizes_name(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = Client(
            name="DR Rec Carrier",
            usdot_number="DRREC001",
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)
        membership = UserClientMembership(
            user_id=admin_user.id, client_id=carrier.id, access_scope="full"
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        recruiter = await _make_carrier_member(
            db,
            admin_user,
            carrier,
            "drv-rec1@example.com",
            first_name="Maria",
            last_name="Lopez",
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "New",
                "last_name": "Driver",
                "email": "newdriver@example.com",
                "driver_type": "company",
                "recruiter_user_id": recruiter.id,
            },
        )

        assert response.status_code == 201, response.text
        data = response.json()
        assert data["recruiter_user_id"] == recruiter.id
        assert data["recruiter_assigned"] == "Maria Lopez"

    @pytest.mark.asyncio
    async def test_create_with_non_member_recruiter_returns_400(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = Client(
            name="DR Rec Carrier 2",
            usdot_number="DRREC002",
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)
        membership = UserClientMembership(
            user_id=admin_user.id, client_id=carrier.id, access_scope="full"
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        outsider = User(
            email="outsider-drv@example.com",
            first_name="Out",
            last_name="Sider",
            hashed_password=get_password_hash("password123"),
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await outsider.save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "Bad",
                "last_name": "Driver",
                "email": "bad.driver@example.com",
                "driver_type": "company",
                "recruiter_user_id": outsider.id,
            },
        )

        assert response.status_code == 400
        assert "recruiter_user_id" in response.json()["detail"]


class TestDriversRecruiterFilter:
    """GET /drivers supports recruiter_user_id filter."""

    @pytest.mark.asyncio
    async def test_list_filters_by_recruiter_user_id(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = Client(
            name="DR Filter Carrier",
            usdot_number="DRFILT01",
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)
        membership = UserClientMembership(
            user_id=admin_user.id, client_id=carrier.id, access_scope="full"
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        rec_a = await _make_carrier_member(
            db, admin_user, carrier, "dra@example.com", first_name="Rec", last_name="A"
        )
        rec_b = await _make_carrier_member(
            db, admin_user, carrier, "drb@example.com", first_name="Rec", last_name="B"
        )

        for name, rid in [
            ("Alpha", rec_a.id),
            ("Beta", rec_a.id),
            ("Gamma", rec_b.id),
            ("Delta", None),
        ]:
            d = Driver(
                client_id=carrier.id,
                first_name=name,
                last_name="Drv",
                driver_type="company",
                status=DriverStatus.active,
                recruiter_user_id=rid,
            )
            await d.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/?recruiter_user_id={rec_a.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()["items"]
        names = sorted(d["first_name"] for d in items)
        assert names == ["Alpha", "Beta"]


# ---------------------------------------------------------------------------
# TestCreateDriverErrorHardening
# ---------------------------------------------------------------------------


class TestCreateDriverErrorHardening:
    """POST /api/v1/carriers/{client_id}/drivers/ — CORS error-hardening.

    An unhandled exception in create_driver previously bypassed CORSMiddleware
    (same bug class fixed in integrations.py commit 1ba71d6).  These tests
    prove that any exception is converted to a proper HTTPException with a JSON
    ``detail`` field, ensuring CORS headers are attached by FastAPI's middleware.
    """

    async def _setup(self, db: AsyncSession, user: User, usdot: str) -> Client:
        carrier = Client(
            name=f"EH Carrier {usdot}",
            usdot_number=usdot,
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)
        membership = UserClientMembership(
            user_id=user.id, client_id=carrier.id, access_scope="full"
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=user, carrier=carrier)
        return carrier

    @pytest.mark.asyncio
    async def test_create_driver_happy_path_returns_201(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Successful create still returns 201 after the guard was added."""
        carrier = await self._setup(db, admin_user, "EHD111111")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "Happy",
                "last_name": "Path",
                "email": "happy@example.com",
                "driver_type": "company",
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["first_name"] == "Happy"
        assert data["client_id"] == carrier.id

    @pytest.mark.asyncio
    async def test_create_driver_domain_validation_error_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DomainValidationError from driver_service.create_driver surfaces as 400."""
        carrier = await self._setup(db, admin_user, "EHD222222")

        with patch("src.api.v1.endpoints.drivers.driver_service") as mock_svc:
            mock_svc.create_driver = AsyncMock(
                side_effect=DomainValidationError("email already registered")
            )

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/drivers/",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={
                    "first_name": "Dupe",
                    "last_name": "Email",
                    "email": "dupe@example.com",
                    "driver_type": "company",
                },
            )

        assert response.status_code == 400
        data = response.json()
        assert "detail" in data
        assert "email already registered" in data["detail"]

    @pytest.mark.asyncio
    async def test_create_driver_generic_exception_returns_500_json(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """RuntimeError from driver_service.create_driver becomes a 500 JSON response.

        This is the CORS-bypass class of bug: an unhandled exception escapes
        FastAPI's exception handler and the browser sees a network-level error
        (no JSON body, no CORS headers) instead of a parseable error.  The fix
        converts it to HTTPException(500) so it travels through CORSMiddleware.
        """
        carrier = await self._setup(db, admin_user, "EHD333333")

        with patch("src.api.v1.endpoints.drivers.driver_service") as mock_svc:
            mock_svc.create_driver = AsyncMock(
                side_effect=RuntimeError("unexpected DB failure")
            )

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/drivers/",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={
                    "first_name": "Error",
                    "last_name": "Case",
                    "email": "error@example.com",
                    "driver_type": "company",
                },
            )

        # Must be 500 with a JSON body — NOT an unhandled exception.
        assert response.status_code == 500
        data = response.json()
        assert "detail" in data
        # Exact, and deliberately not the exception's own text: ``str(exc)``
        # on a database error carries the statement and its bound parameters.
        assert data["detail"] == "Failed to create driver"
        assert "unexpected DB failure" not in data["detail"]


# ---------------------------------------------------------------------------
# TestUpdateDriverErrorHardening
# ---------------------------------------------------------------------------


class TestUpdateDriverErrorHardening:
    """PATCH /api/v1/carriers/{client_id}/drivers/{driver_id} — CORS error-hardening."""

    async def _setup(
        self, db: AsyncSession, user: User, usdot: str
    ) -> tuple[Client, Driver]:
        carrier = Client(
            name=f"UEH Carrier {usdot}",
            usdot_number=usdot,
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)
        membership = UserClientMembership(
            user_id=user.id, client_id=carrier.id, access_scope="full"
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=user, carrier=carrier)
        driver = Driver(
            client_id=carrier.id,
            first_name="Update",
            last_name="Target",
            email=f"target_{usdot}@example.com",
            driver_type="company",
            status=DriverStatus.active,
        )
        await driver.save(db)
        return carrier, driver

    @pytest.mark.asyncio
    async def test_update_driver_happy_path_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Successful update still returns 200 after the guard was added."""
        carrier, driver = await self._setup(db, admin_user, "UEH111111")

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "Updated"},
        )

        assert response.status_code == 200
        assert response.json()["first_name"] == "Updated"

    @pytest.mark.asyncio
    async def test_update_driver_domain_validation_error_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DomainValidationError from driver_service.update_driver surfaces as 400."""
        carrier, driver = await self._setup(db, admin_user, "UEH222222")

        with patch("src.api.v1.endpoints.drivers.driver_service") as mock_svc:
            mock_svc.update_driver = AsyncMock(
                side_effect=DomainValidationError("cannot update archived driver")
            )

            response = await client.patch(
                f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"first_name": "Blocked"},
            )

        assert response.status_code == 400
        data = response.json()
        assert "detail" in data
        assert "cannot update archived driver" in data["detail"]

    @pytest.mark.asyncio
    async def test_update_driver_generic_exception_returns_500_json(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """RuntimeError from driver_service.update_driver becomes a 500 JSON response.

        Without the guard, the core update call could raise (e.g. a SQLAlchemy
        error) and bypass CORSMiddleware.  With the guard it is a proper
        HTTPException(500) that travels through the full middleware stack.
        """
        carrier, driver = await self._setup(db, admin_user, "UEH333333")

        with patch("src.api.v1.endpoints.drivers.driver_service") as mock_svc:
            mock_svc.update_driver = AsyncMock(
                side_effect=RuntimeError("integrity constraint violated")
            )

            response = await client.patch(
                f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"first_name": "Error"},
            )

        assert response.status_code == 500
        data = response.json()
        assert "detail" in data
        # Exact, and deliberately not the exception's own text: ``str(exc)``
        # on a database error carries the statement and its bound parameters.
        assert data["detail"] == "Failed to update driver"
        assert "integrity constraint violated" not in data["detail"]


class TestDriverPossibleDuplicates:
    """Test GET /api/v1/carriers/{client_id}/drivers/{driver_id}/possible-duplicates"""

    async def _setup_client_with_membership(
        self, db: AsyncSession, user: User, usdot: str, name: str
    ) -> Client:
        test_client = Client(
            name=name,
            usdot_number=usdot,
            driver_count=0,
            vehicle_count=0,
        )
        await test_client.save(db)
        membership = UserClientMembership(
            user_id=user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=user, carrier=test_client)
        return test_client

    async def _create_driver(
        self, db: AsyncSession, client_id: int, email: str, **overrides
    ) -> Driver:
        fields: dict = {
            "first_name": "Amir",
            "last_name": "Acosta",
            "driver_type": "company",
            "status": DriverStatus.active,
        }
        fields.update(overrides)
        driver = Driver(client_id=client_id, email=email, **fields)
        await driver.save(db)
        return driver

    @pytest.mark.asyncio
    async def test_returns_the_other_live_record_holding_the_history(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The split this warns about: one person, two records, half the data each."""
        test_client = await self._setup_client_with_membership(
            db, admin_user, "PD111111", "Possible Duplicates"
        )
        restored = await self._create_driver(db, test_client.id, "amir@example.com")
        twin = await self._create_driver(
            db,
            test_client.id,
            "Amir@example.com",
            status=DriverStatus.onboarding,
        )

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/{restored.id}/possible-duplicates",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert [d["id"] for d in data] == [twin.id]
        assert data[0]["match_reasons"] == ["email"]
        assert data[0]["status"] == "onboarding"

    @pytest.mark.asyncio
    async def test_returns_empty_for_a_driver_with_no_twin(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        test_client = await self._setup_client_with_membership(
            db, admin_user, "PD222222", "Possible Duplicates Alone"
        )
        alone = await self._create_driver(db, test_client.id, "alone@example.com")

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/{alone.id}/possible-duplicates",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_requires_drivers_view_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier membership alone is not enough — the gate is drivers.view."""
        test_client = await self._setup_client_with_membership(
            db, admin_user, "PD444444", "Possible Duplicates RBAC"
        )
        membership = UserClientMembership(
            user_id=test_user.id, client_id=test_client.id, access_scope="full"
        )
        await membership.save(db)
        driver = await self._create_driver(db, test_client.id, "rbac@example.com")

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/{driver.id}/possible-duplicates",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_archived_twin_is_not_warned_about(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A duplicate the carrier already put away is not a split to act on."""
        test_client = await self._setup_client_with_membership(
            db, admin_user, "PD333333", "Possible Duplicates Archived"
        )
        live = await self._create_driver(db, test_client.id, "arch@example.com")
        await self._create_driver(
            db,
            test_client.id,
            "arch@example.com",
            status=DriverStatus.archived,
        )

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/drivers/{live.id}/possible-duplicates",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []


class TestGetDriverActivitiesGate:
    """The hiring activity log in get_driver needs hiring.view."""

    @staticmethod
    async def _carrier_with_lead(db: AsyncSession, owner: User, usdot: str):
        from fleetmule_core.models.candidate import CandidateActivity

        carrier = Client(
            name="Act Gate Carrier",
            usdot_number=usdot,
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)
        await UserClientMembership(
            user_id=owner.id, client_id=carrier.id, access_scope="full"
        ).save(db)
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        driver = Driver(
            client_id=carrier.id,
            first_name="Act",
            last_name="Gate",
            status=DriverStatus.lead,
        )
        await driver.save(db)
        await CandidateActivity(
            driver_id=driver.id, type="note", description="Rejected: felony"
        ).save(db)
        return carrier, driver

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("role", "sees_activities"),
        [("fleet_manager", False), ("viewer", True), ("recruiter", True)],
    )
    async def test_activities_only_with_hiring_view(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        role: str,
        sees_activities: bool,
    ):
        from datetime import timedelta

        from src.core.security import create_access_token

        carrier, driver = await self._carrier_with_lead(
            db, admin_user, f"ACTG{role[:3].upper()}1"
        )
        member = await _make_carrier_member(
            db, admin_user, carrier, f"act-{role}@example.com", role=role
        )
        token = create_access_token(
            token_version=0, subject=member.id, expires_delta=timedelta(hours=1)
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200, resp.text
        acts = resp.json()["activities"]
        if sees_activities:
            assert [a["description"] for a in acts] == ["Rejected: felony"]
        else:
            assert acts == []

    @pytest.mark.asyncio
    async def test_owner_gets_activities(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier, driver = await self._carrier_with_lead(db, admin_user, "ACTOWN1")

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200, resp.text
        assert [a["description"] for a in resp.json()["activities"]] == [
            "Rejected: felony"
        ]
