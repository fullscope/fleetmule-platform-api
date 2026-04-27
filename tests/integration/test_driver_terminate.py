"""
Integration tests for the POST /{driver_id}/terminate endpoint.
"""

from datetime import date

import pytest
from fleetmule_core.models.carrier import (
    Activity,
    UserClientMembership,
)
from fleetmule_core.models.carrier import (
    Carrier as Client,
)
from fleetmule_core.models.driver import (
    AssignmentStatus,
    Driver,
    DriverStatus,
    LifecycleStage,
    Vehicle,
    VehicleAssignment,
    VehicleStatus,
    VehicleType,
)
from fleetmule_core.models.insurance_contact import InsuranceContact
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_client(db: AsyncSession, user: User, usdot: str) -> Client:
    """Create a carrier client and give *user* membership + carrier_owner role."""
    carrier = Client(
        name="Terminate Test Carrier",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=1,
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


async def _make_driver(
    db: AsyncSession,
    client_id: int,
    *,
    first_name: str = "John",
    last_name: str = "Doe",
    status: DriverStatus = DriverStatus.active,
    lifecycle_stage: LifecycleStage = LifecycleStage.active,
    license_number: str | None = "CDL123456",
    license_state: str | None = "TX",
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name=first_name,
        last_name=last_name,
        status=status,
        lifecycle_stage=lifecycle_stage,
        driver_type="company",
        license_number=license_number,
        license_state=license_state,
    )
    await driver.save(db)
    return driver


async def _make_vehicle(db: AsyncSession, client_id: int) -> Vehicle:
    vehicle = Vehicle(
        client_id=client_id,
        unit_number="TRK-001",
        type=VehicleType.tractor,
        status=VehicleStatus.active,
    )
    await vehicle.save(db)
    return vehicle


async def _make_assignment(
    db: AsyncSession,
    driver_id: int,
    vehicle_id: int,
    client_id: int,
    *,
    assignment_status: AssignmentStatus = AssignmentStatus.active,
) -> VehicleAssignment:
    assignment = VehicleAssignment(
        driver_id=driver_id,
        vehicle_id=vehicle_id,
        client_id=client_id,
        status=assignment_status,
    )
    await assignment.save(db)
    return assignment


# ===========================================================================
# TestDriverTerminateSuccess
# ===========================================================================


class TestDriverTerminateSuccess:
    """POST /api/v1/carriers/{client_id}/drivers/{driver_id}/terminate — happy path"""

    @pytest.mark.asyncio
    async def test_terminate_driver_sets_status_and_lifecycle(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Terminating an active driver updates status and lifecycle_stage."""
        carrier = await _make_client(db, admin_user, "9900001")
        driver = await _make_driver(db, carrier.id)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"termination_date": "2026-03-01"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "terminated"
        assert data["lifecycle_stage"] == "terminated"
        assert data["id"] == driver.id

    @pytest.mark.asyncio
    async def test_terminate_driver_returns_driver_read_schema(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Response contains expected DriverRead fields."""
        carrier = await _make_client(db, admin_user, "9900002")
        driver = await _make_driver(
            db, carrier.id, first_name="Alice", last_name="Smith"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"termination_date": "2026-03-01", "reason": "Voluntary resignation"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["first_name"] == "Alice"
        assert data["last_name"] == "Smith"
        assert data["client_id"] == carrier.id


# ===========================================================================
# TestDriverTerminateAlreadyTerminated
# ===========================================================================


class TestDriverTerminateAlreadyTerminated:
    """Terminate endpoint must return 400 when driver is already terminated."""

    @pytest.mark.asyncio
    async def test_terminate_already_terminated_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Calling terminate on an already-terminated driver returns 400."""
        carrier = await _make_client(db, admin_user, "9900003")
        driver = await _make_driver(
            db,
            carrier.id,
            status=DriverStatus.terminated,
            lifecycle_stage=LifecycleStage.terminated,
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"termination_date": "2026-03-01"},
        )

        assert response.status_code == 400
        assert "already terminated" in response.json()["detail"].lower()


# ===========================================================================
# TestDriverTerminateVehicleAssignments
# ===========================================================================


class TestDriverTerminateVehicleAssignments:
    """Terminate endpoint must end active vehicle assignments."""

    @pytest.mark.asyncio
    async def test_terminate_ends_active_vehicle_assignment(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Active VehicleAssignment is set to ended with correct end_date."""
        from sqlmodel import select

        carrier = await _make_client(db, admin_user, "9900004")
        driver = await _make_driver(db, carrier.id)
        vehicle = await _make_vehicle(db, carrier.id)
        assignment = await _make_assignment(db, driver.id, vehicle.id, carrier.id)

        termination_date = "2026-03-01"
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"termination_date": termination_date},
        )

        assert response.status_code == 200

        # Verify assignment was ended
        result = await db.exec(
            select(VehicleAssignment).where(VehicleAssignment.id == assignment.id)
        )
        updated_assignment = result.one()
        assert updated_assignment.status == AssignmentStatus.ended
        assert updated_assignment.ended_by_user_id == admin_user.id
        assert updated_assignment.end_date is not None

    @pytest.mark.asyncio
    async def test_terminate_does_not_end_already_ended_assignment(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Assignments that are already ended are left untouched."""
        from sqlmodel import select

        carrier = await _make_client(db, admin_user, "9900005")
        driver = await _make_driver(db, carrier.id)
        vehicle = await _make_vehicle(db, carrier.id)
        # Create an ended assignment (no active assignment for uniqueness)
        ended_assignment = await _make_assignment(
            db,
            driver.id,
            vehicle.id,
            carrier.id,
            assignment_status=AssignmentStatus.ended,
        )
        original_ended_by = ended_assignment.ended_by_user_id

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"termination_date": "2026-03-01"},
        )

        assert response.status_code == 200

        # Ended assignment should be untouched
        result = await db.exec(
            select(VehicleAssignment).where(VehicleAssignment.id == ended_assignment.id)
        )
        still_ended = result.one()
        assert still_ended.status == AssignmentStatus.ended
        assert still_ended.ended_by_user_id == original_ended_by

    @pytest.mark.asyncio
    async def test_terminate_with_no_assignments_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Terminating a driver with no assignments still succeeds."""
        carrier = await _make_client(db, admin_user, "9900006")
        driver = await _make_driver(db, carrier.id)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"termination_date": "2026-03-01"},
        )

        assert response.status_code == 200
        assert response.json()["status"] == "terminated"


# ===========================================================================
# TestDriverTerminateActivityLog
# ===========================================================================


class TestDriverTerminateActivityLog:
    """Terminate endpoint must create an Activity record."""

    @pytest.mark.asyncio
    async def test_terminate_creates_activity_record(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """An Activity row of type 'driver_terminated' is created."""
        from sqlmodel import select

        carrier = await _make_client(db, admin_user, "9900007")
        driver = await _make_driver(
            db, carrier.id, first_name="Bob", last_name="Builder"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"termination_date": "2026-03-01", "reason": "End of contract"},
        )

        assert response.status_code == 200

        result = await db.exec(
            select(Activity).where(
                Activity.client_id == carrier.id,
                Activity.type == "driver_terminated",
                Activity.entity_id == driver.id,
            )
        )
        activity = result.one_or_none()
        assert activity is not None
        assert "Bob Builder" in activity.text
        assert activity.entity_type == "driver"
        assert activity.entity_id == driver.id
        assert activity.metadata_ is not None
        assert activity.metadata_["termination_date"] == "2026-03-01"
        assert activity.metadata_["reason"] == "End of contract"


# ===========================================================================
# TestDriverTerminateInsuranceEmail
# ===========================================================================


class TestDriverTerminateInsuranceEmail:
    """Terminate endpoint sends insurance emails when requested."""

    @pytest.mark.asyncio
    async def test_terminate_with_send_insurance_email_true_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When send_insurance_email=True and contacts exist, request still succeeds."""
        carrier = await _make_client(db, admin_user, "9900008")
        driver = await _make_driver(db, carrier.id)

        # Create an insurance contact
        contact = InsuranceContact(
            client_id=carrier.id,
            agent_name="Insurance Agent",
            agent_email="agent@insurer.com",
            company_name="Big Insurer Co",
        )
        await contact.save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "termination_date": "2026-03-01",
                "send_insurance_email": True,
            },
        )

        assert response.status_code == 200
        assert response.json()["status"] == "terminated"

    @pytest.mark.asyncio
    async def test_terminate_with_no_contacts_send_email_true_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When send_insurance_email=True but no contacts exist, still succeeds."""
        carrier = await _make_client(db, admin_user, "9900009")
        driver = await _make_driver(db, carrier.id)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "termination_date": "2026-03-01",
                "send_insurance_email": True,
            },
        )

        assert response.status_code == 200
        assert response.json()["status"] == "terminated"


# ===========================================================================
# TestDriverTerminatePermissions
# ===========================================================================


class TestDriverTerminatePermissions:
    """Terminate endpoint enforces DRIVERS_EDIT permission."""

    @pytest.mark.asyncio
    async def test_terminate_requires_authentication(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated request returns 401."""
        carrier = await _make_client(db, admin_user, "9900010")
        driver = await _make_driver(db, carrier.id)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            json={"termination_date": "2026-03-01"},
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_terminate_driver_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-existent driver returns 404."""
        carrier = await _make_client(db, admin_user, "9900011")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/99999/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"termination_date": "2026-03-01"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_terminate_missing_termination_date_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Missing required termination_date yields 422 validation error."""
        carrier = await _make_client(db, admin_user, "9900012")
        driver = await _make_driver(db, carrier.id)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={},
        )

        assert response.status_code == 422
