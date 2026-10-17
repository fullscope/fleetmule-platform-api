"""
Integration tests for the POST /{driver_id}/terminate endpoint.
"""

from datetime import date
from unittest.mock import Mock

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
    license_number: str | None = "CDL123456",
    license_state: str | None = "TX",
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name=first_name,
        last_name=last_name,
        status=status,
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
        """Terminating an active driver updates status and status."""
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


# ===========================================================================
# TestDriverTerminateFollowupTasks
# ===========================================================================


class TestDriverTerminateFollowupTasks:
    """Terminate endpoint must auto-create AP and insurance follow-up tasks."""

    @pytest.mark.asyncio
    async def test_terminate_creates_ap_followup_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Terminating a driver creates an AP / final-pay closeout task."""
        from fleetmule_core.models.task import Task
        from sqlmodel import select

        carrier = await _make_client(db, admin_user, "9900020")
        driver = await _make_driver(db, carrier.id, first_name="Tom", last_name="Hanks")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"termination_date": "2026-03-01"},
        )

        assert response.status_code == 200

        stmt = select(Task).where(
            Task.client_id == carrier.id,
            Task.linked_entity_type == "driver",
            Task.linked_entity_id == driver.id,
            Task.module == "driver_ops",
        )
        result = await db.exec(stmt)
        tasks = result.all()

        ap_tasks = [
            t for t in tasks if "AP" in t.title or "final pay" in t.title.lower()
        ]
        assert len(ap_tasks) >= 1, "Expected at least one AP/final-pay follow-up task"
        ap_task = ap_tasks[0]
        assert ap_task.status.value == "todo"
        assert ap_task.priority.value == "high"
        assert "Tom Hanks" in ap_task.title

    @pytest.mark.asyncio
    async def test_terminate_creates_insurance_removal_followup_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Terminating a driver creates an insurance-removal follow-up task."""
        from fleetmule_core.models.task import Task
        from sqlmodel import select

        carrier = await _make_client(db, admin_user, "9900021")
        driver = await _make_driver(db, carrier.id, first_name="Jane", last_name="Doe")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"termination_date": "2026-03-01"},
        )

        assert response.status_code == 200

        stmt = select(Task).where(
            Task.client_id == carrier.id,
            Task.linked_entity_type == "driver",
            Task.linked_entity_id == driver.id,
            Task.module == "driver_ops",
        )
        result = await db.exec(stmt)
        tasks = result.all()

        ins_tasks = [t for t in tasks if "insurance" in t.title.lower()]
        assert len(ins_tasks) >= 1, (
            "Expected at least one insurance-removal follow-up task"
        )
        ins_task = ins_tasks[0]
        assert ins_task.status.value == "todo"
        assert ins_task.priority.value == "high"
        assert "Jane Doe" in ins_task.title

    @pytest.mark.asyncio
    async def test_terminate_creates_exactly_two_followup_tasks(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Exactly two follow-up tasks (AP + insurance) are created per termination."""
        from fleetmule_core.models.task import Task
        from sqlmodel import select

        carrier = await _make_client(db, admin_user, "9900022")
        driver = await _make_driver(db, carrier.id)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"termination_date": "2026-03-01"},
        )

        assert response.status_code == 200

        stmt = select(Task).where(
            Task.client_id == carrier.id,
            Task.linked_entity_type == "driver",
            Task.linked_entity_id == driver.id,
            Task.module == "driver_ops",
        )
        result = await db.exec(stmt)
        tasks = result.all()

        assert len(tasks) == 2, f"Expected 2 follow-up tasks, got {len(tasks)}"

    @pytest.mark.asyncio
    async def test_terminate_followup_tasks_assigned_to_actor_and_notified(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """P4R-06: both tasks are assigned to the terminating user, who gets one
        ``task_assigned`` notification per task. The label is unchanged in R0
        (``ai_agent``, ``created_by`` None: see the ticket)."""
        from fleetmule_core.models.notification import UserNotification
        from fleetmule_core.models.task import Task, TaskCreatedSource
        from sqlmodel import select

        carrier = await _make_client(db, admin_user, "9900023")
        driver = await _make_driver(db, carrier.id)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"termination_date": "2026-03-01"},
        )

        assert response.status_code == 200

        stmt = select(Task).where(
            Task.client_id == carrier.id,
            Task.linked_entity_type == "driver",
            Task.linked_entity_id == driver.id,
        )
        tasks = (await db.exec(stmt)).all()
        assert len(tasks) == 2
        for task in tasks:
            assert task.assignee_ids == [admin_user.id]
            assert task.created_by is None
            assert task.created_source == TaskCreatedSource.ai_agent

        notes = (
            await db.exec(
                select(UserNotification).where(
                    UserNotification.user_id == admin_user.id,
                    UserNotification.client_id == carrier.id,
                    UserNotification.dedup_key.like("task_assigned:%"),
                )
            )
        ).all()
        assert sorted(n.dedup_key for n in notes) == sorted(
            f"task_assigned:{carrier.id}:{t.id}:{admin_user.id}" for t in tasks
        )

    @pytest.mark.asyncio
    async def test_actor_who_is_not_a_member_leaves_the_tasks_with_the_owners(
        self,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
    ):
        """An actor with no role on the carrier is not assigned: the owners are."""
        from fleetmule_core.models.task import Task
        from sqlmodel import select

        from src.services.termination_followup_service import (
            create_termination_followup_tasks,
        )

        carrier = await _make_client(db, admin_user, "9900024")
        driver = await _make_driver(db, carrier.id)

        await create_termination_followup_tasks(
            db, driver=driver, actor_id=test_user.id
        )

        tasks = (await db.exec(select(Task).where(Task.client_id == carrier.id))).all()
        assert len(tasks) == 2
        assert all(t.assignee_ids == [admin_user.id] for t in tasks)


# ===========================================================================
# TestDriverTerminateFollowupIdempotency
# ===========================================================================


class TestDriverTerminateFollowupIdempotency:
    """Duplicate termination calls must not create duplicate follow-up tasks."""

    @pytest.mark.asyncio
    async def test_second_termination_attempt_does_not_duplicate_tasks(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """If the driver is re-terminated (via direct DB update), tasks are not doubled.

        Simulates the idempotency check: manually re-set driver status to active
        then terminate again; the second termination should not create new tasks
        because the dedup keys already exist.
        """
        from fleetmule_core.models.driver import DriverStatus
        from fleetmule_core.models.task import Task
        from sqlmodel import select

        carrier = await _make_client(db, admin_user, "9900030")
        driver = await _make_driver(db, carrier.id)

        # First termination
        response1 = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"termination_date": "2026-03-01"},
        )
        assert response1.status_code == 200

        # Re-open driver (bypass service layer to simulate edge case)
        driver.status = DriverStatus.active
        await driver.save(db)

        # Second termination
        response2 = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"termination_date": "2026-04-01"},
        )
        assert response2.status_code == 200

        # Still only 2 tasks despite 2 terminations
        stmt = select(Task).where(
            Task.client_id == carrier.id,
            Task.linked_entity_type == "driver",
            Task.linked_entity_id == driver.id,
            Task.module == "driver_ops",
        )
        result = await db.exec(stmt)
        tasks = result.all()

        assert len(tasks) == 2, (
            f"Expected 2 follow-up tasks after 2 terminations, got {len(tasks)}"
        )

        from fleetmule_core.models.notification import UserNotification

        notes = (
            await db.exec(
                select(UserNotification).where(
                    UserNotification.user_id == admin_user.id,
                    UserNotification.dedup_key.like("task_assigned:%"),
                )
            )
        ).all()
        assert len(notes) == 2, "re-terminating must not notify again"


# ===========================================================================
# TestDriverTerminateFollowupNonFatal
# ===========================================================================


class TestDriverTerminateFollowupNonFatal:
    """Task creation failures must not break the termination itself."""

    @pytest.mark.asyncio
    async def test_task_creation_failure_does_not_break_termination(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """When follow-up task creation raises, termination still returns 200."""
        from src.services import termination_followup_service

        async def _failing_create(*args, **kwargs):
            raise RuntimeError("Simulated DB failure")

        monkeypatch.setattr(
            termination_followup_service,
            "create_termination_followup_tasks",
            _failing_create,
        )

        carrier = await _make_client(db, admin_user, "9900040")
        driver = await _make_driver(db, carrier.id)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"termination_date": "2026-03-01"},
        )

        assert response.status_code == 200
        assert response.json()["status"] == "terminated"


# ===========================================================================
# TestDriverTerminateInsuranceNotification
# ===========================================================================


class TestDriverTerminateInsuranceNotification:
    """Insurance contacts are notified when send_insurance_email=True.

    The email service is mocked in tests (APP_DEBUG_MOCK_EMAIL_SERVICE=true)
    so these tests verify the endpoint succeeds and the insurance-removal task
    is always created regardless of whether send_insurance_email is set.
    """

    @pytest.mark.asyncio
    async def test_insurance_removal_task_created_regardless_of_email_flag(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Insurance-removal task is created even when send_insurance_email=False."""
        from fleetmule_core.models.task import Task
        from sqlmodel import select

        carrier = await _make_client(db, admin_user, "9900050")
        driver = await _make_driver(
            db, carrier.id, first_name="Carl", last_name="Lewis"
        )

        # Create an insurance contact (to verify email path does not interfere)
        contact = InsuranceContact(
            client_id=carrier.id,
            agent_name="Risk Manager",
            agent_email="risk@insurer.com",
            company_name="Insurer LLC",
        )
        await contact.save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "termination_date": "2026-03-01",
                "send_insurance_email": False,
            },
        )

        assert response.status_code == 200

        stmt = select(Task).where(
            Task.client_id == carrier.id,
            Task.linked_entity_type == "driver",
            Task.linked_entity_id == driver.id,
            Task.module == "driver_ops",
        )
        result = await db.exec(stmt)
        tasks = result.all()
        ins_tasks = [t for t in tasks if "insurance" in t.title.lower()]
        assert len(ins_tasks) == 1

    @pytest.mark.asyncio
    async def test_send_insurance_email_true_with_contacts_still_creates_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Insurance-removal task is also created when send_insurance_email=True."""
        from fleetmule_core.models.task import Task
        from sqlmodel import select

        carrier = await _make_client(db, admin_user, "9900051")
        driver = await _make_driver(
            db, carrier.id, first_name="Mary", last_name="Johnson"
        )

        contact = InsuranceContact(
            client_id=carrier.id,
            agent_name="Policy Agent",
            agent_email="policy@coverage.com",
            company_name="Coverage Co",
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

        stmt = select(Task).where(
            Task.client_id == carrier.id,
            Task.linked_entity_type == "driver",
            Task.linked_entity_id == driver.id,
            Task.module == "driver_ops",
        )
        result = await db.exec(stmt)
        tasks = result.all()
        assert len(tasks) == 2


# ===========================================================================
# TestDriverTerminateDriverEmail
# ===========================================================================


class TestDriverTerminateDriverEmail:
    """POST /terminate accepts send_driver_email and threads it to the service.

    The email service is mocked (APP_DEBUG_MOCK_EMAIL_SERVICE=true in tests),
    so these assertions focus on the request being accepted and the driver
    email service method being invoked (or not), rather than actual delivery.
    """

    @pytest.mark.asyncio
    async def test_terminate_with_send_driver_email_true_and_email_present_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """send_driver_email=True with driver.email set reaches the email service."""
        from fleetmule_core.integrations.email import base as email_base

        mock_send = Mock()
        monkeypatch.setattr(
            email_base.BaseEmailService,
            "send_driver_termination_email",
            mock_send,
        )

        carrier = await _make_client(db, admin_user, "9900060")
        driver = await _make_driver(
            db, carrier.id, first_name="Nina", last_name="Reyes"
        )
        driver.email = "nina.reyes@example.com"
        await driver.save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "termination_date": "2026-03-01",
                "send_driver_email": True,
            },
        )

        assert response.status_code == 200
        assert response.json()["status"] == "terminated"
        mock_send.assert_called_once()
        call_kwargs = mock_send.call_args.kwargs
        assert call_kwargs["to_email"] == "nina.reyes@example.com"
        assert call_kwargs["driver_first_name"] == "Nina"
        assert "reason" not in call_kwargs

    @pytest.mark.asyncio
    async def test_terminate_with_send_driver_email_true_and_no_email_skips(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """send_driver_email=True but driver has no email: request still succeeds
        and the driver email service method is not called."""
        from fleetmule_core.integrations.email import base as email_base

        mock_send = Mock()
        monkeypatch.setattr(
            email_base.BaseEmailService,
            "send_driver_termination_email",
            mock_send,
        )

        carrier = await _make_client(db, admin_user, "9900061")
        driver = await _make_driver(
            db, carrier.id, first_name="Omar", last_name="Diallo"
        )
        assert driver.email is None

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "termination_date": "2026-03-01",
                "send_driver_email": True,
            },
        )

        assert response.status_code == 200
        assert response.json()["status"] == "terminated"
        mock_send.assert_not_called()

    @pytest.mark.asyncio
    async def test_terminate_without_send_driver_email_flag_does_not_send(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Default (send_driver_email omitted / False) never sends the driver email,
        even when the driver has an email on file — confirming opt-in default."""
        from fleetmule_core.integrations.email import base as email_base

        mock_send = Mock()
        monkeypatch.setattr(
            email_base.BaseEmailService,
            "send_driver_termination_email",
            mock_send,
        )

        carrier = await _make_client(db, admin_user, "9900062")
        driver = await _make_driver(
            db, carrier.id, first_name="Priya", last_name="Nair"
        )
        driver.email = "priya.nair@example.com"
        await driver.save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{driver.id}/terminate",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"termination_date": "2026-03-01"},
        )

        assert response.status_code == 200
        mock_send.assert_not_called()
