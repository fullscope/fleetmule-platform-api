"""Integration tests for VehicleIrpData endpoints.

Routes tested:
    GET  /api/v1/carriers/{client_id}/permits/vehicles/{vehicle_id}/irp
    PATCH /api/v1/carriers/{client_id}/permits/vehicles/{vehicle_id}/irp
    POST  /api/v1/carriers/{client_id}/permits/vehicles/{vehicle_id}/irp/extract

RBAC assertions:
    - permits.view:   viewer, fleet_manager, carrier_owner can read
    - permits.manage: fleet_manager, carrier_owner can update/extract
    - viewer cannot update or trigger extraction
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Vehicle
from fleetmule_core.models.irp_data import VehicleIrpData
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _token(user: User) -> str:
    from datetime import timedelta

    return create_access_token(subject=user.id, expires_delta=timedelta(hours=24))


async def _create_carrier(
    db: AsyncSession,
    user: User,
    usdot: str = "9000001",
) -> Client:
    carrier = Client(
        name="IRP Test Carrier",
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


async def _create_vehicle(
    db: AsyncSession,
    client_id: int,
    unit_number: str = "IRP-UNIT-1",
) -> Vehicle:
    vehicle = Vehicle(
        client_id=client_id,
        unit_number=unit_number,
        vin="1FUJA6CK17LY12345",
    )
    await vehicle.save(db)
    return vehicle


async def _create_irp_data(
    db: AsyncSession,
    client_id: int,
    vehicle_id: int,
    *,
    irp_account_number: str = "IRP-ACCT-001",
    registered_weight_lbs: int = 80000,
    registered_states: list[str] | None = None,
    extraction_confidence: float = 0.9,
) -> VehicleIrpData:
    irp = VehicleIrpData(
        client_id=client_id,
        vehicle_id=vehicle_id,
        irp_account_number=irp_account_number,
        registered_weight_lbs=registered_weight_lbs,
        registered_states=registered_states or ["OR", "CA", "WA"],
        extraction_confidence=extraction_confidence,
        extracted_at=datetime.now(UTC),
    )
    await irp.save(db)
    return irp


async def _create_viewer_user(
    db: AsyncSession,
    carrier: Client,
    actor: User,
    email: str = "viewer_irp@example.com",
) -> User:
    """Create a user with only the 'viewer' carrier role."""
    viewer = User(
        email=email,
        first_name="Viewer",
        last_name="IRP",
        hashed_password=get_password_hash("viewer_pass_irp"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await viewer.save(db)
    membership = UserClientMembership(
        user_id=viewer.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await assign_carrier_role(
        db,
        user=viewer,
        carrier_id=carrier.id,
        role_name="viewer",
        actor=actor,
    )
    return viewer


# ===========================================================================
# GET /vehicles/{vehicle_id}/irp
# ===========================================================================


class TestGetVehicleIrpData:
    """GET /api/v1/carriers/{client_id}/permits/vehicles/{vehicle_id}/irp"""

    @pytest.mark.asyncio
    async def test_returns_irp_data_when_exists(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns the IRP record when one exists for the vehicle."""
        carrier = await _create_carrier(db, admin_user, "9100001")
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-1")
        await _create_irp_data(db, carrier.id, vehicle.id)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["vehicle_id"] == vehicle.id
        assert data["client_id"] == carrier.id
        assert data["irp_account_number"] == "IRP-ACCT-001"
        assert data["registered_weight_lbs"] == 80000
        assert set(data["registered_states"]) == {"OR", "CA", "WA"}
        assert data["extraction_confidence"] == 0.9

    @pytest.mark.asyncio
    async def test_returns_404_when_no_data_exists(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 404 when no IRP data has been extracted for the vehicle."""
        carrier = await _create_carrier(db, admin_user, "9100002")
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-2")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404
        assert "No IRP data" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_returns_401_without_token(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 401 when no auth token is provided."""
        carrier = await _create_carrier(db, admin_user, "9100003")
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-3")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp",
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_viewer_can_read_irp_data(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A user with the 'viewer' carrier role can read IRP data (permits.view)."""
        carrier = await _create_carrier(db, admin_user, "9100004")
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-4")
        await _create_irp_data(db, carrier.id, vehicle.id)
        viewer = await _create_viewer_user(
            db, carrier, admin_user, "viewer_irp_read@example.com"
        )
        viewer_token = _token(viewer)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_does_not_return_other_carrier_data(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """IRP data from carrier A is not visible when requesting via carrier B."""
        carrier_a = await _create_carrier(db, admin_user, "9100005")
        vehicle_a = await _create_vehicle(db, carrier_a.id, "IRP-V-5A")
        await _create_irp_data(db, carrier_a.id, vehicle_a.id)

        # Create a second carrier that the admin also owns
        carrier_b = await _create_carrier(db, admin_user, "9100006")

        # Query vehicle_a's IRP data under carrier_b's namespace — should 404.
        response = await client.get(
            f"/api/v1/carriers/{carrier_b.id}/permits/vehicles/{vehicle_a.id}/irp",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404


# ===========================================================================
# PATCH /vehicles/{vehicle_id}/irp
# ===========================================================================


class TestUpdateVehicleIrpData:
    """PATCH /api/v1/carriers/{client_id}/permits/vehicles/{vehicle_id}/irp"""

    @pytest.mark.asyncio
    async def test_updates_correctable_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH updates only provided fields and returns the updated record."""
        carrier = await _create_carrier(db, admin_user, "9200001")
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-20")
        await _create_irp_data(db, carrier.id, vehicle.id)

        payload = {
            "irp_account_number": "UPDATED-ACCT",
            "registered_weight_lbs": 75000,
            "registered_states": ["TX", "NM"],
        }
        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=payload,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["irp_account_number"] == "UPDATED-ACCT"
        assert data["registered_weight_lbs"] == 75000
        assert set(data["registered_states"]) == {"TX", "NM"}
        # Unchanged field should remain
        assert data["extraction_confidence"] == 0.9

    @pytest.mark.asyncio
    async def test_returns_404_when_no_irp_record(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH returns 404 when there is no IRP record for the vehicle."""
        carrier = await _create_carrier(db, admin_user, "9200002")
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-21")

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"irp_account_number": "ACCT"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_viewer_cannot_update_irp_data(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A viewer role (permits.view only) gets 403 on PATCH."""
        carrier = await _create_carrier(db, admin_user, "9200003")
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-22")
        await _create_irp_data(db, carrier.id, vehicle.id)
        viewer = await _create_viewer_user(
            db, carrier, admin_user, "viewer_irp_patch@example.com"
        )
        viewer_token = _token(viewer)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp",
            headers={"Authorization": f"Bearer {viewer_token}"},
            json={"irp_account_number": "SHOULD_FAIL"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_partial_update_does_not_clobber_other_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH with only one field set does not change other fields."""
        carrier = await _create_carrier(db, admin_user, "9200004")
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-23")
        await _create_irp_data(
            db,
            carrier.id,
            vehicle.id,
            irp_account_number="ORIGINAL-ACCT",
            registered_weight_lbs=80000,
        )

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"registered_weight_lbs": 65000},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["registered_weight_lbs"] == 65000
        assert data["irp_account_number"] == "ORIGINAL-ACCT"  # unchanged


# ===========================================================================
# POST /vehicles/{vehicle_id}/irp/extract
# ===========================================================================


class TestTriggerIrpExtraction:
    """POST /api/v1/carriers/{client_id}/permits/vehicles/{vehicle_id}/irp/extract"""

    @pytest.mark.asyncio
    async def test_triggers_extraction_returns_202(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """POST /irp/extract dispatches a Celery task and returns 202."""
        carrier = await _create_carrier(db, admin_user, "9300001")
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-30")

        # Pre-create an IRP record with a document_id so the 400-guard is satisfied
        irp = VehicleIrpData(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            document_id=99,
        )
        await irp.save(db)

        dispatched: list = []

        def fake_send_task(name, args=None, queue=None, **kwargs):
            dispatched.append({"name": name, "args": args, "queue": queue})

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp/extract",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 202

        # Verify the Celery task was dispatched
        assert len(dispatched) == 1
        assert "irp_extraction" in dispatched[0]["name"]
        assert dispatched[0]["queue"] == "permits"

    @pytest.mark.asyncio
    async def test_creates_irp_stub_if_none_exists(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """POST /irp/extract with document_id creates a stub record when none exists."""
        carrier = await _create_carrier(db, admin_user, "9300002")
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-31")

        def fake_send_task(*args, **kwargs):
            pass

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        # document_id is required — provide it as a query param
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp/extract"
            "?document_id=88",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 202
        data = response.json()
        assert data["vehicle_id"] == vehicle.id
        assert data["client_id"] == carrier.id
        assert data["id"] is not None
        assert data["document_id"] == 88

    @pytest.mark.asyncio
    async def test_extract_with_document_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """POST /irp/extract with document_id stores the document reference."""
        carrier = await _create_carrier(db, admin_user, "9300003")
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-32")

        def fake_send_task(*args, **kwargs):
            pass

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        # Pass document_id=99 (doesn't exist in DB but endpoint accepts it
        # and stores it on the stub record for the task to use later).
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp/extract"
            "?document_id=99",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 202
        data = response.json()
        assert data["document_id"] == 99

    @pytest.mark.asyncio
    async def test_viewer_cannot_trigger_extraction(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """A viewer role (permits.view only) gets 403 on POST /irp/extract."""
        carrier = await _create_carrier(db, admin_user, "9300004")
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-33")
        viewer = await _create_viewer_user(
            db, carrier, admin_user, "viewer_irp_extract@example.com"
        )
        viewer_token = _token(viewer)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp/extract",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_extract_returns_401_without_auth(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST /irp/extract without a token returns 401."""
        carrier = await _create_carrier(db, admin_user, "9300005")
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-34")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp/extract",
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_task_args_include_vehicle_and_client_ids(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """The dispatched Celery task receives document_id, vehicle_id, client_id."""
        carrier = await _create_carrier(db, admin_user, "9300006")
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-35")

        # Pre-create an IRP record with a document_id so the 400-guard is satisfied
        irp = VehicleIrpData(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            document_id=77,
        )
        await irp.save(db)

        captured: list = []

        def fake_send_task(name, args=None, queue=None, **kwargs):
            captured.append({"name": name, "args": args})

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp/extract",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert len(captured) == 1
        task_args = captured[0]["args"]
        # args: [document_id, vehicle_id, client_id]
        assert task_args[0] == 77  # document_id from the pre-existing record
        assert task_args[1] == vehicle.id
        assert task_args[2] == carrier.id
