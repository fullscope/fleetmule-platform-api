"""Integration tests for VehicleIrpData endpoints.

Routes tested:
    GET  /api/v1/carriers/{client_id}/permits/vehicles/{vehicle_id}/irp
    PATCH /api/v1/carriers/{client_id}/permits/vehicles/{vehicle_id}/irp
    POST  /api/v1/carriers/{client_id}/permits/vehicles/{vehicle_id}/irp/extract

RBAC assertions:
    - permits.view:   viewer, fleet_manager, carrier_owner can read
    - permits.manage: fleet_manager, carrier_owner can update/extract
    - viewer cannot update or trigger extraction

Worker tested:
    run_irp_extraction reads only the carrier's own document
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.document import EntityDocument, EntityType
from fleetmule_core.models.driver import Vehicle
from fleetmule_core.models.irp_data import VehicleIrpData
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _token(user: User) -> str:
    from datetime import timedelta

    return create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=24)
    )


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


async def _create_document(
    db: AsyncSession, client_id: int, vehicle_id: int
) -> EntityDocument:
    document = EntityDocument(
        client_id=client_id,
        entity_type=EntityType.vehicle,
        entity_id=vehicle_id,
        document_type="IRP Cab Card",
    )
    await document.save(db)
    return document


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
        document = await _create_document(db, carrier.id, vehicle.id)

        def fake_send_task(*args, **kwargs):
            pass

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        # document_id is required — provide it as a query param
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp/extract"
            f"?document_id={document.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 202
        data = response.json()
        assert data["vehicle_id"] == vehicle.id
        assert data["client_id"] == carrier.id
        assert data["id"] is not None
        assert data["document_id"] == document.id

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
        document = await _create_document(db, carrier.id, vehicle.id)

        def fake_send_task(*args, **kwargs):
            pass

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp/extract"
            f"?document_id={document.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 202
        data = response.json()
        assert data["document_id"] == document.id

    @pytest.mark.asyncio
    async def test_refuses_another_carriers_vehicle(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Another carrier's vehicle id is a 404, with no IRP row and no job."""
        carrier = await _create_carrier(db, admin_user, "9300007")
        own_vehicle = await _create_vehicle(db, carrier.id, "IRP-V-35")
        document = await _create_document(db, carrier.id, own_vehicle.id)
        other = Client(name="Other IRP Carrier", usdot_number="9300008")
        await other.save(db)
        foreign_vehicle = await _create_vehicle(db, other.id, "IRP-V-36")

        dispatched: list = []
        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(
            celery_mod.app, "send_task", lambda *a, **kw: dispatched.append(a)
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{foreign_vehicle.id}"
            f"/irp/extract?document_id={document.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404
        assert response.json()["detail"] == "Vehicle not found"
        rows = await db.execute(
            select(VehicleIrpData).where(
                VehicleIrpData.vehicle_id == foreign_vehicle.id
            )
        )
        assert rows.scalars().all() == []
        assert dispatched == []

    @pytest.mark.asyncio
    async def test_refuses_an_archived_vehicle(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """An archived vehicle is a 400, with no IRP row and no job."""
        carrier = await _create_carrier(db, admin_user, "9300014")
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-42")
        document = await _create_document(db, carrier.id, vehicle.id)
        vehicle.archived_at = datetime.now(UTC)
        await vehicle.save(db)

        dispatched: list = []
        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(
            celery_mod.app, "send_task", lambda *a, **kw: dispatched.append(a)
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp/extract"
            f"?document_id={document.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400
        assert response.json()["detail"] == "Vehicle is archived"
        rows = await db.execute(
            select(VehicleIrpData).where(VehicleIrpData.vehicle_id == vehicle.id)
        )
        assert rows.scalars().all() == []
        assert dispatched == []

    @pytest.mark.asyncio
    async def test_refuses_another_carriers_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Another carrier's document id is a 404, before any IRP row is written.

        Extracting it would copy that carrier's registration into this one's
        IRP record.
        """
        carrier = await _create_carrier(db, admin_user, "9300009")
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-37")
        other = Client(name="Other IRP Carrier", usdot_number="9300010")
        await other.save(db)
        other_vehicle = await _create_vehicle(db, other.id, "IRP-V-38")
        foreign_document = await _create_document(db, other.id, other_vehicle.id)

        dispatched: list = []
        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(
            celery_mod.app, "send_task", lambda *a, **kw: dispatched.append(a)
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp/extract"
            f"?document_id={foreign_document.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404
        assert response.json()["detail"] == "Document not found"
        rows = await db.execute(
            select(VehicleIrpData).where(VehicleIrpData.vehicle_id == vehicle.id)
        )
        assert rows.scalars().all() == []
        assert dispatched == []

    @pytest.mark.asyncio
    async def test_refuses_a_document_filed_under_another_vehicle(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """The carrier's own document is refused when it is filed under another
        vehicle: extracting it copies that vehicle's registration into this
        one's IRP record."""
        carrier = await _create_carrier(db, admin_user, "9300015")
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-43")
        sibling = await _create_vehicle(db, carrier.id, "IRP-V-44")
        siblings_document = await _create_document(db, carrier.id, sibling.id)

        dispatched: list = []
        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(
            celery_mod.app, "send_task", lambda *a, **kw: dispatched.append(a)
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp/extract"
            f"?document_id={siblings_document.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400
        assert response.json()["detail"] == (
            f"Document {siblings_document.id} is filed under another record, not "
            "this vehicle. Pass a document filed under this vehicle."
        )
        rows = await db.execute(
            select(VehicleIrpData).where(VehicleIrpData.vehicle_id == vehicle.id)
        )
        assert rows.scalars().all() == []
        assert dispatched == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("entity_type", "linked"),
        [
            pytest.param(EntityType.vehicle, False, id="unlinked"),
            pytest.param(EntityType.carrier, True, id="filed_under_the_carrier"),
        ],
    )
    async def test_accepts_a_document_not_filed_under_another_record(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
        entity_type: EntityType,
        linked: bool,
    ):
        """An upload awaiting its link, or the carrier's own IRP registration,
        describes no other record, so it may be read into the vehicle's."""
        carrier = await _create_carrier(
            db, admin_user, "9300016" if linked else "9300017"
        )
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-45")
        document = EntityDocument(
            client_id=carrier.id,
            entity_type=entity_type,
            entity_id=carrier.id if linked else None,
            document_type="IRP Registration",
        )
        await document.save(db)

        dispatched: list = []
        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(
            celery_mod.app, "send_task", lambda *a, **kw: dispatched.append(kw)
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp/extract"
            f"?document_id={document.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 202, response.text
        assert response.json()["document_id"] == document.id
        assert [call["args"][0] for call in dispatched] == [document.id]

    @pytest.mark.asyncio
    async def test_no_document_returns_400_without_writing_a_stub(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A refused extraction leaves no empty IRP record behind to read as data."""
        carrier = await _create_carrier(db, admin_user, "9300013")
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-41")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp/extract",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400
        assert response.json()["detail"] == (
            "No document is linked to this vehicle's IRP data. Pass document_id, "
            "uploading the IRP document first if it is not on file."
        )
        read = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}/irp",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert read.status_code == 404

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


# ===========================================================================
# Worker: _run_extraction
# ===========================================================================


class TestRunExtractionDocumentScope:
    """The worker reads only the carrier's own document, whatever the row names."""

    @pytest.mark.asyncio
    async def test_another_carriers_document_is_not_read(self, db: AsyncSession):
        """A row written before the route checked the id still names it."""
        from src.workers.tasks import irp_extraction

        carrier = Client(name="IRP Worker Carrier", usdot_number="9300011")
        await carrier.save(db)
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-39")
        other = Client(name="Other IRP Worker Carrier", usdot_number="9300012")
        await other.save(db)
        other_vehicle = await _create_vehicle(db, other.id, "IRP-V-40")
        foreign_document = await _create_document(db, other.id, other_vehicle.id)
        await VehicleIrpData(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            document_id=foreign_document.id,
        ).save(db)

        @asynccontextmanager
        async def fake_get_async_db():
            yield db

        with (
            patch.object(irp_extraction, "get_async_db", fake_get_async_db),
            patch.object(
                irp_extraction, "_fetch_document_bytes", new_callable=AsyncMock
            ) as fetch,
            patch(
                "fleetmule_core.services.irp_extraction_service.extract_irp_data",
                new_callable=AsyncMock,
            ) as extract,
        ):
            result = await irp_extraction._run_extraction(
                foreign_document.id, vehicle.id, carrier.id
            )

        assert result == {"success": False, "error": "Document not found"}
        fetch.assert_not_awaited()
        extract.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_document_filed_under_another_vehicle_is_not_read(
        self, db: AsyncSession
    ):
        """A row written before the route checked the vehicle still names it."""
        from src.workers.tasks import irp_extraction

        carrier = Client(name="IRP Worker Sibling Carrier", usdot_number="9300018")
        await carrier.save(db)
        vehicle = await _create_vehicle(db, carrier.id, "IRP-V-46")
        sibling = await _create_vehicle(db, carrier.id, "IRP-V-47")
        siblings_document = await _create_document(db, carrier.id, sibling.id)
        await VehicleIrpData(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            document_id=siblings_document.id,
        ).save(db)

        @asynccontextmanager
        async def fake_get_async_db():
            yield db

        with (
            patch.object(irp_extraction, "get_async_db", fake_get_async_db),
            patch.object(
                irp_extraction, "_fetch_document_bytes", new_callable=AsyncMock
            ) as fetch,
            patch(
                "fleetmule_core.services.irp_extraction_service.extract_irp_data",
                new_callable=AsyncMock,
            ) as extract,
        ):
            result = await irp_extraction._run_extraction(
                siblings_document.id, vehicle.id, carrier.id
            )

        assert result == {
            "success": False,
            "error": "Document is filed under another record",
        }
        fetch.assert_not_awaited()
        extract.assert_not_awaited()
