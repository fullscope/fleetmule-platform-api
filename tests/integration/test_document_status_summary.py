"""GET /compliance/documents/summary — fleet-wide document-status dashboard."""

from datetime import UTC, datetime, timedelta

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.document import DocumentStatus, EntityDocument
from fleetmule_core.models.driver import (
    Driver,
    DriverStatus,
    Vehicle,
    VehicleStatus,
    VehicleType,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from fleetmule_core.services.compliance_service import DocumentSlotCounts
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# The expiring count arrives with the fleetmule-core release after v1.0.0;
# at an older pin the summary reports it as null.
_EXPIRING_IN_CORE = "expiring" in DocumentSlotCounts.__dataclass_fields__


async def _add_carrier_owner_access(
    db: AsyncSession, user: User, carrier: Client
) -> None:
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _add_role(
    db: AsyncSession,
    *,
    user: User,
    carrier: Client,
    role_name: str,
    actor: User,
) -> None:
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await assign_carrier_role(
        db,
        user=user,
        carrier_id=carrier.id,
        role_name=role_name,
        actor=actor,
    )


class TestDocumentStatusSummaryEndpoint:
    async def test_returns_slot_counts(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = Client(
            name="X9 Logistics",
            usdot_number="8884242",
            settings={
                "required_documents": {
                    "driver": ["CDL Front", "Medical card"],
                    "vehicle": [],
                    "truck": ["IRP"],
                    "trailer": ["IFTA"],
                    "carrier": [],
                }
            },
        )
        await carrier.save(db)
        await _add_carrier_owner_access(db, admin_user, carrier)

        driver = Driver(
            client_id=carrier.id,
            first_name="Ana",
            last_name="Reyes",
            status=DriverStatus.active,
        )
        await driver.save(db)
        await EntityDocument(
            client_id=carrier.id,
            entity_type="driver",
            entity_id=driver.id,
            document_type="CDL Front",
            status=DocumentStatus.valid,
            # Inside the 30-day alert window: OK, and counted as expiring.
            expiry_date=datetime.now(UTC) + timedelta(days=10),
        ).save(db)
        await EntityDocument(
            client_id=carrier.id,
            entity_type="driver",
            entity_id=driver.id,
            document_type="Medical card",
            status=DocumentStatus.valid,
            expiry_date=datetime.now(UTC) - timedelta(days=1),
        ).save(db)

        tractor = Vehicle(
            client_id=carrier.id,
            unit_number="TRK-1",
            type=VehicleType.tractor,
            status=VehicleStatus.active,
        )
        await tractor.save(db)
        trailer = Vehicle(
            client_id=carrier.id,
            unit_number="TRL-1",
            type=VehicleType.trailer,
            status=VehicleStatus.active,
        )
        await trailer.save(db)
        await EntityDocument(
            client_id=carrier.id,
            entity_type="vehicle",
            entity_id=tractor.id,
            document_type="IRP",
            status=DocumentStatus.valid,
        ).save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/documents/summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["carrier_name"] == "X9 Logistics"
        assert body["drivers"]["active_units"] == 1
        assert body["drivers"]["required_slots"] == 2
        assert body["drivers"]["ok"] == 1
        assert body["drivers"]["expired"] == 1
        assert body["drivers"]["missing"] == 0
        assert body["drivers"]["ok_percent"] == 50
        assert body["drivers"]["expiring"] == (1 if _EXPIRING_IN_CORE else None)
        assert body["vehicles"]["active_units"] == 2
        assert body["vehicles"]["required_slots"] == 2
        assert body["vehicles"]["ok"] == 1
        assert body["vehicles"]["missing"] == 1
        assert body["vehicles"]["expired"] == 0
        assert body["vehicles"]["ok_percent"] == 50
        assert body["vehicles"]["expiring"] == (0 if _EXPIRING_IN_CORE else None)

    async def test_forbidden_without_documents_view(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        super_admin_user: User,
    ):
        """fleet_manager is a carrier member but does not hold documents.view."""
        carrier = Client(name="Locked Carrier", usdot_number="8884243")
        await carrier.save(db)
        await _add_role(
            db,
            user=test_user,
            carrier=carrier,
            role_name="fleet_manager",
            actor=super_admin_user,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/documents/summary",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    async def test_recruiter_with_documents_view_can_read(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        super_admin_user: User,
    ):
        """Recruiters can open Documents, so they can open Analytics too."""
        carrier = Client(name="Hiring Co", usdot_number="8884245")
        await carrier.save(db)
        await _add_role(
            db,
            user=test_user,
            carrier=carrier,
            role_name="recruiter",
            actor=super_admin_user,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/documents/summary",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["carrier_name"] == "Hiring Co"
        assert body["drivers"]["active_units"] == 0
        assert body["vehicles"]["active_units"] == 0

    async def test_other_carrier_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        other = Client(name="Not Yours", usdot_number="8884244")
        await other.save(db)

        response = await client.get(
            f"/api/v1/carriers/{other.id}/compliance/documents/summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403

    async def test_unknown_carrier_returns_404(
        self,
        client: AsyncClient,
        admin_token: str,
    ):
        response = await client.get(
            "/api/v1/carriers/999999999/compliance/documents/summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404
