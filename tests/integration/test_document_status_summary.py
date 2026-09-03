"""GET /compliance/documents/summary — fleet-wide document-status dashboard."""

from datetime import UTC, datetime, timedelta

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.document import DocumentStatus, EntityDocument
from fleetmule_core.models.driver import Driver, DriverStatus, LifecycleStage
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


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
                    "truck": [],
                    "trailer": [],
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
            lifecycle_stage=LifecycleStage.active,
        )
        await driver.save(db)
        await EntityDocument(
            client_id=carrier.id,
            entity_type="driver",
            entity_id=driver.id,
            document_type="CDL Front",
            status=DocumentStatus.valid,
        ).save(db)
        await EntityDocument(
            client_id=carrier.id,
            entity_type="driver",
            entity_id=driver.id,
            document_type="Medical card",
            status=DocumentStatus.valid,
            expiry_date=datetime.now(UTC) - timedelta(days=1),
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
        assert body["vehicles"]["active_units"] == 0
        assert body["vehicles"]["required_slots"] == 0

    async def test_forbidden_without_documents_view(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        carrier = Client(name="Locked Carrier", usdot_number="8884243")
        await carrier.save(db)
        membership = UserClientMembership(
            user_id=test_user.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await membership.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/documents/summary",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    async def test_other_carrier_returns_404(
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
        assert response.status_code in (403, 404)
