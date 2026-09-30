"""POST .../drivers/{id}/merge and .../candidates/{id}/merge.

The duplicate banner's merge button: fold the other record into the one being
viewed, archive the other. What crosses is ``driver_merge_service``'s business
and tested in fleetmule-core; these pin the HTTP contract — who may, which
records, and what comes back.
"""

from datetime import date

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.document import EntityDocument, EntityType
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from tests.conftest import requires_driver_merge_core

pytestmark = [pytest.mark.asyncio, requires_driver_merge_core]


async def _carrier(db: AsyncSession, owner: User, usdot: str) -> Client:
    carrier = await Client(
        name=f"Carrier {usdot}", usdot_number=usdot, driver_count=0, vehicle_count=0
    ).save(db)
    await UserClientMembership(
        user_id=owner.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
    return carrier


async def _person(db: AsyncSession, carrier: Client, **overrides) -> Driver:
    fields = {
        "first_name": "Richard",
        "last_name": "Petersen",
        "email": "rpetersen@wolfonellc.com",
        "license_number": "Z-333-52-5223",
        "lifecycle_stage": LifecycleStage.screening,
        **overrides,
    }
    return await Driver(client_id=carrier.id, **fields).save(db)


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


class TestMergeCandidate:
    async def test_merges_the_twin_and_archives_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user, "MG100001")
        kept = await _person(db, carrier)
        twin = await _person(
            db,
            carrier,
            email="richard.p@gmail.com",
            license_number="z333525223",
            phone="6054848807",
            date_of_birth=date(1985, 6, 1),
        )
        await EntityDocument(
            client_id=carrier.id,
            entity_type=EntityType.candidate,
            entity_id=twin.id,
            document_type="CDL Front",
        ).save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{kept.id}/merge",
            json={"duplicate_id": twin.id},
            headers=_auth(admin_token),
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert (body["survivor_id"], body["merged_id"]) == (kept.id, twin.id)
        assert "phone" in body["filled_fields"]
        assert body["moved"]["entity_documents"] == 1

        rows = {
            d.id: d
            for d in (
                await db.exec(
                    select(Driver)
                    .where(Driver.client_id == carrier.id)
                    .execution_options(populate_existing=True)
                )
            ).all()
        }
        assert rows[kept.id].phone == "6054848807"
        assert rows[kept.id].email == "rpetersen@wolfonellc.com"
        assert rows[twin.id].archived_at is not None
        assert rows[twin.id].merged_into_driver_id == kept.id

        banner = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{kept.id}/possible-duplicates",
            headers=_auth(admin_token),
        )
        assert banner.json() == []

    async def test_another_carriers_record_is_not_found(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user, "MG100002")
        elsewhere = await _carrier(db, admin_user, "MG100003")
        kept = await _person(db, carrier)
        stranger = await _person(db, elsewhere)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{kept.id}/merge",
            json={"duplicate_id": stranger.id},
            headers=_auth(admin_token),
        )

        assert response.status_code == 404
        await db.refresh(stranger)
        assert stranger.archived_at is None

    async def test_merging_a_record_into_itself_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user, "MG100004")
        kept = await _person(db, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{kept.id}/merge",
            json={"duplicate_id": kept.id},
            headers=_auth(admin_token),
        )

        assert response.status_code == 400

    async def test_requires_hiring_manage(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        """Membership without a carrier role holding ``hiring.manage`` is refused."""
        carrier = await _carrier(db, admin_user, "MG100005")
        await UserClientMembership(
            user_id=test_user.id, client_id=carrier.id, access_scope="full"
        ).save(db)
        kept = await _person(db, carrier)
        twin = await _person(db, carrier, email="richard.p@gmail.com")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{kept.id}/merge",
            json={"duplicate_id": twin.id},
            headers=_auth(test_token),
        )

        assert response.status_code == 403
        await db.refresh(twin)
        assert twin.archived_at is None


class TestMergeDriver:
    async def test_merges_into_a_hired_driver(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user, "MG200001")
        kept = await _person(db, carrier, lifecycle_stage=LifecycleStage.active)
        twin = await _person(db, carrier, email="richard.p@gmail.com")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{kept.id}/merge",
            json={"duplicate_id": twin.id},
            headers=_auth(admin_token),
        )

        assert response.status_code == 200, response.text
        await db.refresh(twin)
        assert twin.merged_into_driver_id == kept.id

    async def test_requires_drivers_delete(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, admin_user, "MG200002")
        await UserClientMembership(
            user_id=test_user.id, client_id=carrier.id, access_scope="full"
        ).save(db)
        kept = await _person(db, carrier, lifecycle_stage=LifecycleStage.active)
        twin = await _person(db, carrier, email="richard.p@gmail.com")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{kept.id}/merge",
            json={"duplicate_id": twin.id},
            headers=_auth(test_token),
        )

        assert response.status_code == 403
