"""POST .../drivers/{id}/merge and .../candidates/{id}/merge.

The duplicate banner's merge button: fold the other record into the one being
viewed, archive the other. What crosses is ``driver_merge_service``'s business
and tested in fleetmule-core; these pin the HTTP contract — who may, which
records, and what comes back.
"""

from datetime import date, timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.document import EntityDocument, EntityType
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from fleetmule_core.services import driver_archive
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token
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
        "status": DriverStatus.screening,
        **overrides,
    }
    return await Driver(client_id=carrier.id, **fields).save(db)


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


async def _member_token(
    db: AsyncSession, carrier: Client, owner: User, role: str, email: str
) -> str:
    """A carrier member holding just ``role``, and a token for them."""
    user = await User(
        email=email,
        first_name="Member",
        last_name="User",
        role=SystemRoleEnum.user,
        is_active=True,
    ).save(db)
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name=role, actor=owner
    )
    return create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
    )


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
        assert rows[twin.id].status == DriverStatus.archived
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
        assert stranger.status != DriverStatus.archived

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
        assert twin.status != DriverStatus.archived


class TestMergeDriver:
    async def test_merges_into_a_hired_driver(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user, "MG200001")
        kept = await _person(db, carrier, status=DriverStatus.active)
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
        kept = await _person(db, carrier, status=DriverStatus.active)
        twin = await _person(db, carrier, email="richard.p@gmail.com")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{kept.id}/merge",
            json={"duplicate_id": twin.id},
            headers=_auth(test_token),
        )

        assert response.status_code == 403


class TestMergeNeedsTheArchivePermissionOfBothRecords:
    """A merge archives one record and rewrites the other.

    Neither route's own gate looks at the stage, so each route also asks for
    the permission that archives each record directly: ``hiring.manage`` for
    a candidate, ``drivers.delete`` for a driver.
    """

    async def test_a_recruiter_cannot_archive_a_driver_through_candidates(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db, admin_user, "MG300001")
        token = await _member_token(
            db, carrier, admin_user, "recruiter", "recruiter@example.com"
        )
        candidate = await _person(db, carrier)
        hired = await _person(
            db,
            carrier,
            email="richard.p@gmail.com",
            status=DriverStatus.active,
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/merge",
            json={"duplicate_id": hired.id},
            headers=_auth(token),
        )

        assert response.status_code == 403
        await db.refresh(hired)
        assert hired.status != DriverStatus.archived

    async def test_a_recruiter_cannot_fold_records_into_a_driver_through_candidates(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db, admin_user, "MG300002")
        token = await _member_token(
            db, carrier, admin_user, "recruiter", "recruiter2@example.com"
        )
        hired = await _person(db, carrier, status=DriverStatus.active)
        candidate = await _person(db, carrier, email="richard.p@gmail.com")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{hired.id}/merge",
            json={"duplicate_id": candidate.id},
            headers=_auth(token),
        )

        assert response.status_code == 403
        await db.refresh(candidate)
        assert candidate.status != DriverStatus.archived

    async def test_driver_ops_cannot_archive_a_candidate_through_drivers(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db, admin_user, "MG300003")
        token = await _member_token(
            db, carrier, admin_user, "driver_ops", "ops@example.com"
        )
        hired = await _person(db, carrier, status=DriverStatus.active)
        candidate = await _person(db, carrier, email="richard.p@gmail.com")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/{hired.id}/merge",
            json={"duplicate_id": candidate.id},
            headers=_auth(token),
        )

        assert response.status_code == 403
        await db.refresh(candidate)
        assert candidate.status != DriverStatus.archived

    async def test_a_recruiter_can_merge_two_candidates(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        carrier = await _carrier(db, admin_user, "MG300004")
        token = await _member_token(
            db, carrier, admin_user, "recruiter", "recruiter3@example.com"
        )
        kept = await _person(db, carrier)
        twin = await _person(db, carrier, email="richard.p@gmail.com")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{kept.id}/merge",
            json={"duplicate_id": twin.id},
            headers=_auth(token),
        )

        assert response.status_code == 200, response.text

    @pytest.mark.parametrize(
        ("archived_from", "expected"),
        [(DriverStatus.screening, 200), (DriverStatus.active, 403)],
    )
    async def test_a_recruiter_merges_an_archived_record_by_what_it_was(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        archived_from: DriverStatus,
        expected: int,
    ):
        # A re-applicant's old archived candidate is hiring's to merge; an
        # archived hired driver still takes drivers.delete.
        carrier = await _carrier(db, admin_user, f"MG3001{expected}")
        token = await _member_token(
            db, carrier, admin_user, "recruiter", f"recruiter{expected}@example.com"
        )
        kept = await _person(db, carrier)
        old = await _person(
            db, carrier, email="richard.p@gmail.com", status=archived_from
        )
        await driver_archive.archive(db, driver=old, actor=admin_user)
        await db.commit()

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{kept.id}/merge",
            json={"duplicate_id": old.id},
            headers=_auth(token),
        )

        assert response.status_code == expected, response.text

    async def test_someone_holding_both_can_merge_a_driver_into_a_candidate(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user, "MG300005")
        candidate = await _person(db, carrier)
        hired = await _person(
            db,
            carrier,
            email="richard.p@gmail.com",
            status=DriverStatus.active,
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/merge",
            json={"duplicate_id": hired.id},
            headers=_auth(admin_token),
        )

        assert response.status_code == 200, response.text
