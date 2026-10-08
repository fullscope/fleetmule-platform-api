"""
Integration tests for the cross-carrier candidate transfer endpoint.
"""

from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.document import (
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.driver_application import DriverApplication
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from fleetmule_core.services import driver_archive
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

_S3_PATCH = "fleetmule_core.integrations.s3.get_s3_service"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(
    db: AsyncSession, user: User, *, usdot: str, name: str, with_role: bool = True
) -> Client:
    """Create a carrier with membership for ``user``; optionally as owner."""
    c = Client(name=name, usdot_number=usdot, driver_count=0, vehicle_count=0)
    await c.save(db)
    m = UserClientMembership(user_id=user.id, client_id=c.id, access_scope="full")
    await m.save(db)
    if with_role:
        await auto_assign_carrier_owner(db, user=user, carrier=c)
    return c


async def _make_candidate_with_data(db: AsyncSession, client_id: int) -> Driver:
    """Candidate with application data and one document + file."""
    candidate = Driver(
        client_id=client_id,
        first_name="Ali",
        last_name="Khan",
        email="ali@example.com",
        license_number="D7654321",
        status=DriverStatus.screening,
    )
    await candidate.save(db)
    await DriverApplication(
        driver_id=candidate.id,
        first_name="Ali",
        street_address="1 Main St",
        fcra_consent=True,
        signature_name="Ali Khan",
    ).save(db)
    doc = EntityDocument(
        client_id=client_id,
        entity_type=EntityType.candidate,
        entity_id=candidate.id,
        document_type="Medical card",
    )
    await doc.save(db)
    await EntityDocumentFile(
        document_id=doc.id,
        s3_key=f"clients/{client_id}/candidate/{candidate.id}/Medical_card/card.pdf",
        filename="card.pdf",
        mime_type="application/pdf",
    ).save(db)
    return candidate


def _mock_s3() -> MagicMock:
    s3 = MagicMock()
    s3.copy_object.return_value = True
    return s3


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestTransferCandidate:
    @pytest.mark.asyncio
    async def test_transfer_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        source = await _make_carrier(db, admin_user, usdot="TR10001", name="Chambers")
        target = await _make_carrier(db, admin_user, usdot="TR10002", name="Loadmode")
        candidate = await _make_candidate_with_data(db, source.id)

        mock_s3 = _mock_s3()
        with patch(_S3_PATCH, return_value=mock_s3):
            resp = await client.post(
                f"/api/v1/carriers/{source.id}/candidates/{candidate.id}/transfer",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"target_carrier_id": target.id},
            )

        assert resp.status_code == 201, resp.text
        data = resp.json()
        assert data["client_id"] == target.id
        assert data["status"] == "lead"
        assert data["first_name"] == "Ali"
        assert data["email"] == "ali@example.com"
        new_id = data["id"]
        assert new_id != candidate.id

        # Source is archived with a reason naming the destination.
        await db.refresh(candidate)
        assert candidate.status == DriverStatus.archived
        details = await driver_archive.archive_details(db, [candidate.id])
        assert "Loadmode" in details[candidate.id].reason
        assert candidate.application_token_expires_at is not None

        # Application copied with consents reset.
        new_app = (
            await db.execute(
                select(DriverApplication).where(DriverApplication.driver_id == new_id)
            )
        ).scalar_one()
        assert new_app.street_address == "1 Main St"
        assert new_app.fcra_consent is None
        assert new_app.signature_name is None

        # Document copied under the destination tenant's S3 prefix.
        new_doc = (
            await db.execute(
                select(EntityDocument).where(
                    EntityDocument.client_id == target.id,
                    EntityDocument.entity_id == new_id,
                )
            )
        ).scalar_one()
        new_file = (
            await db.execute(
                select(EntityDocumentFile).where(
                    EntityDocumentFile.document_id == new_doc.id
                )
            )
        ).scalar_one()
        assert new_file.s3_key.startswith(f"clients/{target.id}/candidate/{new_id}/")
        src_key, dst_key = mock_s3.copy_object.call_args.args
        assert src_key.startswith(f"clients/{source.id}/")
        assert dst_key == new_file.s3_key

        # Destination candidate is fetchable under the target carrier.
        get_resp = await client.get(
            f"/api/v1/carriers/{target.id}/candidates/{new_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert get_resp.status_code == 200, get_resp.text

    @pytest.mark.asyncio
    async def test_transfer_sends_nothing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        source = await _make_carrier(db, admin_user, usdot="TR20001", name="Chambers")
        target = await _make_carrier(db, admin_user, usdot="TR20002", name="Loadmode")
        candidate = await _make_candidate_with_data(db, source.id)

        with patch(_S3_PATCH, return_value=_mock_s3()):
            resp = await client.post(
                f"/api/v1/carriers/{source.id}/candidates/{candidate.id}/transfer",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"target_carrier_id": target.id},
            )

        assert resp.status_code == 201, resp.text
        data = resp.json()
        assert not data.get("application_link_sent_count")
        assert not data.get("application_consent_sent_count")
        assert data.get("application_consent_status") is None
        assert data.get("application_status") is None

    @pytest.mark.asyncio
    async def test_transfer_403_when_not_member_of_target(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        source = await _make_carrier(db, admin_user, usdot="TR30001", name="Chambers")
        # Target carrier exists but the actor has no membership there.
        other_owner = User(
            email="other-owner@example.com",
            first_name="Other",
            last_name="Owner",
            is_active=True,
        )
        await other_owner.save(db)
        target = await _make_carrier(db, other_owner, usdot="TR30002", name="Loadmode")
        candidate = await _make_candidate_with_data(db, source.id)

        resp = await client.post(
            f"/api/v1/carriers/{source.id}/candidates/{candidate.id}/transfer",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"target_carrier_id": target.id},
        )

        assert resp.status_code == 403, resp.text
        # Nothing was created at the destination.
        rows = (
            await db.execute(select(Driver).where(Driver.client_id == target.id))
        ).all()
        assert rows == []

    @pytest.mark.asyncio
    async def test_transfer_403_when_no_hiring_permission_on_target(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        source = await _make_carrier(db, admin_user, usdot="TR40001", name="Chambers")
        # Viewer role on the target -> member, but no hiring.manage.
        target = await _make_carrier(
            db, admin_user, usdot="TR40002", name="Loadmode", with_role=False
        )
        await assign_carrier_role(
            db,
            user=admin_user,
            carrier_id=target.id,
            role_name="viewer",
            actor=admin_user,
        )
        candidate = await _make_candidate_with_data(db, source.id)

        resp = await client.post(
            f"/api/v1/carriers/{source.id}/candidates/{candidate.id}/transfer",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"target_carrier_id": target.id},
        )

        assert resp.status_code == 403, resp.text
        assert "Loadmode" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_transfer_404_when_target_missing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        source = await _make_carrier(db, admin_user, usdot="TR50001", name="Chambers")
        candidate = await _make_candidate_with_data(db, source.id)

        resp = await client.post(
            f"/api/v1/carriers/{source.id}/candidates/{candidate.id}/transfer",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"target_carrier_id": 999_999},
        )

        assert resp.status_code == 404, resp.text

    @pytest.mark.asyncio
    async def test_transfer_400_for_hired_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        source = await _make_carrier(db, admin_user, usdot="TR60001", name="Chambers")
        target = await _make_carrier(db, admin_user, usdot="TR60002", name="Loadmode")
        driver = Driver(
            client_id=source.id,
            first_name="Hired",
            last_name="Driver",
            status=DriverStatus.active,
        )
        await driver.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{source.id}/candidates/{driver.id}/transfer",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"target_carrier_id": target.id},
        )

        assert resp.status_code == 400, resp.text

    @pytest.mark.asyncio
    async def test_transfer_400_for_same_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        source = await _make_carrier(db, admin_user, usdot="TR70001", name="Chambers")
        candidate = await _make_candidate_with_data(db, source.id)

        resp = await client.post(
            f"/api/v1/carriers/{source.id}/candidates/{candidate.id}/transfer",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"target_carrier_id": source.id},
        )

        assert resp.status_code == 400, resp.text
