"""
Integration tests for the candidate advance endpoint.
"""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationStatus,
    TelematicsProvider,
)
from fleetmule_core.models.document import DocumentStatus, EntityDocument, EntityType
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.driver_application import (
    DriverApplication,
    EmploymentHistory,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import get_password_hash
from tests.conftest import requires_eng907_core, requires_p4r13_core

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_client_with_membership(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    c = Client(
        name="Candidate Test Client",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await c.save(db)
    m = UserClientMembership(
        user_id=user.id,
        client_id=c.id,
        access_scope="full",
    )
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=c)
    return c


async def _make_candidate(
    db: AsyncSession,
    client_id: int,
    *,
    first_name: str = "Candidate",
    last_name: str = "Driver",
    status: DriverStatus = DriverStatus.lead,
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name=first_name,
        last_name=last_name,
        status=status,
    )
    await driver.save(db)
    return driver


async def _make_candidate_document(
    db: AsyncSession,
    client_id: int,
    candidate_id: int,
    *,
    doc_type: str = "CDL",
) -> EntityDocument:
    # A candidate's document is filed as a driver's (ENG-947).
    doc = EntityDocument(
        client_id=client_id,
        entity_type=EntityType.driver,
        entity_id=candidate_id,
        document_type=doc_type,
        status=DocumentStatus.pending_review,
    )
    await doc.save(db)
    return doc


# ---------------------------------------------------------------------------
# POST /{candidate_id}/undo-step
# ---------------------------------------------------------------------------


class TestUndoCandidateStep:
    """Test POST /api/v1/carriers/{client_id}/candidates/{candidate_id}/undo-step"""

    @pytest.mark.asyncio
    async def test_undo_step_returns_updated_candidate(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from src.api.v1.endpoints import candidates as candidates_endpoint

        c = await _make_client_with_membership(db, admin_user, usdot="CA100000")
        candidate = await _make_candidate(db, c.id, first_name="Undo", last_name="Step")
        candidate.drug_test_status = "passed"
        await candidate.save(db)

        async def fake_undo_step_completion(
            db_arg: AsyncSession,
            *,
            actor: User,
            client_id: int,
            candidate: Driver,
            step: str,
            notes: str | None = None,
        ) -> Driver:
            assert db_arg is db
            assert actor.id == admin_user.id
            assert client_id == c.id
            assert step == "drug_test"
            assert notes == "Corrected"
            candidate.drug_test_status = None
            return candidate

        monkeypatch.setattr(
            candidates_endpoint.hiring_service,
            "undo_step_completion",
            fake_undo_step_completion,
            raising=False,
        )

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/undo-step",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"step": "drug_test", "notes": "Corrected"},
        )

        assert resp.status_code == 200
        assert resp.json()["drug_test_status"] is None

    @pytest.mark.asyncio
    async def test_undo_step_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """POST with no Authorization header must return 401."""
        c = await _make_client_with_membership(db, admin_user, usdot="UND100001")
        candidate = await _make_candidate(
            db, c.id, first_name="Unauth", last_name="Test"
        )

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/undo-step",
            json={"step": "drug_test"},
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_undo_step_unknown_step_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST with a step value not in the Literal union must return 422 (schema validation)."""
        c = await _make_client_with_membership(db, admin_user, usdot="UND100002")
        candidate = await _make_candidate(
            db, c.id, first_name="BadStep", last_name="Test"
        )

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/undo-step",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"step": "nonexistent_step"},
        )

        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_undo_step_cross_tenant_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A candidate owned by carrier A must not be accessible via carrier B's URL.

        DriverDep verifies candidate.client_id == client.id and returns 404
        when they do not match.
        """
        carrier_a = await _make_client_with_membership(
            db, admin_user, usdot="UND100003"
        )
        carrier_b = await _make_client_with_membership(
            db, admin_user, usdot="UND100004"
        )
        candidate = await _make_candidate(
            db, carrier_a.id, first_name="CrossTenant", last_name="Test"
        )

        # Access carrier_a's candidate through carrier_b's URL
        resp = await client.post(
            f"/api/v1/carriers/{carrier_b.id}/candidates/{candidate.id}/undo-step",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"step": "drug_test"},
        )

        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# POST /{candidate_id}/restore
# ---------------------------------------------------------------------------


class TestRestoreCandidate:
    """Test POST /api/v1/carriers/{client_id}/candidates/{candidate_id}/restore"""

    @pytest.mark.asyncio
    async def test_restores_an_archived_candidate(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        c = await _make_client_with_membership(db, admin_user, usdot="RSC10001")
        candidate = await _make_candidate(db, c.id)
        candidate.status = DriverStatus.archived
        await candidate.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/restore",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["archived_at"] is None

    @pytest.mark.asyncio
    async def test_an_unknown_candidate_is_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The lookup raised a domain ``NotFound`` nothing caught, so the route
        answered 500 where every other candidate route answers 404."""
        c = await _make_client_with_membership(db, admin_user, usdot="RSC10002")

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/candidates/999999/restore",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 404
        assert resp.json()["detail"] == "Candidate not found"

    @pytest.mark.asyncio
    async def test_another_carriers_candidate_is_404_and_stays_archived(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _make_client_with_membership(db, admin_user, usdot="RSC10003")
        theirs = await _make_client_with_membership(db, admin_user, usdot="RSC10004")
        candidate = await _make_candidate(db, theirs.id)
        candidate.status = DriverStatus.archived
        await candidate.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{mine.id}/candidates/{candidate.id}/restore",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 404
        assert resp.json()["detail"] == "Candidate not found"
        await db.refresh(candidate)
        assert candidate.status == DriverStatus.archived


# ---------------------------------------------------------------------------
# POST /{candidate_id}/advance
# ---------------------------------------------------------------------------


class TestAdvanceCandidateStage:
    """Test POST /api/v1/carriers/{client_id}/candidates/{candidate_id}/advance"""

    @pytest.mark.asyncio
    async def test_a_candidate_s_documents_stay_put_through_hire(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """
        A candidate is a driver (ENG-947): what is filed while hiring is the
        driver's, listed the same way before and after the hire, and the hire
        moves nothing.
        """
        c = await _make_client_with_membership(db, admin_user, usdot="CA100001")
        candidate = await _make_candidate(db, c.id, first_name="Jane", last_name="Doe")
        other = await _make_candidate(db, c.id, first_name="Other", last_name="Doe")
        doc = await _make_candidate_document(db, c.id, candidate.id, doc_type="CDL")
        await _make_candidate_document(db, c.id, other.id, doc_type="CDL")

        async def listed() -> list[int]:
            resp = await client.get(
                f"/api/v1/carriers/{c.id}/documents/",
                headers={"Authorization": f"Bearer {admin_token}"},
                params={"entity_type": "driver", "entity_id": candidate.id},
            )
            assert resp.status_code == 200
            return [d["id"] for d in resp.json()["items"]]

        assert await listed() == [doc.id]

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/advance",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"stage": "active"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["driver"]["status"] == "active"
        # No Datatruck integration → no push attempted.
        assert data["datatruck"] is None

        assert await listed() == [doc.id]
        result = await db.exec(
            select(EntityDocument)
            .where(EntityDocument.id == doc.id)
            .execution_options(populate_existing=True)
        )
        row = result.one()
        assert (row.entity_type, row.entity_id) == (EntityType.driver, candidate.id)

    @pytest.mark.asyncio
    async def test_listing_by_the_old_candidate_name_finds_the_same_documents(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """``candidate`` is a deprecated alias for ``driver``, kept for one
        release so a client built before ENG-947 keeps working."""
        c = await _make_client_with_membership(db, admin_user, usdot="CA100002")
        candidate = await _make_candidate(db, c.id, first_name="Bob", last_name="Smith")
        doc = await _make_candidate_document(
            db, c.id, candidate.id, doc_type="Medical Card"
        )

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/documents/",
            headers={"Authorization": f"Bearer {admin_token}"},
            params={"entity_type": "candidate", "entity_id": candidate.id},
        )

        assert resp.status_code == 200
        assert [d["id"] for d in resp.json()["items"]] == [doc.id]
        assert {d["entity_type"] for d in resp.json()["items"]} == {"driver"}


async def _make_datatruck_integration(
    db: AsyncSession, client_id: int
) -> CarrierIntegration:
    ci = CarrierIntegration(
        client_id=client_id,
        provider=TelematicsProvider.datatruck,
        status=IntegrationStatus.active,
        api_token_encrypted="enc-token",
        settings={"company_name": "acme"},
    )
    await ci.save(db)
    return ci


class TestAdvanceCandidateDatatruck:
    """DataTruck driver creation on hire (POST .../advance with
    create_in_datatruck=true)."""

    @pytest.mark.asyncio
    async def test_hire_with_datatruck_creates_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_membership(db, admin_user, usdot="CADT0001")
        c.mc_number = "MC-654321"
        await c.save(db)
        await _make_datatruck_integration(db, c.id)
        candidate = await _make_candidate(db, c.id, first_name="Dana", last_name="Rio")

        push = AsyncMock(
            return_value={
                "attempted": True,
                "created": True,
                "datatruck_id": 9001,
                "error": None,
            }
        )
        with patch(
            "fleetmule_core.services.datatruck_sync_service.push_driver_to_datatruck",
            push,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/advance",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"stage": "active", "create_in_datatruck": True},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["driver"]["status"] == "active"
        assert data["datatruck"]["created"] is True
        assert data["datatruck"]["datatruck_id"] == 9001
        # Push was invoked with the parsed integer MC number.
        push.assert_awaited_once()
        assert push.await_args.kwargs["mc_number"] == 654321

    @pytest.mark.asyncio
    async def test_hire_with_datatruck_missing_mc_blocks(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_membership(db, admin_user, usdot="CADT0002")
        # No mc_number set on the carrier.
        await _make_datatruck_integration(db, c.id)
        candidate = await _make_candidate(db, c.id, first_name="No", last_name="Mc")

        push = AsyncMock()
        with patch(
            "fleetmule_core.services.datatruck_sync_service.push_driver_to_datatruck",
            push,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/advance",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"stage": "active", "create_in_datatruck": True},
            )

        assert resp.status_code == 400
        assert "MC number" in resp.json()["detail"]
        push.assert_not_awaited()
        # The hire must NOT have happened.
        result = await db.exec(select(Driver).where(Driver.id == candidate.id))
        assert result.one().status != DriverStatus.active

    @pytest.mark.asyncio
    async def test_hire_with_datatruck_api_failure_is_non_blocking(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_membership(db, admin_user, usdot="CADT0003")
        c.mc_number = "654321"
        await c.save(db)
        await _make_datatruck_integration(db, c.id)
        candidate = await _make_candidate(db, c.id, first_name="Soft", last_name="Fail")

        push = AsyncMock(
            return_value={
                "attempted": True,
                "created": False,
                "datatruck_id": None,
                "error": "boom",
            }
        )
        with patch(
            "fleetmule_core.services.datatruck_sync_service.push_driver_to_datatruck",
            push,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/advance",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"stage": "active", "create_in_datatruck": True},
            )

        # Hire still succeeds; the datatruck failure is reported, not raised.
        assert resp.status_code == 200
        data = resp.json()
        assert data["driver"]["status"] == "active"
        assert data["datatruck"]["created"] is False
        assert data["datatruck"]["error"] == "boom"

    @pytest.mark.asyncio
    async def test_hire_without_integration_skips_datatruck(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_membership(db, admin_user, usdot="CADT0004")
        c.mc_number = "654321"
        await c.save(db)
        # No DataTruck integration created.
        candidate = await _make_candidate(db, c.id, first_name="No", last_name="Integ")

        push = AsyncMock()
        with patch(
            "fleetmule_core.services.datatruck_sync_service.push_driver_to_datatruck",
            push,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/advance",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"stage": "active", "create_in_datatruck": True},
            )

        assert resp.status_code == 200
        assert resp.json()["datatruck"] is None
        push.assert_not_awaited()


# ---------------------------------------------------------------------------
# Helpers for application tests
# ---------------------------------------------------------------------------


async def _make_client_with_membership_app(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    c = Client(
        name="App Test Client",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await c.save(db)
    m = UserClientMembership(
        user_id=user.id,
        client_id=c.id,
        access_scope="full",
    )
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=c)
    return c


async def _make_candidate_with_application(
    db: AsyncSession,
    client_id: int,
    *,
    first_name: str = "Test",
    last_name: str = "Driver",
) -> tuple[Driver, DriverApplication]:
    driver = Driver(
        client_id=client_id,
        first_name=first_name,
        last_name=last_name,
        status=DriverStatus.lead,
    )
    await driver.save(db)
    app = DriverApplication(
        driver_id=driver.id,
        first_name=first_name,
        last_name=last_name,
    )
    await app.save(db)
    return driver, app


# ---------------------------------------------------------------------------
# PATCH /{candidate_id}/application
# ---------------------------------------------------------------------------


class TestApplicationEditEndpoint:
    """Test PATCH /api/v1/carriers/{client_id}/candidates/{candidate_id}/application"""

    @pytest.mark.asyncio
    async def test_patch_application_updates_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH updates simple flat fields and returns updated application."""
        c = await _make_client_with_membership_app(db, admin_user, usdot="APP100001")
        driver, app = await _make_candidate_with_application(db, c.id)

        resp = await client.patch(
            f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "Updated", "last_name": "Name", "phone": "5551234567"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["first_name"] == "Updated"
        assert data["last_name"] == "Name"
        assert data["phone"] == "5551234567"

    @pytest.mark.asyncio
    async def test_patch_application_filters_consent_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH silently ignores consent and submission protected fields."""
        c = await _make_client_with_membership_app(db, admin_user, usdot="APP100002")
        driver, app = await _make_candidate_with_application(db, c.id)

        resp = await client.patch(
            f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "AllowedUpdate",
                "fcra_consent": True,
                "signature_name": "Should Not Change",
                "submitted_at": "2024-01-01T00:00:00Z",
            },
        )

        assert resp.status_code == 200
        data = resp.json()
        # Allowed field updated
        assert data["first_name"] == "AllowedUpdate"
        # Protected fields must remain unchanged (not overwritten)
        assert data["fcra_consent"] is None
        assert data["signature_name"] is None

    @pytest.mark.asyncio
    async def test_patch_application_sets_manager_modified(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH sets manager_modified=True and manager_modified_by_id."""
        c = await _make_client_with_membership_app(db, admin_user, usdot="APP100003")
        driver, app = await _make_candidate_with_application(db, c.id)

        resp = await client.patch(
            f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "Modified"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["manager_modified"] is True
        assert data["manager_modified_at"] is not None
        assert data["manager_modified_by_id"] == admin_user.id

    @pytest.mark.asyncio
    async def test_patch_application_creates_activity(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH logs a CandidateActivity with change diff."""
        c = await _make_client_with_membership_app(db, admin_user, usdot="APP100004")
        driver, app = await _make_candidate_with_application(db, c.id)

        resp = await client.patch(
            f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "ActivityTest"},
        )

        assert resp.status_code == 200

        result = await db.exec(
            select(CandidateActivity).where(
                CandidateActivity.driver_id == driver.id,
                CandidateActivity.type == "application_edited",
            )
        )
        activities = result.all()
        assert len(activities) >= 1
        act = activities[0]
        assert "changes" in act.metadata_
        assert "first_name" in act.metadata_["changes"]

    @pytest.mark.asyncio
    async def test_patch_application_persists_emergency_contact_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH persists emergency_contact_name and echoes it back (ENG-769)."""
        c = await _make_client_with_membership_app(db, admin_user, usdot="APP100006")
        driver, app = await _make_candidate_with_application(db, c.id)

        resp = await client.patch(
            f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"emergency_contact_name": "Bob Driver"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["emergency_contact_name"] == "Bob Driver"

        get_resp = await client.get(
            f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert get_resp.status_code == 200
        assert get_resp.json()["emergency_contact_name"] == "Bob Driver"

    @pytest.mark.asyncio
    async def test_patch_application_persists_no_previous_employment(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A recruiter can tick "no previous employment" for a driver, and untick it."""
        c = await _make_client_with_membership_app(db, admin_user, usdot="APP100007")
        driver, app = await _make_candidate_with_application(db, c.id)
        url = f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application"
        headers = {"Authorization": f"Bearer {admin_token}"}

        resp = await client.patch(
            url, headers=headers, json={"no_previous_employment": True}
        )
        assert resp.status_code == 200
        assert resp.json()["no_previous_employment"] is True

        get_resp = await client.get(url, headers=headers)
        assert get_resp.status_code == 200
        assert get_resp.json()["no_previous_employment"] is True

        resp = await client.patch(
            url, headers=headers, json={"no_previous_employment": False}
        )
        assert resp.status_code == 200
        assert resp.json()["no_previous_employment"] is False

    @pytest.mark.asyncio
    async def test_patch_application_requires_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH returns 403 for users without HIRING_MANAGE permission."""
        c = await _make_client_with_membership_app(db, admin_user, usdot="APP100005")
        # Give test_user membership but they're a plain manager without hiring.manage
        m = UserClientMembership(
            user_id=test_user.id,
            client_id=c.id,
            access_scope="full",
        )
        await m.save(db)

        driver, app = await _make_candidate_with_application(db, c.id)

        resp = await client.patch(
            f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"first_name": "ShouldFail"},
        )

        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# POST/PUT/DELETE /{candidate_id}/application/{collection}
# ---------------------------------------------------------------------------


class TestApplicationCollectionCRUD:
    """Test collection entry CRUD endpoints on candidate application."""

    @pytest.mark.asyncio
    async def test_add_collection_entry(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST adds a new employment history entry and returns updated application."""
        c = await _make_client_with_membership_app(db, admin_user, usdot="COL100001")
        driver, app = await _make_candidate_with_application(db, c.id)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application/employment",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "employer_name": "Trucking Co",
                "employer_city": "Chicago",
                "employer_state": "IL",
                "start_date": "2022-01-01",
                "end_date": "2023-06-30",
            },
        )

        assert resp.status_code == 200
        data = resp.json()
        assert len(data["employment_history"]) == 1
        assert data["employment_history"][0]["employer_name"] == "Trucking Co"
        assert data["manager_modified"] is True

    @pytest.mark.asyncio
    async def test_update_collection_entry(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PUT updates an existing employment history entry."""
        c = await _make_client_with_membership_app(db, admin_user, usdot="COL100002")
        driver, app = await _make_candidate_with_application(db, c.id)

        # Create an entry first
        entry = EmploymentHistory(
            driver_application_id=app.id,
            employer_name="Old Company",
            employer_city="Dallas",
            employer_state="TX",
        )
        await entry.save(db)

        resp = await client.put(
            f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application/employment/{entry.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"employer_name": "New Company", "employer_city": "Austin"},
        )

        assert resp.status_code == 200
        data = resp.json()
        updated = next(e for e in data["employment_history"] if e["id"] == entry.id)
        assert updated["employer_name"] == "New Company"
        assert updated["employer_city"] == "Austin"

    @pytest.mark.asyncio
    async def test_delete_collection_entry(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE removes a collection entry from the application."""
        c = await _make_client_with_membership_app(db, admin_user, usdot="COL100003")
        driver, app = await _make_candidate_with_application(db, c.id)

        entry = EmploymentHistory(
            driver_application_id=app.id,
            employer_name="To Delete",
            employer_city="Miami",
            employer_state="FL",
        )
        await entry.save(db)

        resp = await client.delete(
            f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application/employment/{entry.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert all(e["id"] != entry.id for e in data["employment_history"])

    @pytest.mark.asyncio
    async def test_collection_entry_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PUT returns 404 when entry_id does not exist or belongs to another application."""
        c = await _make_client_with_membership_app(db, admin_user, usdot="COL100004")
        driver, app = await _make_candidate_with_application(db, c.id)

        resp = await client.put(
            f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application/employment/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"employer_name": "Ghost Company"},
        )

        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# POST /{candidate_id}/send-sms
# ---------------------------------------------------------------------------


async def _make_candidate_with_phone(
    db: AsyncSession,
    client_id: int,
    *,
    first_name: str = "SMS",
    last_name: str = "Candidate",
    phone: str = "5559990001",
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name=first_name,
        last_name=last_name,
        status=DriverStatus.lead,
        phone=phone,
    )
    await driver.save(db)
    return driver


class TestSendSmsEndpoint:
    """Test POST /api/v1/carriers/{client_id}/candidates/{candidate_id}/send-sms"""

    @pytest.mark.asyncio
    async def test_send_sms_success_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Happy path: mocked send_hiring_sms succeeds and endpoint returns 200 with success=True."""
        c = await _make_client_with_membership_app(db, admin_user, usdot="SMS100001")
        candidate = await _make_candidate_with_phone(db, c.id)

        with patch(
            "fleetmule_core.integrations.sms.SmsService.send_hiring_sms",
            new_callable=AsyncMock,
        ) as mock_send:
            mock_send.return_value = None
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/send-sms",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"sms_type": "application_received"},
            )

        assert resp.status_code == 200
        assert resp.json() == {"success": True}

    @pytest.mark.asyncio
    async def test_send_sms_not_configured_returns_503(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """SmsNotConfiguredError from send_hiring_sms maps to HTTP 503."""
        from fleetmule_core.integrations.sms import SmsNotConfiguredError

        c = await _make_client_with_membership_app(db, admin_user, usdot="SMS100002")
        candidate = await _make_candidate_with_phone(db, c.id)

        with patch(
            "fleetmule_core.integrations.sms.SmsService.send_hiring_sms",
            new_callable=AsyncMock,
            side_effect=SmsNotConfiguredError("Twilio not configured"),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/send-sms",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"sms_type": "application_received"},
            )

        assert resp.status_code == 503
        assert (
            "available for this account yet. Contact Fleetmule support."
            in (resp.json()["detail"])
        )

    @pytest.mark.asyncio
    async def test_send_sms_invalid_number_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """SmsInvalidNumberError from send_hiring_sms maps to HTTP 422."""
        from fleetmule_core.integrations.sms import SmsInvalidNumberError

        c = await _make_client_with_membership_app(db, admin_user, usdot="SMS100003")
        candidate = await _make_candidate_with_phone(db, c.id)

        with patch(
            "fleetmule_core.integrations.sms.SmsService.send_hiring_sms",
            new_callable=AsyncMock,
            side_effect=SmsInvalidNumberError("Invalid phone number"),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/send-sms",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"sms_type": "application_received"},
            )

        assert resp.status_code == 422
        assert "phone number" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_send_sms_authentication_error_returns_502(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """SmsAuthenticationError from send_hiring_sms maps to HTTP 502."""
        from fleetmule_core.integrations.sms import SmsAuthenticationError

        c = await _make_client_with_membership_app(db, admin_user, usdot="SMS100004")
        candidate = await _make_candidate_with_phone(db, c.id)

        with patch(
            "fleetmule_core.integrations.sms.SmsService.send_hiring_sms",
            new_callable=AsyncMock,
            side_effect=SmsAuthenticationError("Invalid credentials"),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/send-sms",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"sms_type": "application_received"},
            )

        assert resp.status_code == 502
        assert "authentication" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_send_sms_delivery_error_returns_502(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """SmsDeliveryError from send_hiring_sms maps to HTTP 502 with sanitized message."""
        from fleetmule_core.integrations.sms import SmsDeliveryError

        c = await _make_client_with_membership_app(db, admin_user, usdot="SMS100005")
        candidate = await _make_candidate_with_phone(db, c.id)

        with patch(
            "fleetmule_core.integrations.sms.SmsService.send_hiring_sms",
            new_callable=AsyncMock,
            side_effect=SmsDeliveryError(
                "Twilio delivery error: Account SID AC123 internal metadata xyz"
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/send-sms",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"sms_type": "application_received"},
            )

        assert resp.status_code == 502
        detail = resp.json()["detail"]
        # Must be the sanitized message — must NOT leak raw Twilio response
        assert "AC123" not in detail
        assert "internal metadata" not in detail
        assert "deliver" in detail.lower()


# ---------------------------------------------------------------------------
# Helpers for clearinghouse check tests
# ---------------------------------------------------------------------------


async def _make_clearinghouse_client(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    c = Client(
        name="Clearinghouse Test Client",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await c.save(db)
    m = UserClientMembership(
        user_id=user.id,
        client_id=c.id,
        access_scope="full",
    )
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=c)
    return c


async def _make_clearinghouse_candidate(
    db: AsyncSession,
    client_id: int,
    *,
    license_number: str | None = "CDL123456",
    license_state: str | None = "TX",
    date_of_birth: str | None = "1985-06-15",
    with_consent: bool = True,
) -> Driver:
    from datetime import date

    dob = date.fromisoformat(date_of_birth) if date_of_birth else None
    driver = Driver(
        client_id=client_id,
        first_name="Clearinghouse",
        last_name="Driver",
        status=DriverStatus.screening,
        license_number=license_number,
        license_state=license_state,
        date_of_birth=dob,
    )
    await driver.save(db)
    if with_consent:
        app = DriverApplication(
            driver_id=driver.id,
            clearinghouse_consent=True,
        )
        await app.save(db)
    return driver


# ---------------------------------------------------------------------------
# Clearinghouse check endpoints
# ---------------------------------------------------------------------------


class TestClearinghouseCheckEndpoints:
    """Tests for POST /{candidate_id}/run-clearinghouse-check and
    GET /{candidate_id}/run-clearinghouse-check/{task_id}/status."""

    # -----------------------------------------------------------------------
    # A. POST /{candidate_id}/run-clearinghouse-check
    # -----------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_clearinghouse_check_unauthenticated(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """No auth token results in 401."""
        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK100001")
        candidate = await _make_clearinghouse_candidate(db, c.id)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/run-clearinghouse-check",
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_clearinghouse_check_missing_license(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Candidate without license_number triggers a 400 error."""
        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK100002")
        candidate = await _make_clearinghouse_candidate(
            db,
            c.id,
            license_number=None,
            license_state=None,
            date_of_birth="1985-06-15",
        )

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/run-clearinghouse-check",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400
        assert "license" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_clearinghouse_check_missing_dob(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Candidate without date_of_birth triggers a 400 error."""
        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK100003")
        candidate = await _make_clearinghouse_candidate(
            db,
            c.id,
            license_number="CDL999",
            license_state="TX",
            date_of_birth=None,
        )

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/run-clearinghouse-check",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400
        assert "date of birth" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_clearinghouse_check_service_not_configured(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When the clearinghouse service is not configured the endpoint returns 503."""
        from unittest.mock import MagicMock

        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK100004")
        candidate = await _make_clearinghouse_candidate(db, c.id)

        # Mock settings to return empty credentials so the 503 guard triggers.
        # The endpoint reads settings directly (not the browser service instance)
        # so we patch get_settings at the endpoint module level.
        with patch("src.settings.settings.get_settings") as mock_settings:
            mock_ch_cfg = MagicMock()
            mock_ch_cfg.email = ""
            mock_ch_cfg.password = ""
            mock_ch_cfg.totp_secret = ""
            mock_settings.return_value.fmcsa_clearinghouse = mock_ch_cfg

            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/run-clearinghouse-check",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 503
        assert (
            "available for this account yet. Contact Fleetmule support."
            in (resp.json()["detail"])
        )

    @pytest.mark.asyncio
    async def test_clearinghouse_check_dispatch_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Happy path: mocked Celery dispatch returns 202 with task_id."""
        from unittest.mock import MagicMock

        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK100005")
        candidate = await _make_clearinghouse_candidate(db, c.id)

        # Mock settings so is_configured check passes (endpoint reads settings
        # directly — no playwright/pyotp import needed on the API side).
        # Dispatch now goes through core's enqueue helper (celery send_task by
        # name), so mock that boundary rather than the task's .delay().
        with (
            patch("src.settings.settings.get_settings") as mock_settings,
            patch(
                "fleetmule_core.workers.dispatch.enqueue_clearinghouse_check",
                return_value="test-task-uuid-123",
            ),
        ):
            mock_ch_cfg = MagicMock()
            mock_ch_cfg.email = "test@test.com"
            mock_ch_cfg.password = "pass"
            mock_ch_cfg.totp_secret = "TOTP"
            mock_settings.return_value.fmcsa_clearinghouse = mock_ch_cfg

            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/run-clearinghouse-check",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 202
        data = resp.json()
        assert data["task_id"] == "test-task-uuid-123"
        assert data["status"] == "dispatched"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("employer", ["own", "other"])
    async def test_clearinghouse_check_files_only_under_the_candidates_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        employer: str,
    ):
        """The query runs on one platform login and selects the employer by
        USDOT, so another carrier's id filed it under that carrier."""
        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK100101")
        other = Client(name="Other Employer", usdot_number="CHK100102")
        await other.save(db)
        candidate = await _make_clearinghouse_candidate(db, c.id)
        employer_id = c.id if employer == "own" else other.id

        with (
            patch("src.settings.settings.get_settings") as mock_settings,
            patch(
                "fleetmule_core.workers.dispatch.enqueue_clearinghouse_check",
                return_value="test-task-uuid-456",
            ) as enqueue,
        ):
            mock_settings.return_value.fmcsa_clearinghouse = MagicMock(
                email="test@test.com", password="pass", totp_secret="TOTP"
            )
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/run-clearinghouse-check",
                json={"query_type": "full", "employer_id": employer_id},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        if employer == "own":
            assert resp.status_code == 202, resp.text
            assert "CHK100101" in repr(enqueue.call_args)
            assert "CHK100102" not in repr(enqueue.call_args)
        else:
            assert resp.status_code == 422, resp.text
            assert "Other Employer" not in resp.text
            enqueue.assert_not_called()

    # -----------------------------------------------------------------------
    # A2. A full query still open at FMCSA (B3-01)
    #
    # Production 2026-10: the 7-day sweep marked full queries still waiting on
    # the driver as error + pending. They could not be cancelled, and a re-run
    # filed a second query at FMCSA beside the first.
    # -----------------------------------------------------------------------

    @staticmethod
    def _configured_clearinghouse():
        from contextlib import ExitStack
        from unittest.mock import MagicMock

        stack = ExitStack()
        mock_settings = stack.enter_context(patch("src.settings.settings.get_settings"))
        ch_cfg = MagicMock(email="t@t.com", password="pass", totp_secret="TOTP")
        mock_settings.return_value.fmcsa_clearinghouse = ch_cfg
        return stack

    async def _open_full_query(self, db, client_id, *, status):
        from fleetmule_core.models.driver import (
            ClearinghouseQueryType,
            ClearinghouseResult,
            ClearinghouseStatus,
            ClearinghouseSubmissionStatus,
        )

        candidate = await _make_clearinghouse_candidate(db, client_id)
        candidate.clearinghouse_query_type = ClearinghouseQueryType.full
        candidate.clearinghouse_submission_status = ClearinghouseSubmissionStatus(
            status
        )
        candidate.clearinghouse_status = ClearinghouseStatus(status)
        candidate.clearinghouse_result = ClearinghouseResult.pending
        candidate.clearinghouse_query_id = "q-still-open"
        await candidate.save(db)
        return candidate

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", ["consent_requested", "error"])
    async def test_full_query_refused_while_one_is_open_at_fmcsa(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        status: str,
    ):
        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK100101")
        candidate = await self._open_full_query(db, c.id, status=status)

        with (
            self._configured_clearinghouse(),
            patch(
                "fleetmule_core.workers.dispatch.enqueue_clearinghouse_check",
                return_value="should-not-run",
            ) as mock_enqueue,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/run-clearinghouse-check",
                json={"query_type": "full"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 409
        assert "still open at FMCSA" in resp.json()["detail"]
        mock_enqueue.assert_not_called()

    @pytest.mark.asyncio
    async def test_retry_refused_for_a_query_we_stopped_tracking(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK100102")
        candidate = await self._open_full_query(db, c.id, status="error")

        with (
            self._configured_clearinghouse(),
            patch(
                "fleetmule_core.workers.dispatch.enqueue_clearinghouse_check",
                return_value="should-not-run",
            ) as mock_enqueue,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/clearinghouse-retry",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 409
        assert "still open at FMCSA" in resp.json()["detail"]
        mock_enqueue.assert_not_called()

    @pytest.mark.asyncio
    async def test_cancel_reaches_fmcsa_for_a_query_we_stopped_tracking(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK100103")
        candidate = await self._open_full_query(db, c.id, status="error")

        with patch(
            "fleetmule_core.workers.dispatch.enqueue_clearinghouse_cancel",
            return_value="cancel-task",
        ) as mock_cancel:
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/clearinghouse-cancel",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        assert resp.json()["portal_cancel_pending"] is True
        assert mock_cancel.call_args.kwargs["query_id"] == "q-still-open"

        detail = await client.get(
            f"/api/v1/carriers/{c.id}/candidates/{candidate.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert detail.json()["clearinghouse_status"] == "cancelling"

    @pytest.mark.asyncio
    async def test_candidate_read_carries_the_stored_reason(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """B3-02: the reason was stored but never serialised, so every error
        banner fell back to generic driver-data advice."""
        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK100104")
        candidate = await _make_clearinghouse_candidate(db, c.id)
        candidate.clearinghouse_error_message = "No remaining query tokens."
        await candidate.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/candidates/{candidate.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        assert resp.json()["clearinghouse_error_message"] == (
            "No remaining query tokens."
        )

        # The drivers read is the same schema family — 8379 was reported on both.
        driver_resp = await client.get(
            f"/api/v1/carriers/{c.id}/drivers/{candidate.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert driver_resp.status_code == 200
        assert driver_resp.json()["clearinghouse_error_message"] == (
            "No remaining query tokens."
        )

    # -----------------------------------------------------------------------
    # B. GET /{candidate_id}/run-clearinghouse-check/{task_id}/status
    # -----------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_clearinghouse_check_status_unauthenticated(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """No auth token results in 401."""
        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK100006")
        candidate = await _make_clearinghouse_candidate(db, c.id)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/run-clearinghouse-check/some-task-id/status",
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_clearinghouse_check_status_pending(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PENDING Celery task state maps to status='pending' in a 200 response."""
        from unittest.mock import MagicMock

        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK100007")
        candidate = await _make_clearinghouse_candidate(db, c.id)
        task_id = "pending-task-uuid-456"

        with patch("celery.result.AsyncResult") as mock_async_result:
            mock_result = MagicMock()
            mock_result.state = "PENDING"
            mock_async_result.return_value = mock_result

            resp = await client.get(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/run-clearinghouse-check/{task_id}/status",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["task_id"] == task_id
        assert data["status"] == "pending"

    @pytest.mark.asyncio
    async def test_clearinghouse_check_cross_tenant_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A candidate from Client A cannot be accessed by a user of Client B."""
        # Create Client A with a candidate
        client_a = await _make_clearinghouse_client(db, admin_user, usdot="CHK200001")
        candidate = await _make_clearinghouse_candidate(db, client_a.id)

        # Create Client B (admin_user has membership in A but we use a non-existent client ID)
        fake_client_id = 999999

        resp = await client.post(
            f"/api/v1/carriers/{fake_client_id}/candidates/{candidate.id}/run-clearinghouse-check",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        # ClientDep returns 404 for clients the user doesn't have access to
        assert resp.status_code in (403, 404)

    @pytest.mark.asyncio
    async def test_clearinghouse_check_no_client_membership_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        """A user without client membership cannot dispatch a clearinghouse check."""
        # admin_user creates the client (has membership)
        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK200002")
        candidate = await _make_clearinghouse_candidate(db, c.id)

        # test_user has NO membership to this client
        resp = await client.post(
            f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/run-clearinghouse-check",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_clearinghouse_check_status_failure(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """FAILURE Celery task state maps to status='failed' with a sanitized
        error detail — the raw exception text (which can contain Playwright
        internals, selectors, or portal URLs) must never reach the API
        response verbatim."""
        from unittest.mock import MagicMock

        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK200003")
        candidate = await _make_clearinghouse_candidate(db, c.id)
        task_id = "failed-task-uuid-789"

        with patch("celery.result.AsyncResult") as mock_async_result:
            mock_result = MagicMock()
            mock_result.state = "FAILURE"
            mock_result.result = Exception(
                "Locator.select_option: Timeout 30000ms exceeded.\n"
                'Call log:\n  - waiting for locator("#EmployerId")'
            )
            mock_async_result.return_value = mock_result

            resp = await client.get(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/run-clearinghouse-check/{task_id}/status",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["task_id"] == task_id
        assert data["status"] == "failed"
        assert data["error"] is not None
        assert "Locator" not in data["error"]
        assert "Call log" not in data["error"]
        assert "#EmployerId" not in data["error"]
        assert data["error"] == (
            "The automated check could not complete due to a technical "
            "issue with the Clearinghouse portal. Please retry or run the "
            "query manually."
        )

    @pytest.mark.asyncio
    async def test_clearinghouse_check_status_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """SUCCESS Celery task state maps to status='completed'."""
        from unittest.mock import MagicMock

        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK200004")
        candidate = await _make_clearinghouse_candidate(db, c.id)
        task_id = "success-task-uuid-101"

        with patch("celery.result.AsyncResult") as mock_async_result:
            mock_result = MagicMock()
            mock_result.state = "SUCCESS"
            mock_async_result.return_value = mock_result

            resp = await client.get(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/run-clearinghouse-check/{task_id}/status",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["task_id"] == task_id
        assert data["status"] == "completed"

    # -----------------------------------------------------------------------
    # C. POST /{candidate_id}/clearinghouse-retry
    # -----------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_clearinghouse_retry_not_retryable(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """409 when driver is not in a retryable state (e.g. never checked)."""
        from unittest.mock import MagicMock

        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK300001")
        candidate = await _make_clearinghouse_candidate(db, c.id)

        # Configure credentials so the 503 config guard passes and we reach the
        # retryable-state check (which raises 409 from core).
        with patch("src.settings.settings.get_settings") as mock_settings:
            mock_ch_cfg = MagicMock()
            mock_ch_cfg.email = "test@test.com"
            mock_ch_cfg.password = "pass"
            mock_ch_cfg.totp_secret = "TOTP"
            mock_settings.return_value.fmcsa_clearinghouse = mock_ch_cfg

            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/clearinghouse-retry",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 409
        assert "cannot be retried" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_clearinghouse_retry_missing_license(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """400 when driver has error status but missing required fields."""
        from fleetmule_core.models.driver import ClearinghouseSubmissionStatus

        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK300002")
        candidate = await _make_clearinghouse_candidate(
            db, c.id, license_number=None, license_state=None
        )
        candidate.clearinghouse_submission_status = ClearinghouseSubmissionStatus.error
        await candidate.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/clearinghouse-retry",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400
        assert "license" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_clearinghouse_retry_not_configured(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """503 when credentials are not configured."""
        from unittest.mock import MagicMock

        from fleetmule_core.models.driver import ClearinghouseSubmissionStatus

        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK300003")
        candidate = await _make_clearinghouse_candidate(db, c.id)
        candidate.clearinghouse_submission_status = ClearinghouseSubmissionStatus.error
        await candidate.save(db)

        with patch("src.settings.settings.get_settings") as mock_settings:
            mock_ch_cfg = MagicMock()
            mock_ch_cfg.email = ""
            mock_ch_cfg.password = ""
            mock_ch_cfg.totp_secret = ""
            mock_settings.return_value.fmcsa_clearinghouse = mock_ch_cfg

            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/clearinghouse-retry",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 503
        assert (
            "available for this account yet. Contact Fleetmule support."
            in (resp.json()["detail"])
        )

    @pytest.mark.asyncio
    async def test_clearinghouse_retry_error_status_dispatches(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Happy path: driver in error state gets a new check dispatched (202)."""
        from unittest.mock import MagicMock

        from fleetmule_core.models.driver import ClearinghouseSubmissionStatus

        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK300004")
        candidate = await _make_clearinghouse_candidate(db, c.id)
        candidate.clearinghouse_submission_status = ClearinghouseSubmissionStatus.error
        await candidate.save(db)

        with (
            patch("src.settings.settings.get_settings") as mock_settings,
            patch(
                "fleetmule_core.workers.dispatch.enqueue_clearinghouse_check",
                return_value="retry-task-uuid-001",
            ),
        ):
            mock_ch_cfg = MagicMock()
            mock_ch_cfg.email = "test@test.com"
            mock_ch_cfg.password = "pass"
            mock_ch_cfg.totp_secret = "TOTP"
            mock_settings.return_value.fmcsa_clearinghouse = mock_ch_cfg

            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/clearinghouse-retry",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 202
        data = resp.json()
        assert data["task_id"] == "retry-task-uuid-001"
        assert data["status"] == "dispatched"

    @pytest.mark.asyncio
    async def test_clearinghouse_retry_stale_dispatches(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Stale driver (dispatched > 7 days ago) can be retried."""
        from datetime import UTC, datetime, timedelta
        from unittest.mock import MagicMock

        from fleetmule_core.models.driver import (
            ClearinghouseStatus,
            ClearinghouseSubmissionStatus,
        )

        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK300005")
        candidate = await _make_clearinghouse_candidate(db, c.id)
        candidate.clearinghouse_submission_status = (
            ClearinghouseSubmissionStatus.dispatched
        )
        candidate.clearinghouse_status = ClearinghouseStatus.dispatched
        candidate.clearinghouse_queried_at = datetime.now(UTC) - timedelta(days=8)
        await candidate.save(db)

        with (
            patch("src.settings.settings.get_settings") as mock_settings,
            patch(
                "fleetmule_core.workers.dispatch.enqueue_clearinghouse_check",
                return_value="retry-stale-uuid-002",
            ),
        ):
            mock_ch_cfg = MagicMock()
            mock_ch_cfg.email = "test@test.com"
            mock_ch_cfg.password = "pass"
            mock_ch_cfg.totp_secret = "TOTP"
            mock_settings.return_value.fmcsa_clearinghouse = mock_ch_cfg

            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/clearinghouse-retry",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 202
        data = resp.json()
        assert data["task_id"] == "retry-stale-uuid-002"

    @pytest.mark.asyncio
    async def test_clearinghouse_retry_unauthenticated(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """No auth token results in 401."""
        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK300006")
        candidate = await _make_clearinghouse_candidate(db, c.id)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/clearinghouse-retry",
        )

        assert resp.status_code == 401

    # -----------------------------------------------------------------------
    # D. Consent checks — limited query requires clearinghouse_consent
    # -----------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_clearinghouse_limited_query_without_consent_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Limited query without clearinghouse_consent on the application returns 400."""
        from unittest.mock import MagicMock

        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK400001")
        candidate = await _make_clearinghouse_candidate(db, c.id, with_consent=False)

        with patch("src.settings.settings.get_settings") as mock_settings:
            mock_ch_cfg = MagicMock()
            mock_ch_cfg.email = "test@test.com"
            mock_ch_cfg.password = "pass"
            mock_ch_cfg.totp_secret = "TOTP"
            mock_settings.return_value.fmcsa_clearinghouse = mock_ch_cfg

            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/run-clearinghouse-check",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"query_type": "limited"},
            )

        assert resp.status_code == 400
        assert "consent" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_clearinghouse_full_query_without_consent_proceeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Full query does NOT require clearinghouse_consent — should not 400 for consent."""
        from unittest.mock import MagicMock

        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK400002")
        candidate = await _make_clearinghouse_candidate(db, c.id, with_consent=False)

        with (
            patch("src.settings.settings.get_settings") as mock_settings,
            patch(
                "fleetmule_core.workers.dispatch.enqueue_clearinghouse_check",
                return_value="full-task-no-consent-001",
            ),
        ):
            mock_ch_cfg = MagicMock()
            mock_ch_cfg.email = "test@test.com"
            mock_ch_cfg.password = "pass"
            mock_ch_cfg.totp_secret = "TOTP"
            mock_settings.return_value.fmcsa_clearinghouse = mock_ch_cfg

            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/run-clearinghouse-check",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"query_type": "full"},
            )

        # Full query should proceed without consent — expect 202 (dispatched)
        assert resp.status_code == 202

    @pytest.mark.asyncio
    async def test_clearinghouse_retry_limited_without_consent_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Retry of a limited query without clearinghouse_consent returns 400."""
        from unittest.mock import MagicMock

        from fleetmule_core.models.driver import ClearinghouseSubmissionStatus

        c = await _make_clearinghouse_client(db, admin_user, usdot="CHK400003")
        candidate = await _make_clearinghouse_candidate(db, c.id, with_consent=False)
        candidate.clearinghouse_limited_submission_status = (
            ClearinghouseSubmissionStatus.error
        )
        await candidate.save(db)

        with patch("src.settings.settings.get_settings") as mock_settings:
            mock_ch_cfg = MagicMock()
            mock_ch_cfg.email = "test@test.com"
            mock_ch_cfg.password = "pass"
            mock_ch_cfg.totp_secret = "TOTP"
            mock_settings.return_value.fmcsa_clearinghouse = mock_ch_cfg

            resp = await client.post(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/clearinghouse-retry",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"query_type": "limited"},
            )

        assert resp.status_code == 400
        assert "consent" in resp.json()["detail"].lower()


# ---------------------------------------------------------------------------
# GET /{candidate_id}/application — SSN last-four exposure
# ---------------------------------------------------------------------------

# A stable Fernet key used only in tests (generated via Fernet.generate_key())
_TEST_FERNET_KEY = "jwZvdSmfg9-EEDJYfwUqRYddSYVGZmo7hxm7ms-1cJg="


class TestGetCandidateApplicationSsnLastFour:
    """Test GET /api/v1/carriers/{client_id}/candidates/{candidate_id}/application
    SSN masking behaviour: only the last 4 digits are exposed."""

    @pytest.mark.asyncio
    async def test_get_application_returns_ssn_last_four_not_raw_ssn(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Response contains ssn_last_four='6789' and no raw 'ssn' key."""
        from fleetmule_core.db.encryption import EncryptionService

        enc_service = EncryptionService(_TEST_FERNET_KEY)

        c = await _make_client_with_membership_app(db, admin_user, usdot="SSN100001")
        driver, app = await _make_candidate_with_application(db, c.id)

        # Encrypt and store the SSN using the test key
        app.ssn_encrypted = enc_service.encrypt("123-45-6789")
        await app.save(db)

        import fleetmule_core.db.encryption as _enc_mod

        _enc_mod._encryption_service = enc_service
        try:
            resp = await client.get(
                f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application",
                headers={"Authorization": f"Bearer {admin_token}"},
            )
        finally:
            _enc_mod._encryption_service = None

        assert resp.status_code == 200
        data = resp.json()
        assert data["ssn_last_four"] == "6789"
        assert "ssn" not in data

    @pytest.mark.asyncio
    async def test_get_application_ssn_last_four_is_none_when_no_ssn(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When no SSN is stored, ssn_last_four is null and 'ssn' is absent."""
        c = await _make_client_with_membership_app(db, admin_user, usdot="SSN100002")
        driver, app = await _make_candidate_with_application(db, c.id)
        # Ensure no SSN is set
        assert app.ssn_encrypted is None

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["ssn_last_four"] is None
        assert "ssn" not in data


# ---------------------------------------------------------------------------
# Driver portal progress before submission (ENG-924)
# ---------------------------------------------------------------------------

_PORTAL_PROGRESS = {
    "progress": 62,
    "fields": {"first_name": True, "ssn": True, "has_felony": False},
    "employment_history": False,
    "address_history": True,
    "started_at": "2026-10-01T12:00:00+00:00",
    "updated_at": "2026-10-02T08:30:00+00:00",
}


class TestCandidateApplicationPortalProgress:
    """GET/PATCH .../candidates/{candidate_id}/application carry the portal's
    filled/not-filled snapshot while the driver has not applied."""

    @pytest.mark.asyncio
    async def test_get_returns_the_snapshot_in_this_apis_field_names(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_membership_app(db, admin_user, usdot="PRT100001")
        driver, _app = await _make_candidate_with_application(db, c.id)
        driver.portal_progress = _PORTAL_PROGRESS
        await driver.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        progress = resp.json()["portal_progress"]
        assert progress["progress"] == 62
        assert progress["fields"] == {
            "first_name": True,
            "ssn_last_four": True,
            "has_felony": False,
        }
        assert progress["employment_history"] is False
        assert progress["address_history"] is True
        assert progress["started_at"].startswith("2026-10-01")

    @pytest.mark.asyncio
    async def test_get_returns_null_for_a_candidate_never_on_the_portal(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        c = await _make_client_with_membership_app(db, admin_user, usdot="PRT100002")
        driver, _app = await _make_candidate_with_application(db, c.id)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        assert resp.json()["portal_progress"] is None

    @pytest.mark.asyncio
    async def test_an_edit_keeps_the_portal_progress_and_its_number(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A recruiter's edit does not knock the driver's progress back to
        what the carrier's own, mostly empty, copy scores."""
        c = await _make_client_with_membership_app(db, admin_user, usdot="PRT100003")
        driver, _app = await _make_candidate_with_application(db, c.id)
        driver.portal_progress = _PORTAL_PROGRESS
        driver.application_progress = 62
        await driver.save(db)

        resp = await client.patch(
            f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"phone": "5551234567"},
        )

        assert resp.status_code == 200
        assert resp.json()["portal_progress"]["progress"] == 62
        await db.refresh(driver)
        assert driver.application_progress == 62


# ---------------------------------------------------------------------------
# Recruiter assignment + filtering
# ---------------------------------------------------------------------------


async def _make_member_user(
    db: AsyncSession,
    actor: User,
    carrier: Client,
    email: str,
    *,
    first_name: str = "Member",
    last_name: str = "User",
    role: str = "recruiter",
) -> User:
    """Create a user, give them carrier membership, and assign a carrier role."""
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


class TestCandidateRecruiterAssignment:
    """POST/PATCH validate recruiter_user_id and denormalize the name."""

    @pytest.mark.asyncio
    async def test_create_with_recruiter_user_id_denormalizes_name(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client_with_membership(db, admin_user, usdot="REC10001")
        recruiter = await _make_member_user(
            db,
            admin_user,
            carrier,
            "recr1@example.com",
            first_name="Sarah",
            last_name="Johnson",
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "Cand",
                "last_name": "One",
                "email": "cand.one@example.com",
                "recruiter_user_id": recruiter.id,
            },
        )

        assert resp.status_code == 201, resp.text
        data = resp.json()
        assert data["recruiter_user_id"] == recruiter.id
        assert data["recruiter_assigned"] == "Sarah Johnson"

    @pytest.mark.asyncio
    async def test_create_with_non_member_recruiter_returns_400(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client_with_membership(db, admin_user, usdot="REC10002")

        # Outsider: a user with no membership on this carrier.
        outsider = User(
            email="outsider@example.com",
            first_name="Out",
            last_name="Sider",
            hashed_password=get_password_hash("password123"),
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await outsider.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "Cand",
                "last_name": "Two",
                "email": "cand.two@example.com",
                "recruiter_user_id": outsider.id,
            },
        )

        assert resp.status_code == 400
        assert "recruiter_user_id" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_create_without_an_email_or_a_phone_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Same rule as ``POST /drivers``: with neither, nobody could send the
        person an application. Holds at either core pin."""
        carrier = await _make_client_with_membership(db, admin_user, usdot="REC10003")

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "Cand", "last_name": "NoEmail"},
        )

        assert resp.status_code == 422
        assert any(
            e["loc"][-1] == "email" or "email address or phone number" in e["msg"]
            for e in resp.json()["detail"]
        )

    @requires_eng907_core
    @pytest.mark.asyncio
    async def test_create_with_only_a_phone(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """ENG-907: Molly refused a candidate the recruiter had only a number
        for, and the lead could not be added at all."""
        carrier = await _make_client_with_membership(db, admin_user, usdot="REC10004")

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "Jane", "last_name": "Doe", "phone": "3125550188"},
        )

        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["phone"] == "3125550188"
        assert body.get("email") is None
        assert body["status"] == "lead"

    @pytest.mark.asyncio
    async def test_update_clears_recruiter_when_set_to_null(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client_with_membership(db, admin_user, usdot="REC10003")
        recruiter = await _make_member_user(
            db,
            admin_user,
            carrier,
            "recr3@example.com",
            first_name="Alex",
            last_name="Smith",
        )
        candidate = Driver(
            client_id=carrier.id,
            first_name="Cand",
            last_name="Three",
            status=DriverStatus.lead,
            recruiter_user_id=recruiter.id,
            recruiter_assigned="Alex Smith",
        )
        await candidate.save(db)

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"recruiter_user_id": None},
        )

        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["recruiter_user_id"] is None
        assert data["recruiter_assigned"] is None

    @pytest.mark.asyncio
    async def test_update_without_recruiter_field_preserves_existing(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Partial PATCH that omits recruiter_user_id leaves both fields alone —
        protects legacy free-text recruiter_assigned values from being wiped
        out when the user edits something else on the candidate."""
        carrier = await _make_client_with_membership(db, admin_user, usdot="REC10004")
        candidate = Driver(
            client_id=carrier.id,
            first_name="Cand",
            last_name="Four",
            status=DriverStatus.lead,
            recruiter_assigned="Legacy Free-Text Name",
        )
        await candidate.save(db)

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"notes": "edited"},
        )

        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["recruiter_assigned"] == "Legacy Free-Text Name"
        assert data["recruiter_user_id"] is None


class TestCandidateRecruiterFilter:
    """GET /candidates supports recruiter_user_id filter."""

    @pytest.mark.asyncio
    async def test_list_filters_by_recruiter_user_id(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client_with_membership(db, admin_user, usdot="REC20001")
        recruiter_a = await _make_member_user(
            db, admin_user, carrier, "rA@example.com", first_name="Rec", last_name="A"
        )
        recruiter_b = await _make_member_user(
            db, admin_user, carrier, "rB@example.com", first_name="Rec", last_name="B"
        )

        for name, rid in [
            ("Alpha", recruiter_a.id),
            ("Beta", recruiter_a.id),
            ("Gamma", recruiter_b.id),
            ("Delta", None),
        ]:
            d = Driver(
                client_id=carrier.id,
                first_name=name,
                last_name="Test",
                status=DriverStatus.lead,
                recruiter_user_id=rid,
            )
            await d.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/?recruiter_user_id={recruiter_a.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        items = resp.json()["items"]
        names = sorted(c["first_name"] for c in items)
        assert names == ["Alpha", "Beta"]


# ---------------------------------------------------------------------------
# Auto-advance engine (unit-style integration tests on hiring_service directly)
# ---------------------------------------------------------------------------


async def _make_carrier_with_settings(
    db: AsyncSession,
    *,
    usdot: str,
    settings: dict | None = None,
) -> "Client":
    """Create a minimal carrier with optional settings dict."""
    from fleetmule_core.models.carrier import Carrier as Client

    carrier = Client(
        name="Auto Advance Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
        settings=settings or {},
    )
    await carrier.save(db)
    return carrier


class TestMaybeAutoAdvance:
    """Direct unit tests for hiring_service.maybe_auto_advance."""

    @pytest.mark.asyncio
    async def test_auto_advance_fires_on_step_completion_and_moves_stage(
        self,
        db: AsyncSession,
    ):
        """maybe_auto_advance advances the stage when a step completes."""
        from fleetmule_core.services import hiring_service

        carrier = await _make_carrier_with_settings(
            db,
            usdot="AA100001",
            settings={
                "hiring_pipeline": {
                    "steps": [
                        {"id": "drug_test", "enabled": True, "position": 0},
                    ],
                    "enforce_order": False,
                    "auto_advance": {"enabled": True},
                }
            },
        )
        candidate = Driver(
            client_id=carrier.id,
            first_name="Auto",
            last_name="Test",
            status=DriverStatus.offer,
        )
        await candidate.save(db)
        # Satisfy the drug_test step so enforce_order doesn't block
        candidate.drug_test_status = "passed"
        await candidate.save(db)

        result = await hiring_service.maybe_auto_advance(
            db, candidate=candidate, trigger_step="drug_test"
        )

        assert result == DriverStatus.onboarding
        await db.refresh(candidate)
        assert candidate.status == DriverStatus.onboarding

    @pytest.mark.asyncio
    async def test_auto_advance_writes_activity_with_auto_metadata(
        self,
        db: AsyncSession,
    ):
        """After auto-advance, a CandidateActivity with metadata.auto==True exists."""
        from fleetmule_core.models.candidate import CandidateActivity
        from fleetmule_core.services import hiring_service
        from sqlmodel import select

        carrier = await _make_carrier_with_settings(
            db,
            usdot="AA100002",
            settings={
                "hiring_pipeline": {
                    "steps": [
                        {"id": "drug_test", "enabled": True, "position": 0},
                    ],
                    "enforce_order": False,
                    "auto_advance": {"enabled": True},
                }
            },
        )
        candidate = Driver(
            client_id=carrier.id,
            first_name="Meta",
            last_name="Test",
            status=DriverStatus.offer,
        )
        await candidate.save(db)
        candidate.drug_test_status = "passed"
        await candidate.save(db)

        await hiring_service.maybe_auto_advance(
            db, candidate=candidate, trigger_step="drug_test"
        )

        stmt = (
            select(CandidateActivity)
            .where(CandidateActivity.driver_id == candidate.id)
            .where(CandidateActivity.type == "stage_change")
        )
        result = await db.exec(stmt)
        activities = list(result.all())
        assert activities, "Expected at least one stage_change activity"
        auto_activities = [
            a for a in activities if a.metadata_ and a.metadata_.get("auto") is True
        ]
        assert auto_activities, (
            "Expected a stage_change activity with metadata.auto==True"
        )
        assert auto_activities[0].metadata_["trigger_step"] == "drug_test"
        # HIGH 4: auto-advance must NOT be attributed to a random super_admin;
        # actor_id must be None (system action).
        assert auto_activities[0].actor_id is None, (
            "Auto-advance stage-change activity must have actor_id=None (system action), "
            f"got: {auto_activities[0].actor_id!r}"
        )

    @pytest.mark.asyncio
    async def test_auto_advance_disabled_returns_none(
        self,
        db: AsyncSession,
    ):
        """maybe_auto_advance returns None when auto_advance.enabled is False."""
        from fleetmule_core.services import hiring_service

        carrier = await _make_carrier_with_settings(
            db,
            usdot="AA100003",
            settings={
                "hiring_pipeline": {
                    "steps": [
                        {"id": "drug_test", "enabled": True, "position": 0},
                    ],
                    "enforce_order": False,
                    "auto_advance": {"enabled": False},
                }
            },
        )
        candidate = Driver(
            client_id=carrier.id,
            first_name="Disabled",
            last_name="Test",
            status=DriverStatus.offer,
        )
        await candidate.save(db)
        candidate.drug_test_status = "passed"
        await candidate.save(db)

        old_stage = candidate.status
        result = await hiring_service.maybe_auto_advance(
            db, candidate=candidate, trigger_step="drug_test"
        )

        assert result is None
        await db.refresh(candidate)
        assert candidate.status == old_stage

    @pytest.mark.asyncio
    async def test_auto_advance_default_on_when_config_absent(
        self,
        db: AsyncSession,
    ):
        """When no auto_advance block is configured, the default is enabled (True)."""
        from fleetmule_core.services import hiring_service

        carrier = await _make_carrier_with_settings(
            db,
            usdot="AA100004",
            settings={
                "hiring_pipeline": {
                    "steps": [
                        {"id": "drug_test", "enabled": True, "position": 0},
                    ],
                    "enforce_order": False,
                    # No auto_advance key — defaults to enabled
                }
            },
        )
        candidate = Driver(
            client_id=carrier.id,
            first_name="DefaultOn",
            last_name="Test",
            status=DriverStatus.offer,
        )
        await candidate.save(db)
        candidate.drug_test_status = "passed"
        await candidate.save(db)

        result = await hiring_service.maybe_auto_advance(
            db, candidate=candidate, trigger_step="drug_test"
        )

        # Should advance to onboarding by default rule
        assert result == DriverStatus.onboarding

    @pytest.mark.asyncio
    async def test_auto_advance_blocked_when_active_stage(
        self,
        db: AsyncSession,
    ):
        """maybe_auto_advance is a no-op when candidate is already active."""
        from fleetmule_core.services import hiring_service

        carrier = await _make_carrier_with_settings(
            db,
            usdot="AA100005",
            settings={
                "hiring_pipeline": {
                    "steps": [
                        {"id": "drug_test", "enabled": True, "position": 0},
                    ],
                    "enforce_order": False,
                    "auto_advance": {"enabled": True},
                }
            },
        )
        candidate = Driver(
            client_id=carrier.id,
            first_name="Already",
            last_name="Active",
            status=DriverStatus.active,
        )
        await candidate.save(db)
        candidate.drug_test_status = "passed"
        await candidate.save(db)

        result = await hiring_service.maybe_auto_advance(
            db, candidate=candidate, trigger_step="drug_test"
        )

        assert result is None
        await db.refresh(candidate)
        assert candidate.status == DriverStatus.active

    @pytest.mark.asyncio
    async def test_auto_advance_blocked_by_enforce_order(
        self,
        db: AsyncSession,
    ):
        """When enforce_order=True, an incomplete PRIOR step blocks; a later incomplete step does NOT.

        Pipeline: mvr (pos 0) → drug_test (pos 1) → background (pos 2).
        Trigger step: drug_test (pos 1).
        mvr (pos 0, prior) is NOT complete → blocked.
        background (pos 2, later) is also NOT complete → must NOT block.
        """
        from fleetmule_core.services import hiring_service

        carrier = await _make_carrier_with_settings(
            db,
            usdot="AA100006",
            settings={
                "hiring_pipeline": {
                    "steps": [
                        {"id": "mvr", "enabled": True, "position": 0},
                        {"id": "drug_test", "enabled": True, "position": 1},
                        {"id": "background", "enabled": True, "position": 2},
                    ],
                    "enforce_order": True,
                    "auto_advance": {"enabled": True},
                }
            },
        )
        candidate = Driver(
            client_id=carrier.id,
            first_name="Blocked",
            last_name="ByOrder",
            status=DriverStatus.screening,
        )
        await candidate.save(db)
        # drug_test (trigger, pos 1) is complete; mvr (pos 0, prior) is NOT;
        # background (pos 2, later) is also NOT complete.
        candidate.drug_test_status = "passed"
        await candidate.save(db)

        result = await hiring_service.maybe_auto_advance(
            db, candidate=candidate, trigger_step="drug_test"
        )

        # Should be blocked because mvr (prior step) is incomplete
        assert result is None
        await db.refresh(candidate)
        assert candidate.status == DriverStatus.screening

    @pytest.mark.asyncio
    async def test_auto_advance_fires_when_only_prior_steps_complete_later_incomplete(
        self,
        db: AsyncSession,
    ):
        """Enforce-order only checks PRIOR steps: later incomplete steps do NOT block.

        Pipeline: mvr (pos 0) → drug_test (pos 1) → background (pos 2).
        Trigger step: drug_test (pos 1).
        mvr (pos 0, prior) IS complete; background (pos 2, later) is NOT.
        Auto-advance should FIRE because only prior steps must be complete.
        """
        from fleetmule_core.services import hiring_service

        carrier = await _make_carrier_with_settings(
            db,
            usdot="AA100006B",
            settings={
                "hiring_pipeline": {
                    "steps": [
                        {"id": "mvr", "enabled": True, "position": 0},
                        {"id": "drug_test", "enabled": True, "position": 1},
                        {"id": "background", "enabled": True, "position": 2},
                    ],
                    "enforce_order": True,
                    "auto_advance": {"enabled": True},
                }
            },
        )
        candidate = Driver(
            client_id=carrier.id,
            first_name="PriorOnly",
            last_name="Complete",
            status=DriverStatus.screening,
        )
        await candidate.save(db)
        # mvr (pos 0, prior) complete; drug_test (trigger) complete;
        # background (pos 2, later) NOT complete — must not block.
        candidate.mvr_status = "clear"
        candidate.drug_test_status = "passed"
        await candidate.save(db)

        result = await hiring_service.maybe_auto_advance(
            db, candidate=candidate, trigger_step="drug_test"
        )

        # Should advance because only prior steps (mvr) are checked and mvr is complete
        assert result == DriverStatus.onboarding

    @pytest.mark.asyncio
    async def test_auto_advance_passes_with_enforce_order_all_prior_complete(
        self,
        db: AsyncSession,
    ):
        """When enforce_order=True and all prior steps complete, auto-advance fires."""
        from fleetmule_core.services import hiring_service

        carrier = await _make_carrier_with_settings(
            db,
            usdot="AA100007",
            settings={
                "hiring_pipeline": {
                    "steps": [
                        {"id": "mvr", "enabled": True, "position": 0},
                        {"id": "drug_test", "enabled": True, "position": 1},
                    ],
                    "enforce_order": True,
                    "auto_advance": {"enabled": True},
                }
            },
        )
        candidate = Driver(
            client_id=carrier.id,
            first_name="AllPrior",
            last_name="Complete",
            status=DriverStatus.screening,
        )
        await candidate.save(db)
        # Both steps complete
        candidate.mvr_status = "clear"
        candidate.drug_test_status = "passed"
        await candidate.save(db)

        result = await hiring_service.maybe_auto_advance(
            db, candidate=candidate, trigger_step="drug_test"
        )

        assert result == DriverStatus.onboarding

    @pytest.mark.asyncio
    async def test_auto_advance_no_op_when_already_at_or_past_target(
        self,
        db: AsyncSession,
    ):
        """Auto-advance is a no-op when candidate is already at or past the target stage."""
        from fleetmule_core.services import hiring_service

        carrier = await _make_carrier_with_settings(
            db,
            usdot="AA100008",
            settings={
                "hiring_pipeline": {
                    "steps": [
                        {"id": "drug_test", "enabled": True, "position": 0},
                    ],
                    "enforce_order": False,
                    "auto_advance": {"enabled": True},
                }
            },
        )
        # Candidate is already in onboarding (target for drug_test)
        candidate = Driver(
            client_id=carrier.id,
            first_name="Already",
            last_name="There",
            status=DriverStatus.onboarding,
        )
        await candidate.save(db)
        candidate.drug_test_status = "passed"
        await candidate.save(db)

        result = await hiring_service.maybe_auto_advance(
            db, candidate=candidate, trigger_step="drug_test"
        )

        assert result is None
        await db.refresh(candidate)
        assert candidate.status == DriverStatus.onboarding

    @pytest.mark.asyncio
    async def test_auto_advance_uses_custom_rules(
        self,
        db: AsyncSession,
    ):
        """Custom rules in auto_advance.rules override the default map."""
        from fleetmule_core.services import hiring_service

        carrier = await _make_carrier_with_settings(
            db,
            usdot="AA100009",
            settings={
                "hiring_pipeline": {
                    "steps": [
                        {"id": "drug_test", "enabled": True, "position": 0},
                    ],
                    "enforce_order": False,
                    "auto_advance": {
                        "enabled": True,
                        "rules": {
                            "drug_test": "active"
                        },  # override default onboarding->active
                    },
                }
            },
        )
        candidate = Driver(
            client_id=carrier.id,
            first_name="Custom",
            last_name="Rules",
            status=DriverStatus.onboarding,
        )
        await candidate.save(db)
        candidate.drug_test_status = "passed"
        await candidate.save(db)

        result = await hiring_service.maybe_auto_advance(
            db, candidate=candidate, trigger_step="drug_test"
        )

        assert result == DriverStatus.active


# ---------------------------------------------------------------------------
# PUT /{candidate_id}/orientation/result — structured form + PDF generation
# ---------------------------------------------------------------------------


class TestRecordOrientationResultFormPdf:
    """Test PUT /api/v1/carriers/{client_id}/candidates/{candidate_id}/orientation/result"""

    @pytest.mark.asyncio
    async def test_record_orientation_result_without_form_data_skips_pdf(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Plain result + notes (no structured form fields) must not generate a PDF
        or attach any document — stays backward-compatible with the old flow."""
        c = await _make_client_with_membership(db, admin_user, usdot="OR100001")
        candidate = await _make_candidate(
            db, c.id, first_name="Nofrom", last_name="Data"
        )

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service",
            return_value=mock_s3,
        ):
            resp = await client.put(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/orientation/result",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"result": "completed", "notes": "All good"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["orientation_status"] == "completed"
        assert (data.get("orientation_notes") or {}).get("form") is None

        mock_s3.upload_file.assert_not_called()

        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == candidate.id,
                EntityDocument.document_type == "Orientation Summary",
            )
        )
        assert result.one_or_none() is None

    @pytest.mark.asyncio
    async def test_record_orientation_result_with_form_data_generates_pdf(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Structured orientation form fields trigger PDF generation and attach
        an ``Orientation Summary`` document, and the raw form is stored on
        ``orientation_notes['form']``."""
        c = await _make_client_with_membership(db, admin_user, usdot="OR100002")
        candidate = await _make_candidate(
            db, c.id, first_name="Form", last_name="Filled"
        )
        candidate.license_number = "DL999999"
        candidate.license_state = "TX"
        await candidate.save(db)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        body = {
            "result": "completed",
            "notes": "Went well",
            "instructor_name": "Jane Instructor",
            "location": "HQ Terminal",
            "duration_hours": 4.5,
            "years_of_experience": 3.0,
            "topics_covered": [
                {"topic": "Hours of Service", "covered": True, "notes": None},
            ],
            "skill_ratings": [
                {"category": "Backing", "rating": 4, "notes": None},
            ],
            "risk_classification": "low",
            "instructor_signature": "Jane Instructor",
            "instructor_signature_date": "07/31/2026",
        }

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service",
            return_value=mock_s3,
        ):
            resp = await client.put(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/orientation/result",
                headers={"Authorization": f"Bearer {admin_token}"},
                json=body,
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["orientation_status"] == "completed"
        form = (data.get("orientation_notes") or {}).get("form")
        assert form is not None
        assert form["instructor_name"] == "Jane Instructor"
        assert form["topics_covered"][0]["topic"] == "Hours of Service"

        mock_s3.upload_file.assert_called_once()
        pdf_bytes = mock_s3.upload_file.call_args[0][0]
        assert pdf_bytes.startswith(b"%PDF")

        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == candidate.id,
                EntityDocument.document_type == "Orientation Summary",
            )
        )
        doc = result.one_or_none()
        assert doc is not None
        assert doc.document_type == "Orientation Summary"


# ---------------------------------------------------------------------------
# PUT /{candidate_id}/road-test/result — structured form + PDF generation
# ---------------------------------------------------------------------------


class TestRecordRoadTestResultFormPdf:
    """Test PUT /api/v1/carriers/{client_id}/candidates/{candidate_id}/road-test/result"""

    @pytest.mark.asyncio
    async def test_record_road_test_result_without_form_data_skips_pdf(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Plain result + notes (no structured form fields) must not generate a PDF
        or attach any document — stays backward-compatible with the old flow."""
        c = await _make_client_with_membership(db, admin_user, usdot="RT100001")
        candidate = await _make_candidate(
            db, c.id, first_name="Nofrom", last_name="Data"
        )

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service",
            return_value=mock_s3,
        ):
            resp = await client.put(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/road-test/result",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"result": "passed", "notes": "Smooth drive"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["road_test_status"] == "passed"
        assert (data.get("road_test_notes") or {}).get("form") is None

        mock_s3.upload_file.assert_not_called()

        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == candidate.id,
                EntityDocument.document_type == "Road Test Certificate",
            )
        )
        assert result.one_or_none() is None

    @pytest.mark.asyncio
    async def test_record_road_test_result_with_form_data_generates_pdf(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Structured road test form fields trigger PDF generation and attach a
        ``Road Test`` document, and the raw form is stored on
        ``road_test_notes['form']``."""
        c = await _make_client_with_membership(db, admin_user, usdot="RT100002")
        candidate = await _make_candidate(
            db, c.id, first_name="Form", last_name="Filled"
        )
        candidate.license_number = "DL888888"
        candidate.license_state = "TX"
        await candidate.save(db)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        body = {
            "result": "passed",
            "notes": "Great job",
            "examiner_name": "John Examiner",
            "vehicle_type": "Tractor",
            "trailer_type": "Dry Van",
            "unit_number": "UNIT-42",
            "pre_trip_inspection": [
                {"item": "Brakes", "result": "satisfactory", "notes": None},
            ],
            "on_road_skills": [
                {"item": "Lane changes", "result": "satisfactory", "notes": None},
            ],
            "driving_habits": [
                {"item": "Following distance", "result": "satisfactory", "notes": None},
            ],
            "remarks": "Solid performance overall",
            "examiner_signature": "John Examiner",
            "examiner_signature_date": "07/31/2026",
        }

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service",
            return_value=mock_s3,
        ):
            resp = await client.put(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/road-test/result",
                headers={"Authorization": f"Bearer {admin_token}"},
                json=body,
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["road_test_status"] == "passed"
        form = (data.get("road_test_notes") or {}).get("form")
        assert form is not None
        assert form["examiner_name"] == "John Examiner"
        assert form["pre_trip_inspection"][0]["item"] == "Brakes"

        mock_s3.upload_file.assert_called_once()
        pdf_bytes = mock_s3.upload_file.call_args[0][0]
        assert pdf_bytes.startswith(b"%PDF")

        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == candidate.id,
                EntityDocument.document_type == "Road Test Certificate",
            )
        )
        doc = result.one_or_none()
        assert doc is not None
        assert doc.document_type == "Road Test Certificate"

    @pytest.mark.asyncio
    async def test_record_road_test_result_falls_back_to_candidate_license(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When the form's own ``license_number`` is omitted, the PDF should fall
        back to the candidate's ``license_number`` attribute."""
        c = await _make_client_with_membership(db, admin_user, usdot="RT100003")
        candidate = await _make_candidate(
            db, c.id, first_name="Fallback", last_name="License"
        )
        candidate.license_number = "DL777777"
        await candidate.save(db)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service.generate_road_test_pdf",
            ) as mock_generate,
        ):
            mock_generate.return_value = b"%PDF-1.4 fake"
            resp = await client.put(
                f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/road-test/result",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"result": "passed", "examiner_name": "Someone"},
            )

        assert resp.status_code == 200
        mock_generate.assert_called_once()
        assert mock_generate.call_args.kwargs["license_number"] == "DL777777"


# ---------------------------------------------------------------------------
# GET /{candidate_id}/possible-duplicates
# ---------------------------------------------------------------------------


class TestCandidatePossibleDuplicates:
    """The candidates twin of the drivers route, behind hiring.view."""

    async def _make_candidate(
        self, db: AsyncSession, client_id: int, **overrides
    ) -> Driver:
        fields: dict = {
            "first_name": "Amir",
            "last_name": "Acosta",
            "email": "amir@example.com",
            "status": DriverStatus.onboarding,
        }
        fields.update(overrides)
        driver = Driver(client_id=client_id, **fields)
        await driver.save(db)
        return driver

    @pytest.mark.asyncio
    async def test_returns_the_other_live_record(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        c = await _make_client_with_membership_app(db, admin_user, usdot="PDC10001")
        candidate = await self._make_candidate(db, c.id)
        twin = await self._make_candidate(
            db, c.id, email="Amir@example.com", status=DriverStatus.active
        )

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/possible-duplicates",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert [d["id"] for d in data] == [twin.id]
        assert data[0]["match_reasons"] == ["email"]
        assert data[0]["status"] == "active"

    @pytest.mark.asyncio
    async def test_returns_empty_when_there_is_no_twin(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        c = await _make_client_with_membership_app(db, admin_user, usdot="PDC10002")
        candidate = await self._make_candidate(db, c.id, email="alone@example.com")

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/possible-duplicates",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        assert resp.json() == []

    @pytest.mark.asyncio
    async def test_requires_hiring_view_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier membership alone is not enough — the gate is hiring.view."""
        c = await _make_client_with_membership_app(db, admin_user, usdot="PDC10003")
        membership = UserClientMembership(
            user_id=test_user.id, client_id=c.id, access_scope="full"
        )
        await membership.save(db)
        candidate = await self._make_candidate(db, c.id)

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/possible-duplicates",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_other_carriers_candidate_is_not_reachable(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Scoping is the dependency's job; assert it holds for this route too."""
        mine = await _make_client_with_membership_app(db, admin_user, usdot="PDC10004")
        theirs = Client(name="Someone Else", usdot_number="PDC10005")
        await theirs.save(db)
        stranger = await self._make_candidate(db, theirs.id)

        resp = await client.get(
            f"/api/v1/carriers/{mine.id}/candidates/{stranger.id}/possible-duplicates",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 404


class TestCandidateRouteActsOnItsPathRecord:
    """A candidate route acts on the ``{candidate_id}`` in its path."""

    @pytest.mark.asyncio
    async def test_a_driver_id_query_does_not_redirect_the_route(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The dependency used to accept ``driver_id`` as well and preferred it
        to the path, so ``?driver_id=`` moved a candidate route onto another
        record in the same carrier."""
        c = await _make_client_with_membership_app(db, admin_user, usdot="CPR10001")
        addressed = await _make_candidate(db, c.id, first_name="Addressed")
        other = await _make_candidate(db, c.id, first_name="Other")

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/candidates/{addressed.id}",
            params={"driver_id": other.id},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["id"] == addressed.id

    @pytest.mark.asyncio
    async def test_an_unknown_candidate_is_named_as_a_candidate(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Candidate and driver routes share one lookup, which answered "Driver
        not found" on both — the wrong record for a model reading the detail."""
        c = await _make_client_with_membership_app(db, admin_user, usdot="CPR10002")

        resp = await client.get(
            f"/api/v1/carriers/{c.id}/candidates/999999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 404
        assert resp.json()["detail"] == "Candidate not found"


class TestDrugTestNotesAreIntegrationState:
    """The drug-test routes act on vendor ids read from drug_test_notes, on
    platform-wide vendor logins, so a PATCH must not be able to write it."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("route", ["candidates", "drivers"])
    async def test_patch_refuses_drug_test_notes_and_keeps_the_stored_ones(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        route: str,
    ):
        c = await _make_clearinghouse_client(db, admin_user, usdot=f"DTN{route[:4]}")
        stored = {"provider": "quest", "quest_order_id": "Q-OWN-1"}
        person = Driver(
            client_id=c.id,
            first_name="Notes",
            last_name="Holder",
            status=DriverStatus.screening
            if route == "candidates"
            else DriverStatus.active,
            drug_test_notes=stored,
        )
        await person.save(db)
        url = f"/api/v1/carriers/{c.id}/{route}/{person.id}"
        headers = {"Authorization": f"Bearer {admin_token}"}

        refused = await client.patch(
            url,
            headers=headers,
            json={
                "first_name": "Changed",
                "drug_test_notes": {"quest_order_id": "Q-OTHER"},
            },
        )
        accepted = await client.patch(
            url, headers=headers, json={"first_name": "Changed"}
        )

        assert refused.status_code == 422, refused.text
        assert "drug_test_notes" in refused.json()["detail"]
        assert accepted.status_code == 200, accepted.text
        await db.refresh(person)
        assert person.drug_test_notes == stored
        assert person.first_name == "Changed"


def _bearer_for(user: User) -> dict[str, str]:
    from datetime import timedelta

    from src.core.security import create_access_token

    token = create_access_token(subject=user.id, expires_delta=timedelta(hours=1))
    return {"Authorization": f"Bearer {token}"}


class TestApplicationSsnBlankKeepsStored:
    """A blank or null ssn on the manager edit keeps the one on file."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("blank", ["", None, "   ", " \t\n ", "---", "abc"])
    async def test_blank_ssn_keeps_stored_value(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        blank,
    ):
        import fleetmule_core.db.encryption as _enc_mod
        from fleetmule_core.db.encryption import EncryptionService

        enc = EncryptionService(_TEST_FERNET_KEY)
        c = await _make_client_with_membership_app(db, admin_user, usdot="SSNB1001")
        driver, app = await _make_candidate_with_application(db, c.id)
        app.ssn_encrypted = enc.encrypt("123-45-6789")
        await app.save(db)

        _enc_mod._encryption_service = enc
        try:
            resp = await client.patch(
                f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"ssn": blank, "first_name": "Kept"},
            )
            assert resp.status_code == 200, resp.text
            assert resp.json()["ssn_last_four"] == "6789"
            await db.refresh(app)
            assert app.ssn_decrypted == "123-45-6789"
        finally:
            _enc_mod._encryption_service = None

    @pytest.mark.asyncio
    async def test_real_ssn_updates_stored_value(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        import fleetmule_core.db.encryption as _enc_mod
        from fleetmule_core.db.encryption import EncryptionService

        enc = EncryptionService(_TEST_FERNET_KEY)
        c = await _make_client_with_membership_app(db, admin_user, usdot="SSNB3001")
        driver, app = await _make_candidate_with_application(db, c.id)
        app.ssn_encrypted = enc.encrypt("123-45-6789")
        await app.save(db)

        _enc_mod._encryption_service = enc
        try:
            resp = await client.patch(
                f"/api/v1/carriers/{c.id}/candidates/{driver.id}/application",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"ssn": "987-65-4321"},
            )
            assert resp.status_code == 200, resp.text
            assert resp.json()["ssn_last_four"] == "4321"
        finally:
            _enc_mod._encryption_service = None


class TestCandidateReadsNeedHiringView:
    """list/get candidate sit behind hiring.view; fleet_manager lacks it."""

    @pytest.mark.asyncio
    async def test_fleet_manager_is_refused_recruiter_is_served(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        c = await _make_client_with_membership_app(db, admin_user, usdot="HV100001")
        cand = await _make_candidate(db, c.id)
        fm = await _make_member_user(
            db, admin_user, c, "hv-fm@example.com", role="fleet_manager"
        )
        rec = await _make_member_user(
            db, admin_user, c, "hv-rec@example.com", role="recruiter"
        )
        base = f"/api/v1/carriers/{c.id}/candidates"

        r = await client.get(f"{base}/", headers=_bearer_for(fm))
        assert r.status_code == 403
        r = await client.get(f"{base}/{cand.id}", headers=_bearer_for(fm))
        assert r.status_code == 403
        r = await client.get(f"{base}/", headers=_bearer_for(rec))
        assert r.status_code == 200
        r = await client.get(f"{base}/{cand.id}", headers=_bearer_for(rec))
        assert r.status_code == 200


class TestStageChangedEventPayload:
    """P4R-13: a manual stage change records the status codes on its event."""

    @requires_p4r13_core
    @pytest.mark.asyncio
    async def test_advance_event_carries_old_and_new_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        from fleetmule_core.models.domain_event import DomainEvent

        c = await _make_client_with_membership(db, admin_user, usdot="CA100913")
        candidate = await _make_candidate(
            db, c.id, first_name="Stage", last_name="Event"
        )

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/candidates/{candidate.id}/advance",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"stage": "background_check"},
        )

        assert resp.status_code == 200, resp.text
        events = (
            await db.exec(
                select(DomainEvent).where(
                    DomainEvent.event_type == "candidate_stage_changed",
                    DomainEvent.client_id == c.id,
                )
            )
        ).all()
        assert len(events) == 1
        assert events[0].payload["new_status"] == "background_check"
        assert events[0].payload["old_status"] == "lead"
