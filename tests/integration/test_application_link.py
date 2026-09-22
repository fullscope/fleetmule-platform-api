"""Integration tests for the universal driver application link feature.

Covers:
- Admin management endpoints (GET/PATCH /application-link)
- Public intake endpoints (GET/POST /public/apply/start/{carrier_token})
- RBAC enforcement (viewer gets 403, recruiter/carrier_admin get 200)
- Duplicate detection
- Interaction with the existing GET /apply/{token} gate
- Attribution captured off the public intake body (utm_* / ref)
- Candidate invites riding that same link rather than a per-candidate token
"""

import secrets
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, HiringSource, LifecycleStage
from fleetmule_core.models.driver_profile import DriverAccount
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token, get_password_hash
from src.settings import get_settings

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(
    db: AsyncSession, *, usdot: str, name: str = "Test Carrier"
) -> Client:
    carrier = Client(
        name=name,
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _make_user(
    db: AsyncSession,
    *,
    email: str,
    role: SystemRoleEnum = SystemRoleEnum.user,
) -> User:
    user = User(
        email=email,
        first_name="Test",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=role,
        is_active=True,
    )
    await user.save(db)
    return user


def _token_for(user: User) -> str:
    from datetime import timedelta

    return create_access_token(subject=user.id, expires_delta=timedelta(hours=24))


async def _give_carrier_role(
    db: AsyncSession,
    user: User,
    carrier: Client,
    role_name: str,
    *,
    actor: User | None = None,
) -> None:
    """Give membership + a specific carrier role."""
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    # assign_carrier_role needs an actor for audit; use user itself if none
    await assign_carrier_role(db, user, carrier.id, role_name, actor or user)


async def _give_owner_access(db: AsyncSession, user: User, carrier: Client) -> None:
    """Give membership + carrier_owner role."""
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


# ---------------------------------------------------------------------------
# Admin endpoints: GET /application-link
# ---------------------------------------------------------------------------


class TestInviteUsesTheCarrierApplyLink:
    """POST /candidates/{id}/send-application invites through the portal link.

    The per-candidate tokenized link into this app is gone: an invited
    candidate opens the carrier's universal apply link on the driver portal,
    which adopts the record the carrier already has for them (matched on
    email) rather than creating a second one.
    """

    @pytest.mark.asyncio
    async def test_invite_sends_the_portal_link_not_a_candidate_token(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="AL100020")
        carrier.public_application_enabled = True
        await carrier.save(db)
        await _give_owner_access(db, admin_user, carrier)
        candidate = Driver(
            client_id=carrier.id,
            first_name="Ada",
            last_name="Lovelace",
            email="ada@example.com",
            phone="+12025550111",
            lifecycle_stage=LifecycleStage.lead,
            application_token="per-candidate-token-that-must-not-be-used",
        )
        await candidate.save(db)

        with patch(
            "src.api.v1.endpoints.candidates.hiring_service.send_application_link",
            new_callable=AsyncMock,
        ) as mock_send:
            mock_send.return_value = {"channels": ["email"], "warnings": []}
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}"
                "/send-application",
                json={"send_email": True, "send_sms": False},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        apply_url = mock_send.await_args.kwargs["apply_url"]

        settings = get_settings()
        await db.refresh(carrier)
        assert apply_url == (
            f"{settings.DRIVER_PORTAL_BASE_URL.rstrip('/')}/apply/"
            f"{carrier.public_application_token}"
        )
        # The candidate's own token must not leak into the link — that route
        # is what this change removes.
        assert candidate.application_token not in apply_url
        assert not apply_url.startswith(settings.FRONTEND_BASE_URL.rstrip("/"))

    @pytest.mark.asyncio
    async def test_invite_mints_the_carrier_token_on_first_use(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A carrier that never opened the application-link screen has no token.

        The invite path has to mint one the same way that screen does, or the
        link would read ``/apply/None``.
        """
        carrier = await _make_carrier(db, usdot="AL100021")
        carrier.public_application_enabled = True
        await carrier.save(db)
        assert carrier.public_application_token is None
        await _give_owner_access(db, admin_user, carrier)
        candidate = Driver(
            client_id=carrier.id,
            first_name="Grace",
            last_name="Hopper",
            email="grace@example.com",
            lifecycle_stage=LifecycleStage.lead,
        )
        await candidate.save(db)

        with patch(
            "src.api.v1.endpoints.candidates.hiring_service.send_application_link",
            new_callable=AsyncMock,
        ) as mock_send:
            mock_send.return_value = {"channels": ["email"], "warnings": []}
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}"
                "/send-application",
                json={"send_email": True, "send_sms": False},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        await db.refresh(carrier)
        assert carrier.public_application_token
        assert "None" not in mock_send.await_args.kwargs["apply_url"]
        assert (
            carrier.public_application_token
            in (mock_send.await_args.kwargs["apply_url"])
        )

    @pytest.mark.asyncio
    async def test_invite_is_refused_while_the_apply_link_is_off(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The invite rides the public link, so it cannot be sent while it is off.

        The portal would answer such a link with "not accepting applications",
        so refusing here — where the carrier can fix it — beats mailing a
        candidate a dead end.
        """
        carrier = await _make_carrier(db, usdot="AL100022")
        assert carrier.public_application_enabled is False
        await _give_owner_access(db, admin_user, carrier)
        candidate = Driver(
            client_id=carrier.id,
            first_name="Alan",
            last_name="Turing",
            email="alan@example.com",
            lifecycle_stage=LifecycleStage.lead,
        )
        await candidate.save(db)

        with patch(
            "src.api.v1.endpoints.candidates.hiring_service.send_application_link",
            new_callable=AsyncMock,
        ) as mock_send:
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}"
                "/send-application",
                json={"send_email": True, "send_sms": False},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 422
        mock_send.assert_not_awaited()

        # The recruiter has to be told *why* and what to do about it. The web
        # app surfaces a string ``detail`` verbatim as the error toast, so the
        # shape matters as much as the wording: a dict or a FastAPI validation
        # list would degrade to a generic "Validation error".
        detail = resp.json()["detail"]
        assert isinstance(detail, str)
        assert "application link is turned off" in detail
        assert "Turn the application link on" in detail


class TestGetApplicationLink:
    """Tests for GET /api/v1/carriers/{client_id}/candidates/application-link"""

    @pytest.mark.asyncio
    async def test_get_application_link_as_carrier_owner_lazily_creates_token(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="AL100001")
        await _give_owner_access(db, admin_user, carrier)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/application-link",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["enabled"] is False
        assert data["token"]  # non-empty
        # Points at the driver portal, not this app — candidates apply from a
        # portable profile they can reuse for the next carrier.
        settings = get_settings()
        assert data["url"].startswith(
            f"{settings.DRIVER_PORTAL_BASE_URL.rstrip('/')}/apply/"
        )
        assert "/apply/start/" not in data["url"]
        assert data["token"] in data["url"]

    @pytest.mark.asyncio
    async def test_link_never_points_at_the_carrier_app(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """There is no second flow to fall back to.

        The carrier app hosts no application flow any more, so no setting and
        no carrier state can make this hand out an ``app.fleetmule.com`` apply
        link. Asserted against ``FRONTEND_BASE_URL`` directly because that is
        the origin a reintroduced branch would reach for.
        """
        carrier = await _make_carrier(db, usdot="AL100009")
        await _give_owner_access(db, admin_user, carrier)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/application-link",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        data = resp.json()

        settings = get_settings()
        assert not data["url"].startswith(settings.FRONTEND_BASE_URL.rstrip("/"))
        assert "/apply/start/" not in data["url"]
        assert data["url"] == (
            f"{settings.DRIVER_PORTAL_BASE_URL.rstrip('/')}/apply/{data['token']}"
        )

    @pytest.mark.asyncio
    async def test_apply_config_matches_the_link_the_api_hands_out(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """One setting drives both the link and the route that receives it.

        The carrier app's legacy ``/apply/start`` reads
        ``GET /public/apply/config`` rather than carrying its own build-time
        copy of the portal origin, so this asserts the forward lands where the
        link already points — that agreement is the whole reason the endpoint
        exists.
        """
        carrier = await _make_carrier(db, usdot="AL100010")
        await _give_owner_access(db, admin_user, carrier)

        link = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/application-link",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        config = await client.get("/api/v1/public/apply/config")
        assert link.status_code == 200
        assert config.status_code == 200

        # The route forwards to the portal, which is where the link already
        # points — the driver never bounces.
        assert link.json()["url"].startswith(config.json()["driver_portal_base_url"])

    @pytest.mark.asyncio
    async def test_apply_config_needs_no_auth_and_names_no_carrier(
        self, client: AsyncClient
    ):
        """A global origin, so it takes no token and leaks nothing."""
        resp = await client.get("/api/v1/public/apply/config")
        assert resp.status_code == 200
        assert set(resp.json()) == {"driver_portal_base_url"}

    @pytest.mark.asyncio
    async def test_get_application_link_returns_existing_token(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="AL100002")
        carrier.public_application_token = "existing-token-123"
        carrier.public_application_enabled = True
        await carrier.save(db)
        await _give_owner_access(db, admin_user, carrier)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/application-link",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["enabled"] is True
        assert data["token"] == "existing-token-123"

    @pytest.mark.asyncio
    async def test_get_application_link_as_recruiter_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
    ):
        carrier = await _make_carrier(db, usdot="AL100003")
        recruiter = await _make_user(db, email="recruiter_al@test.com")
        await _give_carrier_role(
            db, recruiter, carrier, "recruiter", actor=super_admin_user
        )

        token = _token_for(recruiter)
        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/application-link",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_get_application_link_as_viewer_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
    ):
        carrier = await _make_carrier(db, usdot="AL100004")
        viewer = await _make_user(db, email="viewer_al@test.com")
        await _give_carrier_role(db, viewer, carrier, "viewer", actor=super_admin_user)

        token = _token_for(viewer)
        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/application-link",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# Admin endpoints: PATCH /application-link
# ---------------------------------------------------------------------------


class TestUpdateApplicationLink:
    """Tests for PATCH /api/v1/carriers/{client_id}/candidates/application-link"""

    @pytest.mark.asyncio
    async def test_patch_toggles_enabled(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="AL200001")
        await _give_owner_access(db, admin_user, carrier)

        # Enable
        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/application-link",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"enabled": True},
        )
        assert resp.status_code == 200
        assert resp.json()["enabled"] is True

        # Disable
        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/application-link",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"enabled": False},
        )
        assert resp.status_code == 200
        assert resp.json()["enabled"] is False

    @pytest.mark.asyncio
    async def test_patch_regenerate_returns_different_token(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="AL200002")
        carrier.public_application_token = "old-token-to-replace"
        await carrier.save(db)
        await _give_owner_access(db, admin_user, carrier)

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/application-link",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"regenerate": True},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["token"] != "old-token-to-replace"
        assert len(data["token"]) > 10  # urlsafe token is ~43 chars

    @pytest.mark.asyncio
    async def test_patch_as_viewer_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
    ):
        carrier = await _make_carrier(db, usdot="AL200003")
        viewer = await _make_user(db, email="viewer_al2@test.com")
        await _give_carrier_role(db, viewer, carrier, "viewer", actor=super_admin_user)

        token = _token_for(viewer)
        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/application-link",
            headers={"Authorization": f"Bearer {token}"},
            json={"enabled": True},
        )

        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# Public endpoints: GET /public/apply/start/{carrier_token}
# ---------------------------------------------------------------------------


class TestPublicGetUniversalLanding:
    """Tests for GET /api/v1/public/apply/start/{carrier_token}"""

    @pytest.mark.asyncio
    async def test_landing_returns_carrier_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        carrier = await _make_carrier(db, usdot="PUB100001", name="Acme Trucking")
        carrier.public_application_enabled = True
        carrier.public_application_token = "landing-token-1"
        await carrier.save(db)

        resp = await client.get("/api/v1/public/apply/start/landing-token-1")

        assert resp.status_code == 200
        assert resp.json()["client_name"] == "Acme Trucking"

    @pytest.mark.asyncio
    async def test_landing_bad_token_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        resp = await client.get("/api/v1/public/apply/start/nonexistent-token-xyz")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_landing_disabled_link_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        carrier = await _make_carrier(db, usdot="PUB100002")
        carrier.public_application_enabled = False
        carrier.public_application_token = "disabled-token-1"
        await carrier.save(db)

        resp = await client.get("/api/v1/public/apply/start/disabled-token-1")
        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# Public endpoints: POST /public/apply/start/{carrier_token}
# ---------------------------------------------------------------------------


class TestPublicStartUniversalApplication:
    """Tests for POST /api/v1/public/apply/start/{carrier_token}"""

    @pytest.mark.asyncio
    async def test_start_creates_lead_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        carrier = await _make_carrier(db, usdot="PUB200001", name="Acme Trucking Co")
        carrier.public_application_enabled = True
        carrier.public_application_token = "start-token-1"
        await carrier.save(db)

        resp = await client.post(
            "/api/v1/public/apply/start/start-token-1",
            json={
                "first_name": "John",
                "last_name": "Doe",
                "email": "john.doe@example.com",
                "phone": "+15551234567",
            },
        )

        assert resp.status_code == 201
        data = resp.json()
        assert "application_token" in data

        # Verify the driver was created correctly
        result = await db.exec(
            select(Driver).where(Driver.application_token == data["application_token"])
        )
        driver = result.one_or_none()
        assert driver is not None
        assert driver.first_name == "John"
        assert driver.last_name == "Doe"
        assert driver.email == "john.doe@example.com"
        assert driver.phone == "+15551234567"
        assert driver.lifecycle_stage == LifecycleStage.lead
        assert driver.source == HiringSource.universal_link
        assert driver.client_id == carrier.id
        assert driver.application_link_last_sent_at is not None
        assert driver.application_link_sent_count == 1
        assert driver.application_link_last_sent_via == "universal_link"
        assert driver.application_token_expires_at is not None

    @pytest.mark.asyncio
    async def test_start_disabled_link_returns_403_and_no_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        carrier = await _make_carrier(db, usdot="PUB200002")
        carrier.public_application_enabled = False
        carrier.public_application_token = "disabled-start-token"
        await carrier.save(db)

        resp = await client.post(
            "/api/v1/public/apply/start/disabled-start-token",
            json={
                "first_name": "Jane",
                "last_name": "Smith",
                "email": "jane@example.com",
            },
        )

        assert resp.status_code == 403

        # Verify no driver was created
        result = await db.exec(
            select(Driver).where(
                Driver.client_id == carrier.id,
                Driver.email == "jane@example.com",
            )
        )
        assert result.one_or_none() is None

    @pytest.mark.asyncio
    async def test_start_requires_email_or_phone(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        carrier = await _make_carrier(db, usdot="PUB200003")
        carrier.public_application_enabled = True
        carrier.public_application_token = "validation-token"
        await carrier.save(db)

        resp = await client.post(
            "/api/v1/public/apply/start/validation-token",
            json={
                "first_name": "Missing",
                "last_name": "Contact",
            },
        )

        assert resp.status_code == 422  # Validation error

    @pytest.mark.asyncio
    async def test_returned_application_token_works_with_existing_apply_flow(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """The returned application_token should pass the GET /apply/{token} gate."""
        carrier = await _make_carrier(db, usdot="PUB200004", name="Gate Test Co")
        carrier.public_application_enabled = True
        carrier.public_application_token = "gate-test-token"
        await carrier.save(db)

        # Start application
        resp = await client.post(
            "/api/v1/public/apply/start/gate-test-token",
            json={
                "first_name": "Alice",
                "last_name": "Gate",
                "email": "alice.gate@example.com",
            },
        )

        assert resp.status_code == 201
        app_token = resp.json()["application_token"]

        # The existing GET /apply/{token} should return 200 (not 404)
        # because application_link_last_sent_at is set
        resp2 = await client.get(f"/api/v1/public/apply/{app_token}")
        assert resp2.status_code == 200
        data = resp2.json()
        assert data["client_name"] == "Gate Test Co"
        assert data["application_link_sent"] is True

    @pytest.mark.asyncio
    async def test_start_with_duplicate_email_creates_lead_with_note(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        carrier = await _make_carrier(db, usdot="PUB200005")
        carrier.public_application_enabled = True
        carrier.public_application_token = "dup-test-token"
        await carrier.save(db)

        # Create an existing driver with the same email
        existing = Driver(
            client_id=carrier.id,
            first_name="Existing",
            last_name="Candidate",
            email="dup@example.com",
            lifecycle_stage=LifecycleStage.screening,
        )
        await existing.save(db)

        # Now apply with the same email
        resp = await client.post(
            "/api/v1/public/apply/start/dup-test-token",
            json={
                "first_name": "Duplicate",
                "last_name": "Applicant",
                "email": "dup@example.com",
            },
        )

        assert resp.status_code == 201
        app_token = resp.json()["application_token"]

        # The new driver should have a duplicate note
        result = await db.exec(
            select(Driver).where(Driver.application_token == app_token)
        )
        new_driver = result.one()
        assert new_driver.notes is not None
        assert f"#{existing.id}" in new_driver.notes
        assert "Possible duplicate" in new_driver.notes

        # A duplicate activity should be recorded
        result = await db.exec(
            select(CandidateActivity).where(
                CandidateActivity.driver_id == new_driver.id,
                CandidateActivity.type == "possible_duplicate_detected",
            )
        )
        dup_activity = result.one_or_none()
        assert dup_activity is not None

    @pytest.mark.asyncio
    async def test_start_creates_candidate_and_client_activities(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        carrier = await _make_carrier(db, usdot="PUB200006")
        carrier.public_application_enabled = True
        carrier.public_application_token = "activity-token"
        await carrier.save(db)

        resp = await client.post(
            "/api/v1/public/apply/start/activity-token",
            json={
                "first_name": "ActivityTest",
                "last_name": "User",
                "phone": "+15559999999",
            },
        )

        assert resp.status_code == 201
        app_token = resp.json()["application_token"]

        # Fetch the created driver
        result = await db.exec(
            select(Driver).where(Driver.application_token == app_token)
        )
        driver = result.one()

        # Check candidate activity exists
        result = await db.exec(
            select(CandidateActivity).where(
                CandidateActivity.driver_id == driver.id,
                CandidateActivity.type == "applied_via_universal_link",
            )
        )
        activity = result.one_or_none()
        assert activity is not None
        assert "universal application link" in activity.description

    @pytest.mark.asyncio
    async def test_start_bad_token_returns_404(
        self,
        client: AsyncClient,
    ):
        resp = await client.post(
            "/api/v1/public/apply/start/totally-bad-token",
            json={
                "first_name": "Nobody",
                "last_name": "Cares",
                "email": "nobody@example.com",
            },
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_start_with_sms_consent(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        carrier = await _make_carrier(db, usdot="PUB200007")
        carrier.public_application_enabled = True
        carrier.public_application_token = "sms-consent-token"
        await carrier.save(db)

        resp = await client.post(
            "/api/v1/public/apply/start/sms-consent-token",
            json={
                "first_name": "Consent",
                "last_name": "Tester",
                "phone": "+15558887777",
                "sms_consent": True,
            },
        )

        assert resp.status_code == 201
        app_token = resp.json()["application_token"]

        # Check activity metadata includes sms_consent
        result = await db.exec(
            select(Driver).where(Driver.application_token == app_token)
        )
        driver = result.one()

        result = await db.exec(
            select(CandidateActivity).where(
                CandidateActivity.driver_id == driver.id,
                CandidateActivity.type == "applied_via_universal_link",
            )
        )
        activity = result.one()
        assert activity.metadata_["sms_consent"] is True

    # -- Attribution ----------------------------------------------------
    #
    # The tags ride in the POST body rather than the query string: this app's
    # intake form reads them off its own URL and forwards them. That makes the
    # body the one internet-facing write path where an unauthenticated caller
    # chooses what lands in the attribution columns, so it is asserted here
    # rather than only in the driver portal's own apply tests, which exercise
    # a different handler.

    @pytest.mark.asyncio
    async def test_start_stamps_utm_tags_and_rebuckets_the_source(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A tagged link lands on the candidate and corrects `source`."""
        carrier = await _make_carrier(db, usdot="PUB200008")
        carrier.public_application_enabled = True
        carrier.public_application_token = "utm-start-token"
        await carrier.save(db)

        resp = await client.post(
            "/api/v1/public/apply/start/utm-start-token",
            json={
                "first_name": "Tagged",
                "last_name": "Applicant",
                "email": "tagged@example.com",
                "utm_source": "Indeed",
                "utm_medium": "cpc",
                "utm_campaign": "spring-2026",
            },
        )

        assert resp.status_code == 201
        result = await db.exec(
            select(Driver).where(
                Driver.application_token == resp.json()["application_token"]
            )
        )
        driver = result.one()
        assert driver.utm_source == "Indeed"
        assert driver.utm_medium == "cpc"
        assert driver.utm_campaign == "spring-2026"
        # The coarse bucket is corrected off the tag: the row was built as
        # `universal_link` before attribution was resolved.
        assert driver.source == HiringSource.job_board

    @pytest.mark.asyncio
    async def test_start_resolves_a_referring_driver_account(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """`ref` carries the referrer's account uuid, never their id."""
        carrier = await _make_carrier(db, usdot="PUB200009")
        carrier.public_application_enabled = True
        carrier.public_application_token = "ref-start-token"
        await carrier.save(db)

        referrer = DriverAccount(email="ramirez-ref@example.com", email_verified=True)
        await referrer.save(db)

        resp = await client.post(
            "/api/v1/public/apply/start/ref-start-token",
            json={
                "first_name": "Referred",
                "last_name": "Friend",
                "email": "friend@example.com",
                "ref": str(referrer.uuid),
            },
        )

        assert resp.status_code == 201
        result = await db.exec(
            select(Driver).where(
                Driver.application_token == resp.json()["application_token"]
            )
        )
        driver = result.one()
        assert driver.referrer_driver_account_id == referrer.id
        assert driver.source == HiringSource.referral

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("bad_ref", "usdot", "token"),
        [
            ("not-a-uuid", "PUB200010", "bad-ref-malformed"),
            (str(uuid4()), "PUB200011", "bad-ref-unknown"),
        ],
        ids=["malformed", "unknown_account"],
    )
    async def test_start_with_an_unresolvable_ref_still_creates_the_lead(
        self,
        client: AsyncClient,
        db: AsyncSession,
        bad_ref: str,
        usdot: str,
        token: str,
    ):
        """A mistyped or stale referral link must still let someone apply.

        The documented degrade: attribution is dropped, the application is not.
        """
        carrier = await _make_carrier(db, usdot=usdot)
        carrier.public_application_enabled = True
        carrier.public_application_token = token
        await carrier.save(db)

        resp = await client.post(
            f"/api/v1/public/apply/start/{token}",
            json={
                "first_name": "Undeterred",
                "last_name": "Applicant",
                "email": "undeterred@example.com",
                "ref": bad_ref,
            },
        )

        assert resp.status_code == 201
        result = await db.exec(
            select(Driver).where(
                Driver.application_token == resp.json()["application_token"]
            )
        )
        driver = result.one()
        assert driver.referrer_driver_account_id is None
        # Nothing was attributable, so the bucket the row was built with stands.
        assert driver.source == HiringSource.universal_link

    @pytest.mark.asyncio
    async def test_start_rejects_an_over_length_utm_tag(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """The schema 422s rather than the service silently truncating.

        These columns are written by an unauthenticated caller, so the ceiling
        belongs at the edge: a 422 tells the caller their link is malformed,
        where a silent trim would store a tag that no longer matches the one
        the carrier is counting.
        """
        carrier = await _make_carrier(db, usdot="PUB200012")
        carrier.public_application_enabled = True
        carrier.public_application_token = "long-utm-token"
        await carrier.save(db)

        resp = await client.post(
            "/api/v1/public/apply/start/long-utm-token",
            json={
                "first_name": "Too",
                "last_name": "Long",
                "email": "toolong@example.com",
                "utm_source": "x" * 101,
            },
        )

        assert resp.status_code == 422

        result = await db.exec(select(Driver).where(Driver.client_id == carrier.id))
        assert result.all() == []


class TestApplicationLinkCustomSources:
    """The carrier's own `utm_source` names, saved from the link dialog.

    There is one link per carrier, so "a link for Indeed" is that same link
    with a tag on it. Custom names are persisted so next month's job-fair link
    is picked from a list rather than retyped into a second spelling that
    splits the channel's numbers in half.
    """

    @pytest.mark.asyncio
    async def test_sources_start_empty_and_round_trip(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="AL200001")
        await _give_owner_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}
        url = f"/api/v1/carriers/{carrier.id}/candidates/application-link"

        assert (await client.get(url, headers=headers)).json()["custom_sources"] == []

        saved = await client.patch(
            url,
            json={"custom_sources": ["career_fair_dallas", "  ", "yard_flyer"]},
            headers=headers,
        )

        assert saved.status_code == 200
        assert saved.json()["custom_sources"] == ["career_fair_dallas", "yard_flyer"]
        assert (await client.get(url, headers=headers)).json()["custom_sources"] == [
            "career_fair_dallas",
            "yard_flyer",
        ]

    @pytest.mark.asyncio
    async def test_duplicate_spellings_are_collapsed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, usdot="AL200002")
        await _give_owner_access(db, admin_user, carrier)

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/application-link",
            json={"custom_sources": ["Job_Fair", "job_fair", "JOB_FAIR"]},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.json()["custom_sources"] == ["Job_Fair"]

    @pytest.mark.asyncio
    async def test_toggling_the_link_leaves_saved_sources_alone(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """`custom_sources` is only rewritten when the body carries it."""
        carrier = await _make_carrier(db, usdot="AL200003")
        await _give_owner_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}
        url = f"/api/v1/carriers/{carrier.id}/candidates/application-link"

        await client.patch(
            url, json={"custom_sources": ["yard_flyer"]}, headers=headers
        )
        toggled = await client.patch(url, json={"enabled": True}, headers=headers)

        assert toggled.json()["enabled"] is True
        assert toggled.json()["custom_sources"] == ["yard_flyer"]
