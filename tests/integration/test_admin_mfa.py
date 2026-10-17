"""Admin accounts need a second factor (ENG-1067, CASA 3.3.1).

An admin signs in only with 2FA — one without it sets it up first — and the
admin gates refuse an admin's bearer token minted without the ``mfa`` claim.
"""

import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import jwt
import pyotp
import pytest
from fleetmule_core.models.announcement import Announcement
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.v1.endpoints.auth import limiter as _auth_limiter
from src.core import admin_mfa, security, two_factor

_ADMIN_ROUTE = "/api/v1/admin/users"
_SUPER_ADMIN_ROUTE = "/api/v1/admin/delinquency/steps"
# Behind system.audit.view, which the admin role holds and the user role lacks.
_ADMIN_PERMISSION_ROUTE = "/api/v1/esign/overlay-ai-config"


@pytest.fixture(autouse=True)
def _reset_auth_rate_limiter():
    # The per-IP sign-in limiter is module-level: these tests sign in often
    # enough to spend it for whichever file runs next.
    _auth_limiter.reset()
    yield
    _auth_limiter.reset()


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _token(user: User, *, mfa: bool) -> str:
    return security.create_access_token(
        subject=user.id, expires_delta=timedelta(hours=1), mfa=mfa
    )


def _claims(token: str) -> dict:
    return jwt.decode(token, options={"verify_signature": False})


async def _password_login(client: AsyncClient, email: str, password: str):
    return await client.post(
        "/api/v1/auth/login", data={"username": email, "password": password}
    )


async def _enable_2fa(db: AsyncSession, user: User) -> str:
    user.totp_secret = two_factor.generate_secret()
    user.totp_enabled = True
    await user.save(db)
    return user.totp_secret


class TestAdminGatesRequireTheMfaClaim:
    @pytest.mark.asyncio
    async def test_admin_route_refuses_an_admin_token_without_the_claim(
        self, client: AsyncClient, admin_user: User
    ):
        response = await client.get(
            _ADMIN_ROUTE, headers=_auth(_token(admin_user, mfa=False))
        )
        assert response.status_code == 403
        assert response.json()["detail"]["code"] == "mfa_required"

    @pytest.mark.asyncio
    async def test_admin_route_accepts_an_admin_token_with_the_claim(
        self, client: AsyncClient, admin_user: User
    ):
        response = await client.get(
            _ADMIN_ROUTE, headers=_auth(_token(admin_user, mfa=True))
        )
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_super_admin_route_refuses_without_the_claim(
        self, client: AsyncClient, super_admin_user: User
    ):
        refused = await client.get(
            _SUPER_ADMIN_ROUTE, headers=_auth(_token(super_admin_user, mfa=False))
        )
        assert refused.status_code == 403
        assert refused.json()["detail"]["code"] == "mfa_required"

        allowed = await client.get(
            _SUPER_ADMIN_ROUTE, headers=_auth(_token(super_admin_user, mfa=True))
        )
        assert allowed.status_code == 200

    @pytest.mark.asyncio
    async def test_a_non_admin_is_still_told_admin_access_is_required(
        self, client: AsyncClient, test_user: User
    ):
        """The claim does not turn a non-admin's refusal into an MFA prompt."""
        response = await client.get(
            _ADMIN_ROUTE, headers=_auth(_token(test_user, mfa=False))
        )
        assert response.status_code == 403
        assert response.json()["detail"] == "Admin access required"

    @pytest.mark.asyncio
    async def test_each_request_is_judged_on_its_own_token(
        self, client: AsyncClient, admin_user: User
    ):
        """One request's claim must not carry over to the next."""
        first = await client.get(
            _ADMIN_ROUTE, headers=_auth(_token(admin_user, mfa=True))
        )
        assert first.status_code == 200
        second = await client.get(
            _ADMIN_ROUTE, headers=_auth(_token(admin_user, mfa=False))
        )
        assert second.status_code == 403


class TestSystemPermissionsRequireTheMfaClaim:
    @pytest.mark.asyncio
    async def test_admin_only_permission_refused_without_the_claim(
        self, client: AsyncClient, admin_user: User, super_admin_user: User
    ):
        for user in (admin_user, super_admin_user):
            refused = await client.get(
                _ADMIN_PERMISSION_ROUTE, headers=_auth(_token(user, mfa=False))
            )
            assert refused.status_code == 403, user.role
            assert refused.json()["detail"]["code"] == "mfa_required"

            allowed = await client.get(
                _ADMIN_PERMISSION_ROUTE, headers=_auth(_token(user, mfa=True))
            )
            assert allowed.status_code == 200, user.role

    @pytest.mark.asyncio
    async def test_a_permission_every_account_holds_needs_no_claim(
        self, client: AsyncClient, admin_user: User
    ):
        """system.carriers.create is the user role's too."""
        response = await client.post(
            "/api/v1/carriers/",
            json={"name": "Admin Carrier", "usdot_number": uuid.uuid4().hex[:7]},
            headers=_auth(_token(admin_user, mfa=False)),
        )
        assert response.status_code == 201

    @pytest.mark.asyncio
    async def test_a_manager_needs_no_claim_for_its_own_permission(
        self, client: AsyncClient, test_user: User
    ):
        """The manager role holds system.audit.view itself; 2FA is for admins."""
        response = await client.get(
            _ADMIN_PERMISSION_ROUTE, headers=_auth(_token(test_user, mfa=False))
        )
        assert response.status_code == 200


class TestInlineAdminPowersNeedTheClaim:
    """What the admin role grants outside the admin router (drafts, the
    platform inbox, closing any carrier) is withheld from an admin token
    without the claim, as the router's gates withhold theirs."""

    @pytest.mark.asyncio
    async def test_drafts_are_hidden_from_an_admin_token_without_the_claim(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        published = Announcement(
            title="Published",
            content="x",
            is_published=True,
            published_at=datetime.now(UTC),
        )
        draft = Announcement(title="Draft", content="x", is_published=False)
        await published.save(db)
        await draft.save(db)

        without = await client.get(
            "/api/v1/announcements/?include_drafts=true",
            headers=_auth(_token(admin_user, mfa=False)),
        )
        with_claim = await client.get(
            "/api/v1/announcements/?include_drafts=true",
            headers=_auth(_token(admin_user, mfa=True)),
        )
        one_draft = await client.get(
            f"/api/v1/announcements/{draft.id}",
            headers=_auth(_token(admin_user, mfa=False)),
        )

        assert [a["title"] for a in without.json()["items"]] == ["Published"]
        assert with_claim.json()["total"] == 2
        assert one_draft.status_code == 404

    @pytest.mark.parametrize(
        ("role", "claim", "expected"),
        [
            (SystemRoleEnum.admin, True, True),
            (SystemRoleEnum.admin, False, False),
            # Not a bearer request (in-process tools, bot key): left as it was.
            (SystemRoleEnum.admin, None, True),
            (SystemRoleEnum.super_admin, False, False),
            (SystemRoleEnum.user, True, False),
        ],
    )
    def test_holds_platform_admin_reads_role_and_claim(self, role, claim, expected):
        user = User(id=1, email="a@x.test", role=role)
        reset = admin_mfa._bearer_mfa.set(claim)
        try:
            assert admin_mfa.holds_platform_admin(user) is expected
        finally:
            admin_mfa._bearer_mfa.reset(reset)

    @pytest.mark.asyncio
    async def test_the_platform_inbox_channels_follow_the_claim(self, db: AsyncSession):
        from src.services.unifiedchat_service.channel_permissions import channel_access

        user = User(id=1, email="a@x.test", role=SystemRoleEnum.admin)
        held = {}
        for claim in (True, False):
            reset = admin_mfa._bearer_mfa.set(claim)
            try:
                held[claim] = (await channel_access(db, user, [None])).platform
            finally:
                admin_mfa._bearer_mfa.reset(reset)

        assert held == {True: True, False: False}


class TestSignInMintsTheClaim:
    @pytest.mark.asyncio
    async def test_password_alone_mints_no_claim(
        self, client: AsyncClient, test_user: User
    ):
        response = await _password_login(client, test_user.email, "test_password_123")
        assert response.status_code == 200
        assert "mfa" not in _claims(response.json()["access_token"])

    @pytest.mark.asyncio
    async def test_the_code_step_mints_the_claim(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        secret = await _enable_2fa(db, admin_user)
        first = await _password_login(client, admin_user.email, "admin_password_123")
        assert first.json()["mfa_required"] is True

        verify = await client.post(
            "/api/v1/auth/login/verify",
            json={
                "mfa_token": first.json()["mfa_token"],
                "code": pyotp.TOTP(secret).now(),
            },
        )
        assert verify.status_code == 200
        token = verify.json()["access_token"]
        assert _claims(token)["mfa"] is True
        reached = await client.get(_ADMIN_ROUTE, headers=_auth(token))
        assert reached.status_code == 200


class TestAdminEnrolmentAtSignIn:
    @pytest.mark.asyncio
    async def test_admin_without_2fa_gets_no_session(
        self, client: AsyncClient, admin_user: User, super_admin_user: User
    ):
        for user, password in (
            (admin_user, "admin_password_123"),
            (super_admin_user, "super_admin_123"),
        ):
            response = await _password_login(client, user.email, password)
            assert response.status_code == 403, user.role
            detail = response.json()["detail"]
            assert detail["code"] == "mfa_enrollment_required"
            assert "access_token" not in response.json()
            assert _claims(detail["enrollment_token"])["type"] == "mfa_enroll"

    @pytest.mark.asyncio
    async def test_a_wrong_password_never_reaches_enrolment(
        self, client: AsyncClient, admin_user: User
    ):
        response = await _password_login(client, admin_user.email, "wrong-password")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_enrolment_turns_2fa_on_and_signs_in(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        first = await _password_login(client, admin_user.email, "admin_password_123")
        enrollment_token = first.json()["detail"]["enrollment_token"]

        setup = await client.post(
            "/api/v1/auth/login/enroll/setup",
            json={"enrollment_token": enrollment_token},
        )
        assert setup.status_code == 200
        secret = setup.json()["secret"]
        assert setup.json()["otpauth_uri"].startswith("otpauth://totp/")

        enrolled = await client.post(
            "/api/v1/auth/login/enroll",
            json={
                "enrollment_token": enrollment_token,
                "code": pyotp.TOTP(secret).now(),
            },
        )
        assert enrolled.status_code == 200
        body = enrolled.json()
        assert len(body["backup_codes"]) == two_factor.BACKUP_CODE_COUNT
        assert _claims(body["access_token"])["mfa"] is True

        await db.refresh(admin_user)
        assert admin_user.totp_enabled is True
        reached = await client.get(_ADMIN_ROUTE, headers=_auth(body["access_token"]))
        assert reached.status_code == 200

        # From now on the sign-in asks for the code instead.
        again = await _password_login(client, admin_user.email, "admin_password_123")
        assert again.status_code == 200
        assert again.json()["mfa_required"] is True

    @pytest.mark.asyncio
    async def test_a_wrong_code_keeps_the_admin_on_the_step(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        first = await _password_login(client, admin_user.email, "admin_password_123")
        enrollment_token = first.json()["detail"]["enrollment_token"]
        await client.post(
            "/api/v1/auth/login/enroll/setup",
            json={"enrollment_token": enrollment_token},
        )

        response = await client.post(
            "/api/v1/auth/login/enroll",
            json={"enrollment_token": enrollment_token, "code": "000000"},
        )
        assert response.status_code == 401
        assert response.json()["detail"]["code"] == "invalid_code"
        await db.refresh(admin_user)
        assert not admin_user.totp_enabled

    @pytest.mark.asyncio
    async def test_enrolment_without_setup_sends_the_admin_back(
        self, client: AsyncClient, admin_user: User
    ):
        first = await _password_login(client, admin_user.email, "admin_password_123")
        response = await client.post(
            "/api/v1/auth/login/enroll",
            json={
                "enrollment_token": first.json()["detail"]["enrollment_token"],
                "code": "000000",
            },
        )
        assert response.status_code == 401
        assert response.json()["detail"]["code"] == "mfa_session_expired"

    @pytest.mark.asyncio
    async def test_an_enrolment_token_is_spent_once_2fa_is_on(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        """Another tab finishing enrolment must not let this one replace it."""
        token = security.create_mfa_enrollment_token(subject=admin_user.id)
        await _enable_2fa(db, admin_user)
        response = await client.post(
            "/api/v1/auth/login/enroll/setup", json={"enrollment_token": token}
        )
        assert response.status_code == 401
        assert response.json()["detail"]["code"] == "mfa_session_expired"

    @pytest.mark.asyncio
    async def test_enrolment_and_mfa_tokens_are_not_interchangeable(
        self, client: AsyncClient, admin_user: User
    ):
        enrollment_token = security.create_mfa_enrollment_token(subject=admin_user.id)
        mfa_token = security.create_mfa_token(subject=admin_user.id)

        verify = await client.post(
            "/api/v1/auth/login/verify",
            json={"mfa_token": enrollment_token, "code": "000000"},
        )
        assert verify.status_code == 401
        assert verify.json()["detail"]["code"] == "mfa_session_expired"

        setup = await client.post(
            "/api/v1/auth/login/enroll/setup", json={"enrollment_token": mfa_token}
        )
        assert setup.status_code == 401

        as_bearer = await client.get(
            "/api/v1/users/me", headers=_auth(enrollment_token)
        )
        assert as_bearer.status_code == 401

    @pytest.mark.asyncio
    async def test_google_sign_in_sends_an_admin_without_2fa_to_enrol(
        self, client: AsyncClient, admin_user: User
    ):
        import src.api.v1.endpoints.auth as auth_module

        original_google = auth_module.oauth.google
        mock_google = AsyncMock()
        mock_google.authorize_access_token = AsyncMock(
            return_value={"userinfo": {"email": admin_user.email, "sub": "g-admin"}}
        )
        auth_module.oauth.google = mock_google
        try:
            with patch(
                "src.api.v1.endpoints.auth.sync_user_with_db",
                new=AsyncMock(return_value=admin_user),
            ):
                response = await client.get(
                    "/api/v1/auth/google/callback", follow_redirects=False
                )
        finally:
            auth_module.oauth.google = original_google

        location = response.headers["location"]
        assert "#mfa_enrollment_token=" in location
        assert "#token=" not in location
        token = location.split("#mfa_enrollment_token=", 1)[1]
        assert _claims(token)["type"] == "mfa_enroll"


class TestAdminsKeep2fa:
    @pytest.mark.asyncio
    async def test_an_admin_cannot_switch_2fa_off(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        secret = await _enable_2fa(db, admin_user)
        token = _token(admin_user, mfa=True)
        for method, path in (
            ("POST", "/api/v1/users/me/2fa/disable"),
            ("DELETE", "/api/v1/users/me/2fa"),
        ):
            response = await client.request(
                method,
                path,
                json={"code": pyotp.TOTP(secret).now()},
                headers=_auth(token),
            )
            assert response.status_code == 403, path
        await db.refresh(admin_user)
        assert admin_user.totp_enabled is True
        assert admin_user.totp_secret == secret
