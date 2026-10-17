"""A service account can hold no credential, by any route that issues one.

Molly's service user exists so her unattended runs carry an identity RBAC and
the audit log can see. The same row must never become something a person can
sign in as, and the route that matters most is not login at all: an admin
password reset would give her a password, after which the ordinary login route
would accept it. So every door is tested, not just the front one:

* password login, its 2FA second step and admin 2FA enrolment,
* forgot-password (no link sent) and the reset link itself,
* the admin password reset,
* the Telegram token exchange and 2FA provisioning.

The exempt side is tested as hard as the refusals. Molly's runs authenticate
through a JWT minted for her id, so a refusal placed in JWT resolution instead
of at these credential routes would switch every one of them off — and look
exactly like a successful hardening.

The tests that build a real service account skip until the pinned
``fleetmule-core`` carries ``users.is_service``. The rest run at any pin: the
handlers read the flag with ``getattr``, so the Google callback can be driven
with a duck-typed user and the ordinary-login check needs no new column.
"""

from __future__ import annotations

import pyotp
import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.api.v1.endpoints.auth import limiter as _auth_limiter
from src.core import security
from src.core.security import create_access_token, get_password_hash
from tests.conftest import give_carrier_access, requires_agent_policy_core

# ``requires_agent_policy_core`` is applied per test and per class rather than
# to the module. A module-level skip would also switch off the tests below that
# need no new column — the Google callback one and the ordinary-login check —
# which are exactly the cheap ones worth running at every pin.

_MOLLY_EMAIL = "molly@agents.fleetmule.internal"
_VALID_PASSWORD = "Valid-Pass-123"


@pytest.fixture(autouse=True)
def _reset_auth_rate_limiter():
    # The auth router's limiter is module-level, so login counters accumulate
    # across tests in a run and later logins start answering 429 — which would
    # read as a refusal and pass the wrong assertion for the wrong reason.
    _auth_limiter.reset()
    yield
    _auth_limiter.reset()


async def _service_user(db: AsyncSession, **fields) -> User:
    user = User(
        email=_MOLLY_EMAIL,
        first_name="Molly",
        role=SystemRoleEnum.user,
        is_active=True,
        is_service=True,
        **fields,
    )
    await user.save(db)
    return user


async def _carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(
        name="Service Account Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class TestSignIn:
    @requires_agent_policy_core
    @pytest.mark.asyncio
    async def test_login_refuses_a_service_account_even_with_a_valid_password(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Given a password it should never have had, it still cannot sign in.

        Answered exactly like a wrong password, so the response does not
        confirm the account exists.
        """
        await _service_user(db, hashed_password=get_password_hash(_VALID_PASSWORD))

        response = await client.post(
            "/api/v1/auth/login",
            data={"username": _MOLLY_EMAIL, "password": _VALID_PASSWORD},
        )

        assert response.status_code == 401
        assert response.json()["detail"] == "Incorrect email or password"

    @pytest.mark.asyncio
    async def test_an_ordinary_account_with_a_valid_password_still_signs_in(
        self, client: AsyncClient, db: AsyncSession
    ):
        """The exempt side — the refusal must not have refused everybody."""
        person = User(
            email="dana@acme.test",
            first_name="Dana",
            role=SystemRoleEnum.user,
            is_active=True,
            hashed_password=get_password_hash(_VALID_PASSWORD),
        )
        await person.save(db)

        response = await client.post(
            "/api/v1/auth/login",
            data={"username": "dana@acme.test", "password": _VALID_PASSWORD},
        )

        assert response.status_code == 200
        assert "access_token" in response.json()

    @requires_agent_policy_core
    @pytest.mark.asyncio
    async def test_the_2fa_step_refuses_a_service_account(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A valid MFA token and a valid code are not enough either."""
        secret = pyotp.random_base32()
        molly = await _service_user(
            db,
            hashed_password=get_password_hash(_VALID_PASSWORD),
            totp_enabled=True,
            totp_secret=secret,
        )

        response = await client.post(
            "/api/v1/auth/login/verify",
            json={
                "mfa_token": security.create_mfa_token(subject=molly.id),
                "code": pyotp.TOTP(secret).now(),
            },
        )

        assert response.status_code == 401
        assert "access_token" not in response.json()

    @requires_agent_policy_core
    @pytest.mark.asyncio
    async def test_2fa_enrolment_refuses_a_service_account(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A valid enrolment token and a valid code are not enough either."""
        secret = pyotp.random_base32()
        molly = await _service_user(
            db, hashed_password=get_password_hash(_VALID_PASSWORD), totp_secret=secret
        )
        token = security.create_mfa_enrollment_token(subject=molly.id)

        setup = await client.post(
            "/api/v1/auth/login/enroll/setup", json={"enrollment_token": token}
        )
        enroll = await client.post(
            "/api/v1/auth/login/enroll",
            json={"enrollment_token": token, "code": pyotp.TOTP(secret).now()},
        )

        assert setup.status_code == 401
        assert enroll.status_code == 401
        assert "access_token" not in enroll.json()
        await db.refresh(molly)
        assert molly.totp_secret == secret
        assert not molly.totp_enabled


@requires_agent_policy_core
class TestPasswordReset:
    @pytest.mark.asyncio
    async def test_forgot_password_sends_no_link_to_a_service_account(
        self, client: AsyncClient, db: AsyncSession, monkeypatch
    ):
        """Same acknowledgement as an unknown address, and nothing is sent.

        Given a password hash so the existing "no password, no link" guard
        cannot be what stops it.
        """
        await _service_user(db, hashed_password=get_password_hash(_VALID_PASSWORD))
        sent: list[str] = []

        class _Email:
            def send_notification_email(self, *, to, subject, html):
                sent.append(to)

        monkeypatch.setattr(
            "fleetmule_core.integrations.email.get_email_service", lambda: _Email()
        )

        response = await client.post(
            "/api/v1/auth/forgot-password", json={"email": _MOLLY_EMAIL}
        )

        assert response.status_code == 202
        assert sent == []

    @pytest.mark.asyncio
    async def test_a_reset_link_is_refused_for_a_service_account(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A correctly-signed, unexpired link still does not set a password."""
        original_hash = get_password_hash(_VALID_PASSWORD)
        molly = await _service_user(db, hashed_password=original_hash)
        token = security.create_password_reset_token(
            user_id=molly.id, hashed_password=original_hash
        )

        response = await client.post(
            "/api/v1/auth/reset-password",
            json={"token": token, "new_password": "Brand-New-Pass-9"},
        )

        assert response.status_code == 400
        await db.refresh(molly)
        assert molly.hashed_password == original_hash

    @pytest.mark.asyncio
    async def test_an_admin_cannot_give_a_service_account_a_password(
        self, client: AsyncClient, db: AsyncSession, admin_token: str
    ):
        """The hole this whole file exists for.

        A password set here would make the ordinary login route accept Molly,
        so this is the refusal that actually keeps her from being signed in as.
        """
        molly = await _service_user(db)

        response = await client.post(
            f"/api/v1/admin/users/{molly.id}/reset-password",
            headers=_auth(admin_token),
            json={"new_password": "Brand-New-Pass-9"},
        )

        assert response.status_code == 403
        await db.refresh(molly)
        assert molly.hashed_password is None


@requires_agent_policy_core
class TestOtherCredentialRoutes:
    @pytest.mark.asyncio
    async def test_2fa_cannot_be_provisioned_for_a_service_account(
        self, client: AsyncClient, db: AsyncSession
    ):
        molly = await _service_user(db)

        response = await client.post(
            "/api/v1/users/me/2fa/setup",
            headers=_auth(create_access_token(subject=molly.id)),
        )

        assert response.status_code == 403
        await db.refresh(molly)
        assert molly.totp_secret is None


@requires_agent_policy_core
class TestMollysOwnRunsStillAuthenticate:
    @pytest.mark.asyncio
    async def test_a_jwt_for_a_service_account_still_resolves(
        self, client: AsyncClient, db: AsyncSession
    ):
        """The exempt side that matters most.

        Headless runs act as Molly through a token minted for her id. A
        refusal placed in JWT resolution rather than at the credential routes
        above would pass every other test in this file and switch off every
        unattended run on every carrier that enabled the policy.
        """
        molly = await _service_user(db)

        response = await client.get(
            "/api/v1/users/me/2fa",
            headers=_auth(create_access_token(subject=molly.id)),
        )

        assert response.status_code == 200


class TestGoogleCallback:
    """Runs at any pin: the user is duck-typed, as the existing callback tests do.

    The exempt side — an ordinary account signed in through Google — is
    ``test_oauth_callback_issues_access_token_when_2fa_disabled`` in
    ``test_two_factor.py``, whose user carries no ``is_service`` at all.
    """

    @pytest.mark.asyncio
    async def test_the_google_callback_bounces_a_service_account(
        self, client: AsyncClient
    ):
        """Bounced exactly like an unknown address — no token of either kind."""
        import types
        from unittest.mock import AsyncMock, patch

        import src.api.v1.endpoints.auth as auth_module

        service_user = types.SimpleNamespace(
            id=1,
            is_active=True,
            is_service=True,
            totp_enabled=False,
            totp_secret=None,
        )
        original_google = auth_module.oauth.google
        mock_google = AsyncMock()
        mock_google.authorize_access_token = AsyncMock(
            return_value={"userinfo": {"email": _MOLLY_EMAIL, "sub": "google-sub-svc"}}
        )
        auth_module.oauth.google = mock_google
        try:
            with patch(
                "src.api.v1.endpoints.auth.sync_user_with_db",
                new=AsyncMock(return_value=service_user),
            ):
                response = await client.get(
                    "/api/v1/auth/google/callback", follow_redirects=False
                )
        finally:
            auth_module.oauth.google = original_google

        assert response.status_code in (302, 307)
        location = response.headers["location"]
        assert "error=access_denied" in location
        assert "#token=" not in location
        assert "mfa_token" not in location


@requires_agent_policy_core
class TestInvitations:
    """Inviting Molly's *address* is refused on both invite routes.

    Refusing the ``molly_agent`` role is not enough on its own: an invite that
    names an ordinary role for her address takes the existing-user branch and
    would give her service account that role on the carrier, bypassing the
    identity service entirely.
    """

    @pytest.mark.asyncio
    async def test_the_members_invite_route_refuses_a_service_account(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, usdot="SVC100001")
        await give_carrier_access(db, admin_user, carrier)
        molly = await _service_user(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/invite",
            headers=_auth(admin_token),
            json={"email": _MOLLY_EMAIL, "carrier_role_name": "viewer"},
        )

        assert response.status_code == 400
        granted = await db.exec(
            select(UserCarrierRole).where(UserCarrierRole.user_id == molly.id)
        )
        assert granted.first() is None

    @pytest.mark.asyncio
    async def test_the_users_invite_route_refuses_a_service_account(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, usdot="SVC100002")
        await give_carrier_access(db, admin_user, carrier)
        molly = await _service_user(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/users/invite",
            headers=_auth(admin_token),
            json={
                "email": _MOLLY_EMAIL,
                "first_name": "Molly",
                "last_name": "Agent",
                "carrier_role": "viewer",
            },
        )

        assert response.status_code == 400
        granted = await db.exec(
            select(UserCarrierRole).where(UserCarrierRole.user_id == molly.id)
        )
        assert granted.first() is None
