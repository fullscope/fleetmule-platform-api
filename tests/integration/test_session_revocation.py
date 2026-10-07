"""Ending sessions: logout and password events sign an account out (ENG-1020).

An access token carried only ``sub``, ``exp`` and ``type``, so nothing could end
one before it expired. Each token now carries its account's ``token_version``
(``ver``) and is refused once the version has moved.

The rule and the token's shape are tested at any fleetmule-core; what ends a
session needs ``users.token_version`` and carries
``requires_session_revocation_core``.
"""

from datetime import timedelta
from types import SimpleNamespace

import jwt
import pytest
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.v1.endpoints.auth import limiter
from src.core import security, sessions
from src.core.security import create_access_token, get_password_hash
from src.settings import get_settings
from src.settings.security import SecuritySettings
from tests.conftest import requires_session_revocation_core

pytestmark = pytest.mark.asyncio

PASSWORD = "Test-passw0rd"
NEW_PASSWORD = "N3w-passw0rd!"


@pytest.fixture(autouse=True)
def _no_ip_limit(monkeypatch):
    monkeypatch.setattr(limiter, "enabled", False)


async def _user(db: AsyncSession, email: str, **fields) -> User:
    user = User(
        email=email,
        first_name="Session",
        hashed_password=get_password_hash(PASSWORD),
        is_active=True,
        **fields,
    )
    await user.save(db)
    return user


def _bearer(user: User) -> dict[str, str]:
    token = create_access_token(
        subject=user.id,
        token_version=sessions.token_version(user),
        expires_delta=timedelta(hours=1),
    )
    return {"Authorization": f"Bearer {token}"}


async def _signed_in(client: AsyncClient, headers: dict[str, str]) -> bool:
    response = await client.get("/api/v1/users/me", headers=headers)
    assert response.status_code in (200, 401), response.text
    return response.status_code == 200


class TestTheRule:
    @pytest.mark.parametrize(
        ("claims", "account", "current"),
        [
            ({}, 0, True),
            ({"ver": 0}, 0, True),
            ({"ver": 3}, 3, True),
            ({"ver": 2}, 3, False),
            ({}, 1, False),
            ({"ver": True}, 1, False),
            ({"ver": "0"}, 0, False),
        ],
        ids=[
            "legacy-at-0",
            "current",
            "current-later",
            "older",
            "legacy-revoked",
            "bool",
            "string",
        ],
    )
    def test_only_the_accounts_version_is_current(self, claims, account, current):
        assert (
            sessions.token_is_current(claims, SimpleNamespace(token_version=account))
            is current
        )

    def test_an_account_on_a_core_without_versions_reads_as_zero(self):
        assert sessions.token_version(SimpleNamespace()) == 0


class TestTheToken:
    def test_it_carries_the_version_and_when_it_was_minted(self):
        settings = get_settings()
        token = create_access_token(subject=7, token_version=4)

        claims = jwt.decode(
            token,
            settings.SECRET_KEY.get_secret_value(),
            algorithms=[settings.ALGORITHM],
        )

        assert claims["ver"] == 4
        assert claims["type"] == "access"
        assert (
            claims["exp"] - claims["iat"] == settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60
        )

    def test_the_version_has_no_default(self):
        """A forgotten version would mint tokens refused once the account's moves."""
        with pytest.raises(TypeError):
            create_access_token(subject=7)  # type: ignore[call-arg]

    def test_a_sign_in_lasts_a_day_by_default(self):
        assert (
            SecuritySettings.model_fields["ACCESS_TOKEN_EXPIRE_MINUTES"].default == 1440
        )


class TestLogout:
    async def test_logout_answers_no_content(
        self, client: AsyncClient, db: AsyncSession
    ):
        user = await _user(db, "logout-shape@example.com")

        response = await client.post("/api/v1/auth/logout", headers=_bearer(user))

        assert response.status_code == 204

    async def test_logout_needs_a_session(self, client: AsyncClient):
        assert (await client.post("/api/v1/auth/logout")).status_code == 401


@requires_session_revocation_core
class TestWhatEndsASession:
    async def test_logout_ends_every_session_of_that_account_only(
        self, client: AsyncClient, db: AsyncSession
    ):
        user = await _user(db, "logout-everywhere@example.com")
        other = await _user(db, "logout-bystander@example.com")
        laptop, phone, bystander = _bearer(user), _bearer(user), _bearer(other)

        assert (
            await client.post("/api/v1/auth/logout", headers=laptop)
        ).status_code == 204

        assert not await _signed_in(client, laptop)
        assert not await _signed_in(client, phone)
        assert await _signed_in(client, bystander)

    async def test_signing_in_again_after_logout_works(
        self, client: AsyncClient, db: AsyncSession
    ):
        user = await _user(db, "logout-again@example.com")
        await client.post("/api/v1/auth/logout", headers=_bearer(user))

        response = await client.post(
            "/api/v1/auth/login",
            data={"username": user.email, "password": PASSWORD},
        )

        assert response.status_code == 200, response.text
        fresh = {"Authorization": f"Bearer {response.json()['access_token']}"}
        assert await _signed_in(client, fresh)

    async def test_a_token_from_before_versions_existed_ends_too(
        self, client: AsyncClient, db: AsyncSession
    ):
        """No ``ver`` reads as 0: valid until the first revocation, not after."""
        user = await _user(db, "logout-legacy@example.com")
        settings = get_settings()
        legacy = jwt.encode(
            {"sub": str(user.id), "type": "access", "exp": 4102444800},
            settings.SECRET_KEY.get_secret_value(),
            algorithm=settings.ALGORITHM,
        )
        headers = {"Authorization": f"Bearer {legacy}"}
        assert await _signed_in(client, headers)

        await client.post("/api/v1/auth/logout", headers=_bearer(user))

        assert not await _signed_in(client, headers)

    async def test_changing_the_password_ends_every_session(
        self, client: AsyncClient, db: AsyncSession
    ):
        user = await _user(db, "change-pw@example.com")
        this_tab, other_device = _bearer(user), _bearer(user)

        response = await client.patch(
            "/api/v1/users/me",
            json={"password": NEW_PASSWORD, "current_password": PASSWORD},
            headers=this_tab,
        )

        assert response.status_code == 200, response.text
        assert not await _signed_in(client, other_device)
        assert not await _signed_in(client, this_tab)

    async def test_a_refused_password_change_ends_nothing(
        self, client: AsyncClient, db: AsyncSession
    ):
        user = await _user(db, "change-pw-refused@example.com")
        headers = _bearer(user)

        response = await client.patch(
            "/api/v1/users/me",
            json={"password": NEW_PASSWORD, "current_password": "wrong"},
            headers=headers,
        )

        assert response.status_code == 400
        assert await _signed_in(client, headers)

    async def test_a_profile_edit_ends_nothing(
        self, client: AsyncClient, db: AsyncSession
    ):
        user = await _user(db, "profile-edit@example.com")
        headers = _bearer(user)

        await client.patch(
            "/api/v1/users/me", json={"first_name": "Renamed"}, headers=headers
        )

        assert await _signed_in(client, headers)

    async def test_a_password_reset_ends_every_session(
        self, client: AsyncClient, db: AsyncSession
    ):
        user = await _user(db, "reset-pw@example.com")
        headers = _bearer(user)
        token = security.create_password_reset_token(
            user_id=user.id, hashed_password=user.hashed_password
        )

        response = await client.post(
            "/api/v1/auth/reset-password",
            json={"token": token, "new_password": NEW_PASSWORD},
        )

        assert response.status_code == 200, response.text
        assert not await _signed_in(client, headers)

    async def test_an_admin_reset_ends_the_targets_sessions_not_the_admins(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        target = await _user(db, "admin-reset@example.com", role=SystemRoleEnum.user)
        target_headers = _bearer(target)
        admin_headers = {"Authorization": f"Bearer {admin_token}"}

        response = await client.post(
            f"/api/v1/admin/users/{target.id}/reset-password",
            json={"new_password": NEW_PASSWORD},
            headers=admin_headers,
        )

        assert response.status_code == 204, response.text
        assert not await _signed_in(client, target_headers)
        assert await _signed_in(client, admin_headers)
