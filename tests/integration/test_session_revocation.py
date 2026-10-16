"""Ending sessions: logout, password, email and 2FA changes sign an account out
(ENG-1020, ENG-1070).

An access token carried only ``sub``, ``exp`` and ``type``, so nothing could end
one before it expired. Each token now carries its account's ``token_version``
(``ver``) and is refused once the version has moved, and its ``iat``, so one
minted to live longer than a sign-in may is refused too.

The rule and the token's shape are tested at any fleetmule-core; what ends a
session needs ``users.token_version`` and carries
``requires_session_revocation_core``.
"""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import jwt
import pyotp
import pytest
from fastapi import HTTPException
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import get_current_user_id
from src.api.v1.endpoints.auth import limiter
from src.core import security, sessions
from src.core.security import create_access_token, get_password_hash
from src.settings import get_settings
from src.settings.security import SecuritySettings
from tests.conftest import requires_session_revocation_core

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

    @pytest.mark.parametrize(
        ("claims", "ok"),
        [
            ({"exp": 2_000_086_400}, True),
            ({"iat": 2_000_000_000, "exp": 2_000_086_400}, True),
            ({"iat": 2_000_000_000, "exp": 2_000_086_401}, False),
            ({"iat": True, "exp": 2_000_086_400}, False),
            ({"iat": "2000000000", "exp": 2_000_086_400}, False),
        ],
        ids=["legacy-no-iat", "a-day", "a-day-and-a-second", "bool", "string"],
    )
    def test_no_token_outlives_a_sign_in(self, claims, ok):
        assert sessions.lifetime_ok(claims) is ok
        assert sessions.token_is_current(claims, SimpleNamespace(token_version=0)) is ok


class TestTheToken:
    def test_it_carries_the_version_and_lives_a_day(self):
        """CASA 2.2.3: what an assessor decodes shows ``exp - iat`` of a day."""
        settings = get_settings()
        token = create_access_token(subject=7, token_version=4)

        claims = jwt.decode(
            token,
            settings.SECRET_KEY.get_secret_value(),
            algorithms=[settings.ALGORITHM],
        )

        assert claims["ver"] == 4
        assert claims["type"] == "access"
        assert claims["exp"] - claims["iat"] == 86400
        assert claims["iat"] <= datetime.now(UTC).timestamp()

    def test_the_version_has_no_default(self):
        """A forgotten version would mint tokens refused once the account's moves."""
        with pytest.raises(TypeError):
            create_access_token(subject=7)  # type: ignore[call-arg]

    def test_a_sign_in_lasts_a_day_by_default(self):
        assert (
            SecuritySettings.model_fields["ACCESS_TOKEN_EXPIRE_MINUTES"].default == 1440
        )


def _signed(claims: dict) -> str:
    settings = get_settings()
    return jwt.encode(
        claims, settings.SECRET_KEY.get_secret_value(), algorithm=settings.ALGORITHM
    )


class TestTheLifetimeCheck:
    async def test_a_token_minted_to_live_two_days_is_refused(
        self, client: AsyncClient, db: AsyncSession
    ):
        user = await _user(db, "two-days@example.com")
        now = int(datetime.now(UTC).timestamp())
        claims = {"sub": str(user.id), "type": "access", "ver": 0, "iat": now}
        a_day = {"Authorization": f"Bearer {_signed({**claims, 'exp': now + 86400})}"}
        two_days = {
            "Authorization": f"Bearer {_signed({**claims, 'exp': now + 2 * 86400})}"
        }

        assert await _signed_in(client, a_day)
        assert not await _signed_in(client, two_days)

    async def test_the_db_free_check_refuses_it_too(self):
        now = int(datetime.now(UTC).timestamp())
        claims = {"sub": "7", "type": "access", "iat": now}

        assert (
            await get_current_user_id(
                _signed({**claims, "exp": now + 60}), get_settings()
            )
            == 7
        )
        with pytest.raises(HTTPException) as refused:
            await get_current_user_id(
                _signed({**claims, "exp": now + 2 * 86400}), get_settings()
            )
        assert refused.value.status_code == 401

    async def test_an_iat_ahead_of_this_clock_is_accepted(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Minted on a task whose clock runs ahead: PyJWT's own iat check would
        401 a token the moment it was issued."""
        user = await _user(db, "skewed-clock@example.com")
        ahead = int(datetime.now(UTC).timestamp()) + 30
        token = _signed(
            {
                "sub": str(user.id),
                "type": "access",
                "ver": 0,
                "iat": ahead,
                "exp": ahead + 3600,
            }
        )

        assert await _signed_in(client, {"Authorization": f"Bearer {token}"})


class TestTheStartupCheck:
    @pytest.mark.parametrize("env", ["prod", "staging"])
    def test_more_than_a_day_refuses_to_boot_where_enforced(self, monkeypatch, env):
        monkeypatch.setenv("APP_ENV", env)
        with pytest.raises(ValueError, match="ACCESS_TOKEN_EXPIRE_MINUTES"):
            SecuritySettings._validate_token_lifetime(
                SecuritySettings.model_construct(ACCESS_TOKEN_EXPIRE_MINUTES=1441)
            )

    @pytest.mark.parametrize(("env", "minutes"), [("prod", 1440), ("dev", 10080)])
    def test_a_day_or_a_dev_box_boots(self, monkeypatch, env, minutes):
        monkeypatch.setenv("APP_ENV", env)
        settings = SecuritySettings.model_construct(ACCESS_TOKEN_EXPIRE_MINUTES=minutes)
        assert SecuritySettings._validate_token_lifetime(settings) is settings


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
        fresh = {"Authorization": f"Bearer {response.json()['access_token']}"}
        assert await _signed_in(client, fresh)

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

        response = await client.patch(
            "/api/v1/users/me", json={"first_name": "Renamed"}, headers=headers
        )

        assert response.json()["access_token"] is None
        assert await _signed_in(client, headers)

    async def test_changing_the_email_ends_every_session(
        self, client: AsyncClient, db: AsyncSession
    ):
        user = await _user(db, "change-email@example.com")
        this_tab, other_device = _bearer(user), _bearer(user)

        response = await client.patch(
            "/api/v1/users/me",
            json={"email": "changed-email@example.com"},
            headers=this_tab,
        )

        assert response.status_code == 200, response.text
        assert not await _signed_in(client, other_device)
        assert not await _signed_in(client, this_tab)
        fresh = {"Authorization": f"Bearer {response.json()['access_token']}"}
        assert await _signed_in(client, fresh)

    async def test_the_form_resending_the_same_email_ends_nothing(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A client re-sending the profile it loaded sends the address back."""
        user = await _user(db, "same-email@example.com")
        headers = _bearer(user)

        response = await client.patch(
            "/api/v1/users/me",
            json={"email": " Same-Email@example.com", "first_name": "Kept"},
            headers=headers,
        )

        assert response.status_code == 200, response.text
        assert response.json()["access_token"] is None
        assert await _signed_in(client, headers)

    async def test_each_2fa_change_ends_every_session(
        self, client: AsyncClient, db: AsyncSession
    ):
        user = await _user(db, "two-factor-change@example.com")
        this_tab = _bearer(user)
        secret = (
            await client.post("/api/v1/users/me/2fa/setup", headers=this_tab)
        ).json()["secret"]
        assert await _signed_in(client, this_tab), "setup alone ends nothing"

        for method, path in (
            ("POST", "/api/v1/users/me/2fa/enable"),
            ("POST", "/api/v1/users/me/2fa/disable"),
            ("POST", "/api/v1/users/me/2fa/enable"),
            ("DELETE", "/api/v1/users/me/2fa"),
        ):
            other_device = _bearer(await db.get(User, user.id))
            response = await client.request(
                method,
                path,
                json={"code": pyotp.TOTP(secret).now()},
                headers=this_tab,
            )

            assert response.status_code == 200, (path, response.text)
            assert not await _signed_in(client, other_device), path
            assert not await _signed_in(client, this_tab), path
            this_tab = {"Authorization": f"Bearer {response.json()['access_token']}"}
            assert await _signed_in(client, this_tab), path

    async def test_a_refused_2fa_change_ends_nothing(
        self, client: AsyncClient, db: AsyncSession
    ):
        user = await _user(db, "two-factor-refused@example.com")
        headers = _bearer(user)
        await client.post("/api/v1/users/me/2fa/setup", headers=headers)

        response = await client.post(
            "/api/v1/users/me/2fa/enable", json={"code": "000000"}, headers=headers
        )

        assert response.status_code == 400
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
