"""One address, whatever its case or surrounding whitespace (ENG-1023).

Every door that writes ``users.email`` or looks a user up by it used its own
spelling, so ``John@x.com`` and ``john@x.com`` were two accounts and a stored
capital locked its owner out of Google sign-in and forgot-password. These go
through each door with a spelling other than the stored one.

The pinned fleetmule-core does not yet normalise on write, so rows are stored
here with capitals as an older writer left them — the state production is in
until that release migrates.
"""

import importlib.util
from datetime import timedelta
from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import AsyncClient
from sqlalchemy import func
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.v1.endpoints.auth import limiter
from src.core.security import create_access_token, get_password_hash
from src.db.crud.user import find_user_by_email, sync_user_with_db
from tests.conftest import give_carrier_access

pytestmark = pytest.mark.asyncio

# The pair below cannot be stored once core normalises on write; it is the
# state production keeps until that release's migration has run.
_CORE_NORMALISES = (
    importlib.util.find_spec("fleetmule_core.utils.email_address") is not None
)

PASSWORD = "Test-passw0rd"


@pytest.fixture(autouse=True)
def _no_ip_limit(monkeypatch):
    monkeypatch.setattr(limiter, "enabled", False)


async def _user(db: AsyncSession, email: str, **kw) -> User:
    user = User(
        email=email,
        first_name="Stored",
        hashed_password=get_password_hash(PASSWORD),
        is_active=True,
        **kw,
    )
    await user.save(db)
    return user


async def _accounts_for(db: AsyncSession, email: str) -> int:
    """Accounts whose address is *email* in any spelling — trimmed too, or a
    duplicate stored with spaces would go uncounted."""
    rows = await db.exec(
        select(User).where(func.lower(func.trim(User.email)) == email.strip().lower())
    )
    return len(rows.all())


_usdot = 31000000


async def _carrier(db: AsyncSession) -> Client:
    global _usdot
    _usdot += 1
    carrier = Client(
        name=f"Email Case {_usdot}", usdot_number=str(_usdot), driver_count=0
    )
    await carrier.save(db)
    return carrier


def _bearer(user: User) -> dict[str, str]:
    token = create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
    )
    return {"Authorization": f"Bearer {token}"}


class TestFindUserByEmail:
    @pytest.mark.parametrize(
        "typed", ["mixed@example.com", "MIXED@EXAMPLE.COM", "  Mixed@Example.com\n"]
    )
    async def test_matches_any_spelling(self, db: AsyncSession, typed: str):
        stored = await _user(db, "Mixed@Example.COM")

        found = await find_user_by_email(db, typed)

        assert found is not None and found.id == stored.id

    @pytest.mark.skipif(
        _CORE_NORMALISES,
        reason="fleetmule-core stores one spelling per address from ENG-1023, "
        "so its unique index refuses the second row this builds",
    )
    async def test_two_rows_differing_by_case_resolve_without_failing(
        self, db: AsyncSession
    ):
        """Possible until fleetmule-core's migration runs: the exact spelling
        wins, then the lowest id — never an error on a pair that used to
        resolve."""
        first = await _user(db, "Pair@Example.com")
        second = await _user(db, "pair@example.com")

        assert (await find_user_by_email(db, "pair@example.com")).id == second.id
        assert (await find_user_by_email(db, "Pair@Example.com")).id == first.id
        assert (await find_user_by_email(db, "PAIR@EXAMPLE.COM")).id == first.id
        # Padding typed around an address does not stop it being the exact one.
        assert (await find_user_by_email(db, " pair@example.com\n")).id == second.id

    async def test_a_near_miss_is_not_a_match(self, db: AsyncSession):
        await _user(db, "near@example.com")

        assert await find_user_by_email(db, "near@example.co") is None


class TestSignIn:
    async def test_password_login_with_another_spelling(
        self, client: AsyncClient, db: AsyncSession
    ):
        await _user(db, "Login.Case@Example.com")

        response = await client.post(
            "/api/v1/auth/login",
            data={"username": " login.case@EXAMPLE.com ", "password": PASSWORD},
        )

        assert response.status_code == 200
        assert "access_token" in response.json()

    async def test_google_sign_in_reaches_a_stored_capital(self, db: AsyncSession):
        """Google sends the address lowercase; the stored capital used to make
        the account unreachable."""
        stored = await _user(db, "Google.Case@Example.com")

        user = await sync_user_with_db(
            db,
            {
                "email": "google.case@example.com",
                "email_verified": True,
                "sub": "google-sub-case",
            },
        )

        assert user is not None and user.id == stored.id

    async def test_forgot_password_reaches_a_stored_capital(
        self, client: AsyncClient, db: AsyncSession
    ):
        await _user(db, "Reset.Case@Example.COM")
        email_service = MagicMock()

        with patch(
            "fleetmule_core.integrations.email.get_email_service",
            return_value=email_service,
        ):
            response = await client.post(
                "/api/v1/auth/forgot-password",
                json={"email": "reset.case@example.com"},
            )

        assert response.status_code == 202
        email_service.send_notification_email.assert_called_once()


class TestInvitesDoNotDuplicateAnAccount:
    async def test_members_invite_reuses_the_account_in_another_spelling(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        carrier = await _carrier(db)
        await give_carrier_access(db, test_user, carrier)
        existing = await _user(db, "Invitee@Example.com")
        await db.commit()

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/invite",
            json={"email": "  INVITEE@example.COM ", "carrier_role_name": "viewer"},
            headers=_bearer(test_user),
        )

        assert response.status_code in (200, 201), response.text
        assert await _accounts_for(db, "invitee@example.com") == 1
        assert existing.id is not None

    async def test_members_invite_stores_a_new_address_normalised(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        carrier = await _carrier(db)
        await give_carrier_access(db, test_user, carrier)
        await db.commit()

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/invite",
            json={"email": " New.Person@Example.COM ", "carrier_role_name": "viewer"},
            headers=_bearer(test_user),
        )

        assert response.status_code in (200, 201), response.text
        stored = (
            await db.exec(
                select(User.email).where(
                    func.lower(User.email) == "new.person@example.com"
                )
            )
        ).all()
        assert stored == ["new.person@example.com"]

    async def test_users_invite_reuses_the_account_in_another_spelling(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        carrier = await _carrier(db)
        await give_carrier_access(db, test_user, carrier)
        await _user(db, "Legacy.Invitee@Example.com")
        await db.commit()

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/users/invite",
            json={"email": "legacy.invitee@example.com", "first_name": "L"},
            headers=_bearer(test_user),
        )

        assert response.status_code in (200, 201), response.text
        assert await _accounts_for(db, "legacy.invitee@example.com") == 1

    async def test_admin_create_refuses_another_spelling_of_an_account(
        self, client: AsyncClient, db: AsyncSession, admin_token: str
    ):
        await _user(db, "Taken@Example.com")
        await db.commit()

        response = await client.post(
            "/api/v1/admin/users",
            json={
                "email": "TAKEN@example.com ",
                "first_name": "T",
                "role": SystemRoleEnum.user.value,
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 409
        assert await _accounts_for(db, "taken@example.com") == 1
