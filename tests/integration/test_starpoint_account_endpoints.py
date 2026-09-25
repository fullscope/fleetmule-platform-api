"""Integration tests for the per-carrier StarPoint screening-account routes.

Routes: /api/v1/carriers/{client_id}/screening-accounts/{provider}[/status|/test-login]

Ticket 4 (starpoint-mvr-4-api-account-endpoints.md). Skipped whole-module via
``requires_screening_accounts_core`` while the pinned ``fleetmule-core`` predates
``screening_account_service`` (tickets 1-3's core release) — see that marker in
``tests/conftest.py``.
"""

from __future__ import annotations

import pytest
from fleetmule_core.integrations.starpoint.client import StarpointClient
from fleetmule_core.integrations.starpoint.failures import (
    captcha_failed_failure,
    invalid_credentials_failure,
    login_cooldown_failure,
    portal_unavailable_failure,
)
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_screening_account import ScreeningAccountStatus
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import assign_carrier_role
from fleetmule_core.services.screening_account_service import (
    get_screening_account,
    upsert_screening_account,
)
from httpx import AsyncClient
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.v1.endpoints.auth import limiter
from tests.conftest import give_carrier_access, requires_screening_accounts_core

pytestmark = requires_screening_accounts_core

_ACCOUNT_URL = "screening-accounts/starpoint"


async def _make_carrier(db: AsyncSession, user: User, *, usdot: str) -> Client:
    carrier = Client(
        name="StarPoint Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    await give_carrier_access(db, user, carrier)
    return carrier


def _patch_starpoint_login(monkeypatch, *, exc=None, capture: list | None = None):
    """Replace ``StarpointClient.login`` for the duration of one test.

    ``capture``, when given, records ``self._password`` on every call — the
    only way an integration test can prove ``PUT``'s "omit password to keep
    the stored one" path decrypted the *original* secret, without an actual
    network call.
    """

    async def _fake_login(self):
        if capture is not None:
            capture.append(self._password)
        if exc is not None:
            raise exc
        return {"ASP.NET_SessionId": "fake-session"}

    monkeypatch.setattr(StarpointClient, "login", _fake_login)


@pytest.fixture(autouse=True)
def _capsolver_key_unset(test_settings, monkeypatch):
    """Pin CAPSOLVER_API_KEY to *unset* and Redis to *absent* regardless of
    the host ``.env`` — mirrors ``test_integrations_hub.py``'s
    ``_platform_creds_unset``. Tests that exercise the live-login path set
    the key explicitly.
    """
    monkeypatch.setattr(test_settings, "CAPSOLVER_API_KEY", SecretStr(""))
    monkeypatch.setattr(test_settings, "REDIS_URL", None)


class TestScreeningAccountPermissions:
    """403 without the right carrier permission, success with it.

    ``test_token`` authenticates as ``test_user``. Under RBAC v2, a user with
    *no* carrier membership at all already gets refused by ``ClientDep``
    before any permission check runs — a 403 from that alone proves nothing
    about the ``credentials.view`` / ``credentials.manage`` gates these tests
    exist to cover. Each test below instead gives ``test_user`` explicit
    carrier membership with a role that has carrier access but LACKS the
    specific permission the route checks: ``recruiter`` lacks both
    ``credentials.view`` and ``credentials.manage``; ``viewer`` holds
    ``credentials.view`` only, which is what proves the three write routes
    403 on ``credentials.manage`` specifically rather than on carrier access.
    """

    @pytest.mark.asyncio
    async def test_get_without_view_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9500001")
        await assign_carrier_role(
            db,
            user=test_user,
            carrier_id=carrier.id,
            role_name="recruiter",
            actor=admin_user,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_status_without_view_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9500002")
        await assign_carrier_role(
            db,
            user=test_user,
            carrier_id=carrier.id,
            role_name="recruiter",
            actor=admin_user,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}/status",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_put_without_manage_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9500003")
        await assign_carrier_role(
            db,
            user=test_user,
            carrier_id=carrier.id,
            role_name="viewer",
            actor=admin_user,
        )

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            json={
                "account_number": "12345",
                "username": "carrier_user",
                "password": "S3cretPass!",
            },
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_delete_without_manage_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9500004")
        await assign_carrier_role(
            db,
            user=test_user,
            carrier_id=carrier.id,
            role_name="viewer",
            actor=admin_user,
        )

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_test_login_without_manage_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9500005")
        await assign_carrier_role(
            db,
            user=test_user,
            carrier_id=carrier.id,
            role_name="viewer",
            actor=admin_user,
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}/test-login",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_viewer_can_get_but_not_write(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        """Proves the three write-route 403s above are the
        ``credentials.manage`` gate specifically — ``viewer`` holds
        ``credentials.view`` and reaches the GET route fine (past ``ClientDep``
        and past the permission check; 404 here is "no account configured",
        not a refusal)."""
        carrier = await _make_carrier(db, admin_user, usdot="9500006b")
        await assign_carrier_role(
            db,
            user=test_user,
            carrier_id=carrier.id,
            role_name="viewer",
            actor=admin_user,
        )

        get_response = await client.get(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert get_response.status_code == 404

        put_response = await client.put(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            json={
                "account_number": "12345",
                "username": "carrier_user",
                "password": "S3cretPass!",
            },
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert put_response.status_code == 403

    @pytest.mark.asyncio
    async def test_put_as_carrier_owner_returns_200(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9500006")

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            json={
                "account_number": "12345",
                "username": "carrier_user",
                "password": "S3cretPass!",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200


class TestScreeningAccountCrud:
    """CRUD behaviour: creation, dedup on repeated PUT, secret exclusion."""

    @pytest.mark.asyncio
    async def test_saving_credentials_lifts_the_login_cooldown(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """A wrong-password test login opens a 30-min breaker; a carrier who
        then saves corrected credentials must be able to log in (and order)
        immediately — seen live: an MVR order three minutes after the fix
        still got 429 for the rest of the window."""
        from fleetmule_core.integrations.starpoint.client import login_cooldown_key

        carrier = await _make_carrier(db, admin_user, usdot="9510099")

        class _FakeRedis:
            def __init__(self) -> None:
                self.store = {login_cooldown_key(carrier.id): "1"}
                self.closed = False

            async def delete(self, key: str) -> int:
                return 1 if self.store.pop(key, None) is not None else 0

            async def aclose(self) -> None:
                self.closed = True

        fake = _FakeRedis()
        monkeypatch.setattr(
            "src.api.v1.endpoints.screening_accounts._get_redis_client",
            lambda: fake,
        )

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            json={
                "account_number": "12345",
                "username": "carrier_user",
                "password": "CorrectedPass!",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200, response.text
        assert login_cooldown_key(carrier.id) not in fake.store
        assert fake.closed is True

    @pytest.mark.asyncio
    async def test_a_redis_failure_never_fails_the_save(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9510098")

        class _BrokenRedis:
            async def delete(self, key: str) -> int:
                raise ConnectionError("redis down")

            async def aclose(self) -> None:
                pass

        monkeypatch.setattr(
            "src.api.v1.endpoints.screening_accounts._get_redis_client",
            lambda: _BrokenRedis(),
        )

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            json={
                "account_number": "12345",
                "username": "carrier_user",
                "password": "CorrectedPass!",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200, response.text

    @pytest.mark.asyncio
    async def test_get_missing_account_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9510001")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_unknown_provider_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9510002")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/screening-accounts/not-a-real-vendor",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_put_response_never_carries_a_password_key(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9510003")

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            json={
                "account_number": "12345",
                "username": "carrier_user",
                "password": "S3cretPass!",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert "password" not in body
        assert "password_encrypted" not in body
        assert body["has_password"] is True
        assert body["account_number"] == "12345"
        assert body["username"] == "carrier_user"
        assert body["status"] == "unverified"

    @pytest.mark.asyncio
    async def test_get_response_never_carries_a_password_key(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9510004")
        await client.put(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            json={
                "account_number": "12345",
                "username": "carrier_user",
                "password": "S3cretPass!",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert "password" not in body
        assert "password_encrypted" not in body

    @pytest.mark.asyncio
    async def test_put_twice_updates_rather_than_duplicates(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9510005")

        first = await client.put(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            json={
                "account_number": "12345",
                "username": "carrier_user",
                "password": "S3cretPass!",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert first.status_code == 200
        first_id = first.json()["id"]

        second = await client.put(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            json={
                "account_number": "67890",
                "username": "carrier_user_2",
                "password": "AnotherPass!2",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert second.status_code == 200
        assert second.json()["id"] == first_id
        assert second.json()["account_number"] == "67890"
        assert second.json()["username"] == "carrier_user_2"

        # Only one row exists for this (client_id, provider).
        account = await get_screening_account(db, carrier.id, "starpoint")
        assert account is not None
        assert account.id == first_id

    @pytest.mark.asyncio
    async def test_put_blank_password_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9510006")

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            json={
                "account_number": "12345",
                "username": "carrier_user",
                "password": "",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_put_whitespace_only_password_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9510008")

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            json={
                "account_number": "12345",
                "username": "carrier_user",
                "password": "   ",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_put_whitespace_only_account_number_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9510009")

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            json={
                "account_number": "   ",
                "username": "carrier_user",
                "password": "GoodPass!1",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_put_username_is_stripped(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9510010")

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            json={
                "account_number": "12345",
                "username": "  carrier_user  ",
                "password": "GoodPass!1",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200, response.text
        assert response.json()["username"] == "carrier_user"

    @pytest.mark.asyncio
    async def test_delete_missing_account_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9510007")

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_existing_account_then_get_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9510008")
        await client.put(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            json={
                "account_number": "12345",
                "username": "carrier_user",
                "password": "S3cretPass!",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        delete_response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert delete_response.status_code == 204

        get_response = await client.get(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert get_response.status_code == 404

    @pytest.mark.asyncio
    async def test_cross_tenant_get_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
    ):
        # carrier_b belongs to test_user; admin_user has no membership on it.
        carrier_b = await _make_carrier(db, test_user, usdot="9510009")
        await upsert_screening_account(
            db,
            client_id=carrier_b.id,
            provider="starpoint",
            account_number="12345",
            username="carrier_b_user",
            password="S3cretPass!",
            actor_id=test_user.id,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier_b.id}/{_ACCOUNT_URL}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code in (403, 404)

    @pytest.mark.asyncio
    async def test_cross_tenant_put_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
    ):
        carrier_b = await _make_carrier(db, test_user, usdot="9510010")

        response = await client.put(
            f"/api/v1/carriers/{carrier_b.id}/{_ACCOUNT_URL}",
            json={
                "account_number": "12345",
                "username": "carrier_user",
                "password": "S3cretPass!",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code in (403, 404)

        # carrier_b's account was never created by the refused request.
        account = await get_screening_account(db, carrier_b.id, "starpoint")
        assert account is None


class TestScreeningAccountPasswordRetention:
    """PUT with ``password`` omitted keeps the stored secret."""

    @pytest.mark.asyncio
    async def test_omitted_password_on_update_preserves_original(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
        monkeypatch,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9520001")
        monkeypatch.setattr(
            test_settings, "CAPSOLVER_API_KEY", SecretStr("test-capsolver-key")
        )

        create = await client.put(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            json={
                "account_number": "12345",
                "username": "carrier_user",
                "password": "OriginalPass1!",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert create.status_code == 200

        # Update the account_number, omitting password entirely.
        update = await client.put(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}",
            json={"account_number": "54321", "username": "carrier_user"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert update.status_code == 200
        assert update.json()["account_number"] == "54321"

        captured: list[str | None] = []
        _patch_starpoint_login(monkeypatch, capture=captured)

        login_response = await client.post(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}/test-login",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert login_response.status_code == 200
        assert login_response.json()["success"] is True
        assert captured == ["OriginalPass1!"]


class TestScreeningAccountTestLogin:
    """POST .../test-login — live login, mapped to a safe response shape."""

    @pytest.fixture(autouse=True)
    def reset_limiter(self):
        limiter.reset()
        yield
        limiter.reset()

    async def _seed_account(
        self, db: AsyncSession, admin_user: User, *, usdot: str
    ) -> Client:
        carrier = await _make_carrier(db, admin_user, usdot=usdot)
        await upsert_screening_account(
            db,
            client_id=carrier.id,
            provider="starpoint",
            account_number="12345",
            username="carrier_user",
            password="S3cretPass!",
            actor_id=admin_user.id,
        )
        return carrier

    @pytest.mark.asyncio
    async def test_missing_account_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9530001")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}/test-login",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_capsolver_not_configured_returns_success_false(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await self._seed_account(db, admin_user, usdot="9530002")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}/test-login",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["success"] is False
        assert "CAPTCHA" in body["message"]

    @pytest.mark.asyncio
    async def test_successful_login_records_verified_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
        monkeypatch,
    ):
        monkeypatch.setattr(
            test_settings, "CAPSOLVER_API_KEY", SecretStr("test-capsolver-key")
        )
        carrier = await self._seed_account(db, admin_user, usdot="9530003")
        _patch_starpoint_login(monkeypatch)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}/test-login",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True

        account = await get_screening_account(db, carrier.id, "starpoint")
        assert account.status == ScreeningAccountStatus.verified
        assert account.last_login_at is not None
        assert account.verified_at is not None
        assert account.last_error is None

    @pytest.mark.asyncio
    async def test_invalid_credentials_marks_account_invalid(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
        monkeypatch,
    ):
        monkeypatch.setattr(
            test_settings, "CAPSOLVER_API_KEY", SecretStr("test-capsolver-key")
        )
        carrier = await self._seed_account(db, admin_user, usdot="9530004")
        from fleetmule_core.integrations.starpoint.failures import (
            StarpointOperationError,
        )

        _patch_starpoint_login(
            monkeypatch, exc=StarpointOperationError(invalid_credentials_failure())
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}/test-login",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["success"] is False
        assert body["category"] == "invalid_credentials"

        account = await get_screening_account(db, carrier.id, "starpoint")
        assert account.status == ScreeningAccountStatus.invalid
        assert account.last_error

    @pytest.mark.asyncio
    async def test_captcha_failure_does_not_mark_account_invalid(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
        monkeypatch,
    ):
        monkeypatch.setattr(
            test_settings, "CAPSOLVER_API_KEY", SecretStr("test-capsolver-key")
        )
        carrier = await self._seed_account(db, admin_user, usdot="9530005")
        from fleetmule_core.integrations.starpoint.failures import (
            StarpointOperationError,
        )

        _patch_starpoint_login(
            monkeypatch, exc=StarpointOperationError(captcha_failed_failure())
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}/test-login",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["success"] is False
        assert body["category"] == "captcha_failed"

        account = await get_screening_account(db, carrier.id, "starpoint")
        # Never marked invalid for a portal/captcha issue — only the stored
        # last-known status persists, and last_error records what happened.
        assert account.status == ScreeningAccountStatus.unverified
        assert account.last_error

    @pytest.mark.asyncio
    async def test_portal_unavailable_does_not_mark_account_invalid(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
        monkeypatch,
    ):
        monkeypatch.setattr(
            test_settings, "CAPSOLVER_API_KEY", SecretStr("test-capsolver-key")
        )
        carrier = await self._seed_account(db, admin_user, usdot="9530006")
        from fleetmule_core.integrations.starpoint.failures import (
            StarpointOperationError,
        )

        _patch_starpoint_login(
            monkeypatch,
            exc=StarpointOperationError(
                portal_unavailable_failure(RuntimeError("boom"))
            ),
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}/test-login",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["success"] is False
        assert body["category"] == "portal_unavailable"

        account = await get_screening_account(db, carrier.id, "starpoint")
        assert account.status == ScreeningAccountStatus.unverified

    @pytest.mark.asyncio
    async def test_login_cooldown_returns_429_and_leaves_status_untouched(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
        monkeypatch,
    ):
        monkeypatch.setattr(
            test_settings, "CAPSOLVER_API_KEY", SecretStr("test-capsolver-key")
        )
        carrier = await self._seed_account(db, admin_user, usdot="9530007")
        from fleetmule_core.integrations.starpoint.failures import (
            StarpointOperationError,
        )

        _patch_starpoint_login(
            monkeypatch,
            exc=StarpointOperationError(
                login_cooldown_failure(retry_after_seconds=600)
            ),
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}/test-login",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 429

        account = await get_screening_account(db, carrier.id, "starpoint")
        # The circuit breaker never reached the portal — nothing recorded.
        assert account.status == ScreeningAccountStatus.unverified
        assert account.last_error is None


class TestScreeningAccountStatus:
    """GET .../status — the agent-safe status card."""

    @pytest.mark.asyncio
    async def test_status_not_configured_when_no_account(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9540001")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}/status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["configured"] is False
        assert body["status"] is None
        assert "password" not in body

    @pytest.mark.asyncio
    async def test_status_configured_true_when_verified(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9540002")
        account = await upsert_screening_account(
            db,
            client_id=carrier.id,
            provider="starpoint",
            account_number="12345",
            username="carrier_user",
            password="S3cretPass!",
            actor_id=admin_user.id,
        )
        from fleetmule_core.services.screening_account_service import (
            record_login_success,
        )

        await record_login_success(db, account)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/{_ACCOUNT_URL}/status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["configured"] is True
        assert body["status"] == "verified"
        assert body["suggested_action"] is None


class TestStarpointHubStatus:
    """The ``starpoint`` connector on GET .../integrations/hub-status."""

    @pytest.mark.asyncio
    async def test_hub_status_includes_starpoint_key(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9550001")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        connectors = {c["key"]: c for c in response.json()["connectors"]}
        assert "starpoint" in connectors
        # Never selected for anything on a brand-new carrier.
        assert connectors["starpoint"]["status"] == "not_connected"

    @pytest.mark.asyncio
    async def test_hub_status_selected_but_not_configured_needs_attention(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9550002")
        carrier.settings = {"default_providers": {"mvr": "starpoint"}}
        await carrier.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        connectors = {c["key"]: c for c in response.json()["connectors"]}
        assert connectors["starpoint"]["status"] == "needs_attention"
        assert connectors["starpoint"]["meta"]["selected_for"] == ["mvr"]
        assert "No Starpoint account" in connectors["starpoint"]["detail"]

    @pytest.mark.asyncio
    async def test_hub_status_selected_and_unverified_needs_attention(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9550003")
        carrier.settings = {"default_providers": {"mvr": "starpoint"}}
        await carrier.save(db)
        await upsert_screening_account(
            db,
            client_id=carrier.id,
            provider="starpoint",
            account_number="12345",
            username="carrier_user",
            password="S3cretPass!",
            actor_id=admin_user.id,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        connectors = {c["key"]: c for c in response.json()["connectors"]}
        assert connectors["starpoint"]["status"] == "needs_attention"
        assert "Test the Starpoint login" in connectors["starpoint"]["detail"]

    @pytest.mark.asyncio
    async def test_hub_status_selected_and_verified_connected(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9550004")
        carrier.settings = {"default_providers": {"mvr": "starpoint"}}
        await carrier.save(db)
        account = await upsert_screening_account(
            db,
            client_id=carrier.id,
            provider="starpoint",
            account_number="12345",
            username="carrier_user",
            password="S3cretPass!",
            actor_id=admin_user.id,
        )
        from fleetmule_core.services.screening_account_service import (
            record_login_success,
        )

        await record_login_success(db, account)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        connectors = {c["key"]: c for c in response.json()["connectors"]}
        assert connectors["starpoint"]["status"] == "connected"

    @pytest.mark.asyncio
    async def test_hub_status_never_auto_connected(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9550005")
        carrier.settings = {"default_providers": {"mvr": "starpoint"}}
        await carrier.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        connectors = {c["key"]: c for c in response.json()["connectors"]}
        assert connectors["starpoint"]["status"] != "auto_connected"
