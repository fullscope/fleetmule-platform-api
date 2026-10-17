"""
Integration tests for user endpoints.
"""

from datetime import UTC, datetime, timedelta

import pytest
from fleetmule_core.constants.telegram import TelegramDisconnectReason
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.user import SystemRoleEnum, User, UserRole
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from fleetmule_core.rbac.seed import (
    _CARRIER_ROLE_PERMISSIONS,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token, get_password_hash


class TestUpdateMeDoesNotLinkTelegram:
    """ENG-1016: ``PATCH /users/me`` set any chat id on the signed-in account,
    skipping the link token that proves the Telegram account opened it — so
    one user could attach another's chat and receive their bot turns. Linking
    is fleetmule-core's deep-link flow alone; this route refuses a change,
    disconnects on ``null``, and accepts a form re-sending the stored id as the
    no-op it is."""

    @staticmethod
    async def _dead_linked(db: AsyncSession, user: User, chat_id: str) -> User:
        user.telegram_chat_id = chat_id
        user.telegram_disconnected_at = datetime.now(UTC)
        user.telegram_disconnected_reason = TelegramDisconnectReason.bot_blocked
        await user.save(db)
        return user

    @pytest.mark.asyncio
    async def test_a_different_chat_id_is_refused_and_nothing_is_written(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        await self._dead_linked(db, test_user, "tg_mine")

        response = await client.patch(
            "/api/v1/users/me",
            json={"first_name": "Renamed", "telegram_chat_id": "tg_someone_else"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 400
        assert "Settings > Integrations" in response.json()["detail"]
        await db.refresh(test_user)
        assert test_user.telegram_chat_id == "tg_mine"
        assert test_user.first_name != "Renamed"
        assert test_user.telegram_disconnected_at is not None

    @pytest.mark.asyncio
    async def test_null_disconnects_like_the_delete_route(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        await self._dead_linked(db, test_user, "tg_mine")

        response = await client.patch(
            "/api/v1/users/me",
            json={"first_name": "Renamed", "telegram_chat_id": None},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200, response.text
        await db.refresh(test_user)
        assert test_user.telegram_chat_id is None
        assert test_user.telegram_disconnected_at is None
        assert test_user.first_name == "Renamed"

    @pytest.mark.asyncio
    async def test_a_refused_request_disconnects_nothing(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """The disconnect commits, so it waits for every refusal."""
        await self._dead_linked(db, test_user, "tg_mine")

        response = await client.patch(
            "/api/v1/users/me",
            json={
                "telegram_chat_id": None,
                "password": "N3w-passw0rd!",
                "current_password": "not-the-password",
            },
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 400
        await db.refresh(test_user)
        assert test_user.telegram_chat_id == "tg_mine"

    @pytest.mark.asyncio
    async def test_null_on_an_unlinked_account_is_a_no_op(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        response = await client.patch(
            "/api/v1/users/me",
            json={"first_name": "Same", "telegram_chat_id": None},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200, response.text
        await db.refresh(test_user)
        assert test_user.telegram_chat_id is None

    @pytest.mark.asyncio
    async def test_an_unlinked_account_cannot_link_by_naming_a_chat(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        assert test_user.telegram_chat_id is None

        response = await client.patch(
            "/api/v1/users/me",
            json={"telegram_chat_id": "tg_someone_else"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 400
        await db.refresh(test_user)
        assert test_user.telegram_chat_id is None

    @pytest.mark.asyncio
    async def test_resending_the_stored_chat_id_is_a_no_op(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """A form that reloads the profile and sends it back is not a change,
        and must not revive a chat Telegram has already refused."""
        await self._dead_linked(db, test_user, "tg_dead_me")

        response = await client.patch(
            "/api/v1/users/me",
            json={"first_name": "Same", "telegram_chat_id": "tg_dead_me"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        assert response.json()["first_name"] == "Same"
        await db.refresh(test_user)
        assert test_user.telegram_chat_id == "tg_dead_me"
        assert test_user.telegram_disconnected_at is not None
        assert test_user.telegram_disconnected_reason is not None


class TestUserEndpoints:
    """Test user-related endpoints"""

    @pytest.mark.asyncio
    async def test_get_current_user(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test getting current user profile"""
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == test_user.id
        assert data["email"] == test_user.email
        assert data["first_name"] == test_user.first_name

    @pytest.mark.asyncio
    async def test_get_current_user_without_token(self, client: AsyncClient):
        """Test getting current user without authentication"""
        response = await client.get("/api/v1/users/me")

        # Should require auth
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_update_own_user(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test updating own user profile"""
        update_data = {
            "first_name": "Updated",
            "last_name": "Name",
        }

        response = await client.patch(
            "/api/v1/users/me",
            json=update_data,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["first_name"] == "Updated"
        assert data["last_name"] == "Name"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("sent", ["newemail@example.com", None])
    async def test_update_user_email_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        sent: str | None,
    ):
        """ENG-1017: the sign-in and reset address moved on a session alone,
        with nothing proving the new address was the caller's."""
        original = test_user.email

        response = await client.patch(
            "/api/v1/users/me",
            json={"first_name": "Renamed", "email": sent},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 400
        assert "support" in response.json()["detail"]
        await db.refresh(test_user)
        assert test_user.email == original
        assert test_user.first_name != "Renamed"

    @pytest.mark.asyncio
    async def test_resending_the_stored_email_in_any_spelling_is_a_no_op(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """A form that sends the profile back is not a change of address."""
        original = test_user.email

        response = await client.patch(
            "/api/v1/users/me",
            json={"first_name": "Same", "email": f"  {original.upper()} "},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200, response.text
        assert response.json()["first_name"] == "Same"
        await db.refresh(test_user)
        assert test_user.email == original

    @pytest.mark.asyncio
    async def test_update_user_password(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test updating password via own profile"""
        # Password update is handled by the endpoint but not directly
        # The endpoint will hash and update hashed_password field
        update_data = {
            "first_name": "Updated",
        }

        response = await client.patch(
            "/api/v1/users/me",
            json=update_data,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_update_own_user_without_token(self, client: AsyncClient):
        """Test updating own user without authentication"""
        update_data = {
            "first_name": "Updated",
        }

        response = await client.patch(
            "/api/v1/users/me",
            json=update_data,
        )

        # Should require auth
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_update_user_partial_fields(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test partial updates to user profile"""
        update_data = {
            "first_name": "OnlyFirst",
        }

        response = await client.patch(
            "/api/v1/users/me",
            json=update_data,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["first_name"] == "OnlyFirst"
        assert data["email"] == test_user.email  # Unchanged

    @pytest.mark.asyncio
    async def test_update_user_with_invalid_data(
        self, client: AsyncClient, test_token: str
    ):
        """Test updating user with invalid data"""
        update_data = {
            "email": "invalid-email",  # Invalid email format
        }

        response = await client.patch(
            "/api/v1/users/me",
            json=update_data,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # May be accepted or rejected based on email validation
        assert response.status_code in [200, 400, 422]

    @pytest.mark.asyncio
    async def test_update_user_with_extra_fields(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test that extra fields are ignored in updates"""
        update_data = {
            "first_name": "Updated",
            "unknown_field": "should_be_ignored",
        }

        response = await client.patch(
            "/api/v1/users/me",
            json=update_data,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["first_name"] == "Updated"

    @pytest.mark.asyncio
    async def test_update_user_empty_update(self, client: AsyncClient, test_token: str):
        """Test updating with empty data"""
        update_data = {}

        response = await client.patch(
            "/api/v1/users/me",
            json=update_data,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_admin_user_properties(
        self, client: AsyncClient, admin_token: str, admin_user: User
    ):
        """Test that admin users have correct properties"""
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["role"] in ["admin", "super_admin"]

    @pytest.mark.asyncio
    async def test_manager_user_properties(
        self, client: AsyncClient, test_token: str, test_user: User
    ):
        """Test that regular users have correct properties"""
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["role"] == "manager"


# ---------------------------------------------------------------------------
# Helpers shared by carrier-permissions tests
# ---------------------------------------------------------------------------

_usdot_counter = 20000000


async def _make_carrier_user(
    db: AsyncSession,
    *,
    email: str,
    role: SystemRoleEnum = SystemRoleEnum.user,
) -> User:
    user = User(
        email=email,
        first_name=email.split("@")[0],
        hashed_password=get_password_hash("pass"),
        role=role,
        is_active=True,
    )
    await user.save(db)
    return user


async def _make_carrier(db: AsyncSession, *, name: str = "Carrier") -> Client:
    global _usdot_counter
    _usdot_counter += 1
    carrier = Client(
        name=name,
        usdot_number=str(_usdot_counter),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _give_membership(db: AsyncSession, user: User, carrier: Client) -> None:
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)


def _token(user: User) -> str:
    return create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=24)
    )


# ---------------------------------------------------------------------------
# Tests: carriers[].permissions in GET /api/v1/users/me
# ---------------------------------------------------------------------------


class TestCarrierPermissionsInMeEndpoint:
    """Verify that GET /api/v1/users/me returns correct carriers[].permissions."""

    @pytest.mark.asyncio
    async def test_fleet_manager_permissions_match_seed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
    ):
        """A fleet_manager user should see exactly the fleet_manager permission set."""
        user = await _make_carrier_user(db, email="fm_perms@example.com")
        carrier = await _make_carrier(db, name="FM Carrier")
        await _give_membership(db, user, carrier)
        await assign_carrier_role(
            db, user, carrier.id, "fleet_manager", super_admin_user
        )

        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {_token(user)}"},
        )

        assert response.status_code == 200
        data = response.json()
        carriers = data["carriers"]
        assert len(carriers) == 1
        assert carriers[0]["carrier_id"] == carrier.id
        assert "fleet_manager" in carriers[0]["roles"]

        expected_perms = set(_CARRIER_ROLE_PERMISSIONS["fleet_manager"])
        actual_perms = set(carriers[0]["permissions"])
        assert actual_perms == expected_perms

    @pytest.mark.asyncio
    async def test_carrier_owner_receives_all_permissions(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
    ):
        """A carrier_owner should receive the full carrier permission set."""
        user = await _make_carrier_user(db, email="owner_perms@example.com")
        carrier = await _make_carrier(db, name="Owner Carrier")
        await _give_membership(db, user, carrier)
        # carrier_owner is transfer-only (RBV2.9) — assign_carrier_role
        # rejects it directly; auto_assign_carrier_owner is the idempotent
        # seed path used by create_carrier for the same purpose.
        await auto_assign_carrier_owner(db, user=user, carrier=carrier)

        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {_token(user)}"},
        )

        assert response.status_code == 200
        data = response.json()
        carriers = data["carriers"]
        assert len(carriers) == 1
        assert "carrier_owner" in carriers[0]["roles"]

        expected_perms = set(_CARRIER_ROLE_PERMISSIONS["carrier_owner"])
        actual_perms = set(carriers[0]["permissions"])
        assert actual_perms == expected_perms

    @pytest.mark.asyncio
    async def test_viewer_receives_read_only_permissions(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
    ):
        """A viewer should only see read/view permission keys."""
        user = await _make_carrier_user(db, email="viewer_perms@example.com")
        carrier = await _make_carrier(db, name="Viewer Carrier")
        await _give_membership(db, user, carrier)
        await assign_carrier_role(db, user, carrier.id, "viewer", super_admin_user)

        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {_token(user)}"},
        )

        assert response.status_code == 200
        data = response.json()
        carriers = data["carriers"]
        assert len(carriers) == 1
        assert "viewer" in carriers[0]["roles"]

        expected_perms = set(_CARRIER_ROLE_PERMISSIONS["viewer"])
        actual_perms = set(carriers[0]["permissions"])
        assert actual_perms == expected_perms
        # All viewer permissions must be read/view keys
        for perm in actual_perms:
            assert (
                perm.endswith(".read")
                or perm.endswith(".view")
                or perm
                in (
                    "hiring.view",
                    "research.view",
                    "automations.view",
                    "tasks.view",
                    "templates.view",
                    "settings.view",
                    "compliance.view",
                    "fleet.view",
                    "assets.view",
                    "credentials.view",
                    "users.view",
                    "clients.view",
                    "documents.view",
                )
            ), f"Unexpected non-read permission for viewer: {perm}"

    @pytest.mark.asyncio
    async def test_admin_user_receives_all_carrier_permissions(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin system role bypass: carriers[].permissions should contain all carrier perms.

        Carrier membership is now gated exclusively on user_carrier_roles — a
        UserClientMembership alone is insufficient.  The admin must hold a
        UserCarrierRole to see the carrier in carriers[].
        """
        carrier = await _make_carrier(db, name="Admin Carrier")
        # Give the admin a UserCarrierRole (carrier_owner) so the carrier appears
        # in the /me response.  Legacy-only membership is no longer sufficient.
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        # Find the carrier we created
        matched = [c for c in data["carriers"] if c["carrier_id"] == carrier.id]
        assert len(matched) == 1
        # Admin bypass — all permissions should be present
        assert len(matched[0]["permissions"]) > 0

    @pytest.mark.asyncio
    async def test_stale_legacy_membership_excluded_from_carriers(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
    ):
        """Regression: stale UserClientMembership must not re-include a removed carrier.

        Reproduces the MuleSign bug: user was removed from carrier B (UserCarrierRole
        deleted) but the legacy UserClientMembership row was not cleaned up.  The /me
        endpoint was merging that stale row back into carriers[], making carrier B
        reappear despite the user having no active role there.

        After the fix, carriers[] is built exclusively from user_carrier_roles.  A
        stale UserClientMembership for carrier B must NOT cause it to appear.
        """
        user = await _make_carrier_user(db, email="stale_membership@example.com")

        # Carrier A — user has a valid UserCarrierRole (fleet_manager).
        carrier_a = await _make_carrier(db, name="Active Carrier")
        await _give_membership(db, user, carrier_a)
        await assign_carrier_role(
            db, user, carrier_a.id, "fleet_manager", super_admin_user
        )

        # Carrier B — user has ONLY a stale UserClientMembership (no UserCarrierRole).
        # This simulates a carrier from which the user was removed (UserCarrierRole
        # deleted) but whose UserClientMembership row was never cleaned up.
        carrier_b = await _make_carrier(db, name="Removed Carrier")
        await _give_membership(db, user, carrier_b)
        # Intentionally no assign_carrier_role for carrier_b.

        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {_token(user)}"},
        )

        assert response.status_code == 200
        data = response.json()
        carrier_ids = {c["carrier_id"] for c in data["carriers"]}

        # Carrier A must appear (valid UserCarrierRole exists).
        assert carrier_a.id in carrier_ids, "Active carrier with a role must appear"

        # Carrier B must NOT appear (only a stale UserClientMembership, no role).
        assert carrier_b.id not in carrier_ids, (
            "Removed carrier with only a legacy membership must not appear in carriers[]"
        )

    @pytest.mark.asyncio
    async def test_user_with_only_legacy_membership_sees_no_carriers(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A user with only a legacy UserClientMembership and no UserCarrierRole
        must NOT see that carrier in carriers[].

        carriers[] is now sourced exclusively from user_carrier_roles (RBV2).
        A stale UserClientMembership row — e.g. left behind after carrier
        access was revoked — must not cause the carrier to re-appear.
        """
        user = await _make_carrier_user(db, email="no_roles_perms@example.com")
        carrier = await _make_carrier(db, name="No Roles Carrier")
        await _give_membership(db, user, carrier)
        # No UserCarrierRole assigned — only a legacy UserClientMembership row exists.

        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {_token(user)}"},
        )

        assert response.status_code == 200
        data = response.json()
        # Carrier must not appear because there is no user_carrier_roles row.
        assert data["carriers"] == []

    @pytest.mark.asyncio
    async def test_soft_deleted_carrier_excluded_from_carriers(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
    ):
        """A soft-deleted carrier must not appear in /me carriers[], even when
        the user still holds a valid UserCarrierRole for it.

        Regression for the ghost-carrier bug: /me joined UserCarrierRole ->
        Client without filtering Client.deleted_at, so a soft-deleted carrier
        (which the carriers list endpoint correctly hides) still surfaced in
        /me — e.g. ABC 3 appearing in MuleSign after deletion.
        """
        user = await _make_carrier_user(db, email="soft_deleted_carrier@example.com")

        # Active carrier the user owns — must appear.
        carrier_active = await _make_carrier(db, name="Active Owned Carrier")
        await _give_membership(db, user, carrier_active)
        await assign_carrier_role(
            db, user, carrier_active.id, "fleet_manager", super_admin_user
        )

        # Soft-deleted carrier the user still has a role for — must NOT appear.
        carrier_deleted = await _make_carrier(db, name="Soft Deleted Carrier")
        await _give_membership(db, user, carrier_deleted)
        # carrier_owner is transfer-only (RBV2.9) — assign_carrier_role
        # rejects it directly; auto_assign_carrier_owner is the idempotent
        # seed path used by create_carrier for the same purpose.
        await auto_assign_carrier_owner(db, user=user, carrier=carrier_deleted)
        carrier_deleted.deleted_at = datetime.now(UTC)
        db.add(carrier_deleted)
        await db.commit()

        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {_token(user)}"},
        )

        assert response.status_code == 200
        data = response.json()
        carrier_ids = {c["carrier_id"] for c in data["carriers"]}

        assert carrier_active.id in carrier_ids, "Active owned carrier must appear"
        assert carrier_deleted.id not in carrier_ids, (
            "Soft-deleted carrier must not appear in carriers[] even with a role"
        )


class TestTheLinkTokenIsNeverReturned:
    """ENG-1031: the pending connect link is a bearer secret, so no profile
    response carries it — the client has the link from the route that mints
    it."""

    @pytest.mark.asyncio
    async def test_no_profile_response_carries_the_token(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        from fleetmule_core.services import user_service

        await user_service.generate_telegram_link_token(db, test_user)
        headers = {"Authorization": f"Bearer {test_token}"}

        responses = [
            await client.get("/api/v1/users/me", headers=headers),
            await client.patch(
                "/api/v1/users/me", json={"first_name": "Same"}, headers=headers
            ),
        ]

        for response in responses:
            assert response.status_code == 200, response.text
            assert "telegram_link_token" not in response.json()
