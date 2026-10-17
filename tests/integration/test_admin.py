"""
Integration tests for admin endpoints (GET/POST/PATCH/DELETE /api/v1/admin/*).

Covers: user CRUD and user-client membership operations.  RBAC enforcement
(admin vs super_admin escalation rules, self-modification guards) is verified
throughout.

Note: test_admin_role_restrictions.py covers escalation edge-cases in depth;
this file focuses on the happy-path flows and the access-control boundaries
that are not already covered there.
"""

import re
import urllib.parse
from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.v1.endpoints.auth import limiter as _auth_limiter
from src.core.security import get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_user(
    db: AsyncSession,
    email: str,
    role: SystemRoleEnum = SystemRoleEnum.manager,
    *,
    first_name: str = "Test",
    last_name: str = "User",
    is_active: bool = True,
) -> User:
    user = User(
        email=email,
        first_name=first_name,
        last_name=last_name,
        hashed_password=get_password_hash("password123"),
        role=role,
        is_active=is_active,
    )
    await user.save(db)
    return user


async def _login(client: AsyncClient, email: str, password: str):
    return await client.post(
        "/api/v1/auth/login", data={"username": email, "password": password}
    )


def _reset_token_in(html: str) -> str:
    """The token in the reset link an email carries."""
    [quoted] = re.findall(r"/reset-password\?token=([^\"&<\s]+)", html)
    return urllib.parse.unquote(quoted)


async def _make_client(db: AsyncSession, name: str = "Test Carrier") -> Client:
    carrier = Client(
        name=name,
        usdot_number="9999999",
        driver_count=1,
        vehicle_count=1,
    )
    await carrier.save(db)
    return carrier


# ---------------------------------------------------------------------------
# TestAdminListUsers
# ---------------------------------------------------------------------------


class TestAdminListUsers:
    """GET /api/v1/admin/users"""

    @pytest.mark.asyncio
    async def test_list_users_as_admin_returns_200(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can list users and receives paginated results."""
        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "items" in data
        assert "total" in data

    @pytest.mark.asyncio
    async def test_list_users_as_super_admin_includes_super_admin_users(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin sees all users including super_admin rows."""
        another_super = await _make_user(
            db, "super2@example.com", SystemRoleEnum.super_admin
        )

        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        returned_emails = [u["email"] for u in data["items"]]
        assert another_super.email in returned_emails
        returned_roles = [u["role"] for u in data["items"]]
        assert "super_admin" in returned_roles

    @pytest.mark.asyncio
    async def test_list_users_as_admin_excludes_super_admin_role(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        super_admin_user: User,
    ):
        """Admin must not see super_admin users."""
        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        returned_roles = [u["role"] for u in data["items"]]
        assert "super_admin" not in returned_roles

    @pytest.mark.asyncio
    async def test_list_users_non_admin_returns_403(
        self,
        client: AsyncClient,
        test_user: User,
        test_token: str,
    ):
        """Manager (non-admin) gets 403."""
        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_list_users_unauthenticated_returns_401(
        self,
        client: AsyncClient,
    ):
        """Unauthenticated request returns 401."""
        response = await client.get("/api/v1/admin/users")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_list_users_response_shape(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Each user item exposes expected fields including has_google_login."""
        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        items = response.json()["items"]
        assert len(items) >= 1
        item = items[0]
        for field in (
            "id",
            "email",
            "first_name",
            "role",
            "is_active",
            "has_google_login",
            "has_telegram",
            "totp_enabled",
            "google_picture",
        ):
            assert field in item, f"Field '{field}' missing from response"

    @pytest.mark.asyncio
    async def test_list_users_search_matches_by_email(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """search filters case-insensitively across email."""
        target = await _make_user(db, "searchableneedle@example.com")
        await _make_user(db, "unrelatedhaystack@example.com")

        response = await client.get(
            "/api/v1/admin/users?search=SEARCHABLENEEDLE",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        emails = [u["email"] for u in data["items"]]
        assert target.email in emails
        assert all("unrelatedhaystack" not in e for e in emails)

    @pytest.mark.asyncio
    async def test_list_users_search_matches_by_first_or_last_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """search filters across first_name and last_name too."""
        target = await _make_user(
            db,
            "namesearch@example.com",
            first_name="Zephyrine",
            last_name="Quilmark",
        )

        response = await client.get(
            "/api/v1/admin/users?search=quilmark",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        emails = [u["email"] for u in data["items"]]
        assert target.email in emails

    @pytest.mark.asyncio
    async def test_list_users_search_no_match_returns_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A search term matching nothing returns an empty item list."""
        await _make_user(db, "someone@example.com")

        response = await client.get(
            "/api/v1/admin/users?search=zzz_no_such_user_zzz",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["items"] == []

    @pytest.mark.asyncio
    async def test_list_users_sort_by_last_active_at_orders_correctly(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """sort_by=last_active_at orders users by their last activity timestamp."""
        from datetime import UTC, datetime, timedelta

        older = await _make_user(db, "older_active@example.com")
        newer = await _make_user(db, "newer_active@example.com")
        now = datetime.now(UTC)
        older.last_active_at = now - timedelta(days=5)
        newer.last_active_at = now
        await older.save(db)
        await newer.save(db)

        response = await client.get(
            "/api/v1/admin/users?sort_by=last_active_at&sort_order=desc",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        emails = [u["email"] for u in data["items"]]
        assert emails.index(newer.email) < emails.index(older.email)


# ---------------------------------------------------------------------------
# TestAdminCreateUser
# ---------------------------------------------------------------------------


class TestAdminCreateUser:
    """POST /api/v1/admin/users"""

    @pytest.mark.asyncio
    async def test_create_user_as_admin_returns_200(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can create a user with a non-admin role."""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "newuser_create@example.com",
                "first_name": "New",
                "last_name": "User",
                "role": "user",
                "password": "SecurePassword123!",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["email"] == "newuser_create@example.com"
        assert data["role"] == "user"
        assert data["has_google_login"] is False

    @pytest.mark.asyncio
    async def test_create_user_duplicate_email_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creating a user with an email that already exists returns 409."""
        await _make_user(db, "duplicate@example.com")

        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "duplicate@example.com",
                "first_name": "Dup",
                "last_name": "User",
                "role": "user",
                "password": "SecurePassword123!",
            },
        )
        assert response.status_code == 409
        assert "already exists" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_create_user_admin_can_create_admin_role_returns_200(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Admin may create another admin; only super_admin is reserved."""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "peeradmin@example.com",
                "first_name": "Peer",
                "last_name": "Admin",
                "role": "admin",
                "password": "SecurePassword123!",
            },
        )
        assert response.status_code == 200
        assert response.json()["role"] == "admin"

    @pytest.mark.asyncio
    async def test_create_user_admin_cannot_create_super_admin_returns_403(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Admin cannot create a super_admin."""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "badrole@example.com",
                "first_name": "Bad",
                "last_name": "Role",
                "role": "super_admin",
                "password": "SecurePassword123!",
            },
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_create_user_super_admin_can_create_admin(
        self,
        client: AsyncClient,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin can create a user with the admin role."""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={
                "email": "newadmin_create@example.com",
                "first_name": "New",
                "last_name": "Admin",
                "role": "admin",
                "password": "SecurePassword123!",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["role"] == "admin"

    @pytest.mark.asyncio
    async def test_create_user_non_admin_returns_403(
        self,
        client: AsyncClient,
        test_user: User,
        test_token: str,
    ):
        """Manager (non-admin) cannot access create-user endpoint."""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "email": "noauth@example.com",
                "first_name": "No",
                "last_name": "Auth",
                "role": "user",
                "password": "SecurePassword123!",
            },
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_create_user_without_password_generates_one(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Omitting password causes the server to generate one (invite flow)."""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "nopwd@example.com",
                "first_name": "No",
                "last_name": "Pwd",
                "role": "user",
            },
        )
        assert response.status_code == 200
        assert response.json()["email"] == "nopwd@example.com"

    @pytest.mark.asyncio
    async def test_create_user_with_manager_role_returns_400(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """The retired 'manager' role can no longer be assigned via the API."""
        response = await client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "retired_manager@example.com",
                "first_name": "Retired",
                "last_name": "Manager",
                "role": "manager",
                "password": "SecurePassword123!",
            },
        )
        assert response.status_code == 400
        assert "retired" in response.json()["detail"]


# ---------------------------------------------------------------------------
# TestAdminUpdateUser
# ---------------------------------------------------------------------------


class TestAdminUpdateUser:
    """PATCH /api/v1/admin/users/{user_id}"""

    @pytest.mark.asyncio
    async def test_update_user_name_as_admin_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can update non-admin user's name."""
        target = await _make_user(db, "upd_name@example.com")

        response = await client.patch(
            f"/api/v1/admin/users/{target.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "Changed"},
        )
        assert response.status_code == 200
        assert response.json()["first_name"] == "Changed"

    @pytest.mark.asyncio
    async def test_update_user_deactivate_sets_is_active_false(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can deactivate a non-admin user via is_active=false."""
        target = await _make_user(db, "upd_deact@example.com")

        response = await client.patch(
            f"/api/v1/admin/users/{target.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_active": False},
        )
        assert response.status_code == 200
        assert response.json()["is_active"] is False

    @pytest.mark.asyncio
    async def test_update_user_role_to_manager_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The retired 'manager' role can no longer be assigned via PATCH."""
        target = await _make_user(db, "upd_to_manager@example.com", SystemRoleEnum.user)

        response = await client.patch(
            f"/api/v1/admin/users/{target.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"role": "manager"},
        )
        assert response.status_code == 400
        assert "retired" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_update_existing_manager_user_downgraded_to_user_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A currently-'manager' user can still be downgraded to another role."""
        target = await _make_user(
            db, "existing_manager@example.com", SystemRoleEnum.manager
        )

        response = await client.patch(
            f"/api/v1/admin/users/{target.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"role": "user"},
        )
        assert response.status_code == 200
        assert response.json()["role"] == "user"

    @pytest.mark.asyncio
    async def test_admin_cannot_change_own_role_returns_403(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Admin cannot change their own role (self-promotion guard)."""
        response = await client.patch(
            f"/api/v1/admin/users/{admin_user.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"role": "user"},
        )
        assert response.status_code == 403
        assert "own role" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_admin_cannot_modify_other_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin cannot modify another admin-level user."""
        other_admin = await _make_user(
            db, "other_admin_mod@example.com", SystemRoleEnum.admin
        )

        response = await client.patch(
            f"/api/v1/admin/users/{other_admin.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "Hacked"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_cannot_deactivate_super_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Even super_admin cannot deactivate another super_admin."""
        other_super = await _make_user(
            db, "deact_super@example.com", SystemRoleEnum.super_admin
        )

        response = await client.patch(
            f"/api/v1/admin/users/{other_super.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
            json={"is_active": False},
        )
        assert response.status_code == 403
        assert "super_admin" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_update_nonexistent_user_returns_404(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH on a missing user returns 404."""
        response = await client.patch(
            "/api/v1/admin/users/999999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "Ghost"},
        )
        assert response.status_code == 404


# ---------------------------------------------------------------------------
# TestAdminDeleteUser
# ---------------------------------------------------------------------------


class TestAdminDeleteUser:
    """DELETE /api/v1/admin/users/{user_id}  (soft delete)"""

    @pytest.mark.asyncio
    async def test_soft_delete_as_admin_deactivates_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Soft-delete deactivates the user and returns a message."""
        target = await _make_user(db, "softdel@example.com")

        response = await client.delete(
            f"/api/v1/admin/users/{target.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json()["message"] == "User deactivated"

        refreshed = await db.get(User, target.id)
        assert refreshed is not None
        assert refreshed.is_active is False

    @pytest.mark.asyncio
    async def test_cannot_delete_self_returns_403(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Admin cannot soft-delete themselves."""
        response = await client.delete(
            f"/api/v1/admin/users/{admin_user.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403
        assert "yourself" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_cannot_delete_super_admin_returns_403(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
        super_admin_user: User,
    ):
        """Cannot soft-delete a super_admin user."""
        response = await client.delete(
            f"/api/v1/admin/users/{super_admin_user.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403
        assert "super_admin" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_non_admin_delete_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Manager (non-admin) cannot access the delete endpoint."""
        target = await _make_user(db, "nonadmin_del@example.com")

        response = await client.delete(
            f"/api/v1/admin/users/{target.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403


# ---------------------------------------------------------------------------
# TestAdminHardDelete
# ---------------------------------------------------------------------------


class TestAdminHardDelete:
    """POST /api/v1/admin/users/{user_id}/hard-delete"""

    @pytest.mark.asyncio
    async def test_hard_delete_as_super_admin_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin can permanently delete a non-admin user."""
        target = await _make_user(db, "hardel_ok@example.com")
        target_id = target.id

        response = await client.post(
            f"/api/v1/admin/users/{target_id}/hard-delete",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        assert "permanently deleted" in response.json()["message"]

        gone = await db.get(User, target_id)
        assert gone is None

    @pytest.mark.asyncio
    async def test_admin_cannot_hard_delete_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin (non-super_admin) gets 403 on hard-delete."""
        target = await _make_user(db, "hardel_noadm@example.com")

        response = await client.post(
            f"/api/v1/admin/users/{target.id}/hard-delete",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403
        assert "super admins" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_cannot_hard_delete_self_returns_403(
        self,
        client: AsyncClient,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin cannot hard-delete themselves."""
        response = await client.post(
            f"/api/v1/admin/users/{super_admin_user.id}/hard-delete",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 403
        assert "yourself" in response.json()["detail"]


# ---------------------------------------------------------------------------
# TestAdminResetPassword
# ---------------------------------------------------------------------------


class TestAdminResetPassword:
    """POST /api/v1/admin/users/{user_id}/reset-password

    Emails a single-use link; the admin never sets or learns a password
    (CASA 1.1.2, ENG-1069).
    """

    @pytest.fixture(autouse=True)
    def _reset_auth_rate_limiter(self):
        # The auth router's limiter is module-level; these tests sign in.
        _auth_limiter.reset()
        yield
        _auth_limiter.reset()

    @pytest.mark.asyncio
    async def test_reset_emails_a_single_use_link_and_ends_the_old_password(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
    ):
        target = await _make_user(db, "resetpwd@example.com")
        email_service = MagicMock()

        with patch(
            "fleetmule_core.integrations.email.get_email_service",
            return_value=email_service,
        ):
            response = await client.post(
                f"/api/v1/admin/users/{target.id}/reset-password",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        detail = response.json()["detail"]
        assert "resetpwd@example.com" in detail
        assert f"{test_settings.PASSWORD_RESET_TOKEN_EXPIRE_MINUTES} minutes" in detail

        # The old password stopped working with the reset, not with the link.
        assert (await _login(client, target.email, "password123")).status_code == 401

        email_service.send_notification_email.assert_called_once()
        sent = email_service.send_notification_email.call_args.kwargs
        assert sent["to"] == "resetpwd@example.com"
        assert sent["unsubscribable"] is False
        assert "administrator reset the password" in sent["html"]
        assert "password123" not in sent["html"]
        token = _reset_token_in(sent["html"])

        chosen = await client.post(
            "/api/v1/auth/reset-password",
            json={"token": token, "new_password": "Chosen-by-them-7"},
        )
        assert chosen.status_code == 200
        login = await _login(client, target.email, "Chosen-by-them-7")
        assert login.status_code == 200

        again = await client.post(
            "/api/v1/auth/reset-password",
            json={"token": token, "new_password": "Second-try-pass-8"},
        )
        assert again.status_code == 400

    @pytest.mark.asyncio
    async def test_a_password_sent_with_the_reset_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The old contract took ``new_password``; a client still sending one
        is told, not answered 200 over a password nobody set."""
        target = await _make_user(db, "resetpwd-legacy@example.com")
        before = target.hashed_password

        with patch(
            "src.api.v1.endpoints.admin.send_password_reset_email", autospec=True
        ) as send_email:
            response = await client.post(
                f"/api/v1/admin/users/{target.id}/reset-password",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"new_password": "NewSecurePassword123!"},
            )

        assert response.status_code == 400
        assert "reset link" in response.json()["detail"]
        await db.refresh(target)
        assert target.hashed_password == before
        send_email.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", [b"{}", b"null", b"  "])
    async def test_an_empty_body_from_a_generic_client_still_resets(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        body: bytes,
    ):
        target = await _make_user(db, "resetpwd-empty@example.com")

        with patch(
            "src.api.v1.endpoints.admin.send_password_reset_email", autospec=True
        ) as send_email:
            response = await client.post(
                f"/api/v1/admin/users/{target.id}/reset-password",
                headers={
                    "Authorization": f"Bearer {admin_token}",
                    "Content-Type": "application/json",
                },
                content=body,
            )

        assert response.status_code == 200
        send_email.assert_called_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", [b"not json", b"[]", b'{"note": "x"}'])
    async def test_any_other_body_is_still_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        body: bytes,
    ):
        target = await _make_user(db, "resetpwd-other@example.com")
        before = target.hashed_password

        with patch(
            "src.api.v1.endpoints.admin.send_password_reset_email", autospec=True
        ) as send_email:
            response = await client.post(
                f"/api/v1/admin/users/{target.id}/reset-password",
                headers={
                    "Authorization": f"Bearer {admin_token}",
                    "Content-Type": "application/json",
                },
                content=body,
            )

        assert response.status_code == 400
        await db.refresh(target)
        assert target.hashed_password == before
        send_email.assert_not_called()

    @pytest.mark.asyncio
    async def test_reset_is_refused_while_reset_links_are_switched_off(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """/auth/reset-password is off too, so the link could not be opened."""
        from src.settings import get_settings

        monkeypatch.setattr(get_settings(), "PASSWORD_RESET_ENABLED", False)
        target = await _make_user(db, "resetpwd-off@example.com")
        before = target.hashed_password

        with patch(
            "src.api.v1.endpoints.admin.send_password_reset_email", autospec=True
        ) as send_email:
            response = await client.post(
                f"/api/v1/admin/users/{target.id}/reset-password",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 409
        await db.refresh(target)
        assert target.hashed_password == before
        send_email.assert_not_called()

    @pytest.mark.asyncio
    async def test_reset_is_refused_for_a_deactivated_account(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """/auth/reset-password refuses a deactivated account, so the link
        would not open; the account keeps its password."""
        target = await _make_user(db, "resetpwd-inactive@example.com", is_active=False)
        before = target.hashed_password

        with patch(
            "src.api.v1.endpoints.admin.send_password_reset_email", autospec=True
        ) as send_email:
            response = await client.post(
                f"/api/v1/admin/users/{target.id}/reset-password",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 409
        await db.refresh(target)
        assert target.hashed_password == before
        send_email.assert_not_called()

    @pytest.mark.asyncio
    async def test_admin_cannot_reset_admin_password_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin cannot reset another admin's password."""
        other_admin = await _make_user(
            db, "other_admin_pwd@example.com", SystemRoleEnum.admin
        )

        response = await client.post(
            f"/api/v1/admin/users/{other_admin.id}/reset-password",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403
        assert "admin-level" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_super_admin_can_reset_any_password(
        self,
        client: AsyncClient,
        admin_user: User,
        super_admin_token: str,
        super_admin_user: User,
    ):
        """super_admin can reset an admin's password."""
        response = await client.post(
            f"/api/v1/admin/users/{admin_user.id}/reset-password",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_reset_password_nonexistent_user_returns_404(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 404 when target user does not exist."""
        response = await client.post(
            "/api/v1/admin/users/999999/reset-password",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404


# ---------------------------------------------------------------------------
# TestAdminUserClients
# ---------------------------------------------------------------------------


class TestAdminUserClients:
    """GET/POST/DELETE /api/v1/admin/users/{user_id}/clients"""

    @pytest.mark.asyncio
    async def test_list_user_clients_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can list a user's client memberships."""
        target = await _make_user(db, "uclist@example.com")
        carrier = await _make_client(db, "UCList Carrier")

        membership = UserClientMembership(
            user_id=target.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await membership.save(db)

        response = await client.get(
            f"/api/v1/admin/users/{target.id}/clients",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["client_id"] == carrier.id
        assert data[0]["user_id"] == target.id

    @pytest.mark.asyncio
    async def test_list_user_clients_empty_for_new_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """New user with no memberships returns an empty list."""
        target = await _make_user(db, "ucempty@example.com")

        response = await client.get(
            f"/api/v1/admin/users/{target.id}/clients",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_assign_user_to_client_returns_201(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can assign a user to a client, returns 201 with membership list."""
        target = await _make_user(db, "ucassign@example.com")
        carrier = await _make_client(db, "UCAssign Carrier")

        response = await client.post(
            f"/api/v1/admin/users/{target.id}/clients",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"client_ids": [carrier.id], "access_scope": "full"},
        )
        assert response.status_code == 201
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["client_id"] == carrier.id
        assert data[0]["access_scope"] == "full"

    @pytest.mark.asyncio
    async def test_assign_user_to_nonexistent_client_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Assigning to a client that does not exist returns 404."""
        target = await _make_user(db, "ucbadclient@example.com")

        response = await client.post(
            f"/api/v1/admin/users/{target.id}/clients",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"client_ids": [999999], "access_scope": "full"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_assign_duplicate_membership_is_idempotent(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Assigning a user to a client they already belong to is idempotent."""
        target = await _make_user(db, "ucdup@example.com")
        carrier = await _make_client(db, "UCDup Carrier")

        existing = UserClientMembership(
            user_id=target.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await existing.save(db)

        response = await client.post(
            f"/api/v1/admin/users/{target.id}/clients",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"client_ids": [carrier.id], "access_scope": "full"},
        )
        assert response.status_code == 201
        data = response.json()
        # Should still be exactly one membership
        assert len(data) == 1

    @pytest.mark.asyncio
    async def test_remove_user_from_client_returns_204(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can remove a user's membership from a client."""
        target = await _make_user(db, "ucremove@example.com")
        carrier = await _make_client(db, "UCRemove Carrier")

        membership = UserClientMembership(
            user_id=target.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await membership.save(db)

        response = await client.delete(
            f"/api/v1/admin/users/{target.id}/clients/{carrier.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 204
        assert response.content == b""

    @pytest.mark.asyncio
    async def test_remove_nonexistent_membership_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Removing a membership that does not exist returns 404."""
        target = await _make_user(db, "ucno_membership@example.com")

        response = await client.delete(
            f"/api/v1/admin/users/{target.id}/clients/999999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404
        assert "Membership not found" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_list_user_clients_nonexistent_user_returns_404(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
    ):
        """Listing clients for a non-existent user returns 404."""
        response = await client.get(
            "/api/v1/admin/users/999999/clients",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404
