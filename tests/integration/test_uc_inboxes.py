"""
Integration tests for UC inbox endpoints.

Endpoints tested:
  GET    /api/v1/unifiedchat/inboxes/
  POST   /api/v1/unifiedchat/inboxes/
  GET    /api/v1/unifiedchat/inboxes/{id}
  PATCH  /api/v1/unifiedchat/inboxes/{id}
  GET    /api/v1/unifiedchat/inboxes/{id}/channels/phone/ringcentral/status
"""

from datetime import timedelta
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from httpx import ASGITransport, AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import UcScope, get_carrier_ids, get_uc_carrier_scope, get_uc_db
from src.core.security import create_access_token, get_password_hash
from src.db import get_db
from src.main import app
from src.services.unifiedchat_service.inbox_channels import (
    CHANNEL_PHONE,
    set_channel_config,
    update_ringcentral_subscription_id,
)

BASE = "/api/v1/unifiedchat/inboxes"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, *, usdot: str = "9990001") -> Client:
    carrier = Client(
        name="Test Carrier",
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
    system_role: SystemRoleEnum = SystemRoleEnum.user,
    is_active: bool = True,
) -> User:
    user = User(
        email=email,
        first_name="Test",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=system_role,
        is_active=is_active,
    )
    await user.save(db)
    return user


def _token_for(user: User) -> str:
    return create_access_token(subject=user.id, expires_delta=timedelta(hours=24))


async def _assign_carrier_role(
    db: AsyncSession, user: User, carrier: Client, role_name: str
) -> None:
    """Assign a carrier-tier role to user on the given carrier."""
    result = await db.exec(select(CarrierRole).where(CarrierRole.name == role_name))
    role = result.one()
    db.add(
        UserCarrierRole(
            user_id=user.id,
            carrier_id=carrier.id,
            carrier_role_id=role.id,
        )
    )
    await db.commit()


async def _make_inbox(
    db: AsyncSession,
    *,
    name: str = "Test Inbox",
    carrier_id: int | None = None,
    inbox_type: UcInboxType = UcInboxType.custom,
) -> UcInbox:
    inbox = UcInbox(
        name=name,
        type=inbox_type,
        carrier_id=carrier_id,
    )
    await inbox.save(db)
    return inbox


# ---------------------------------------------------------------------------
# Fixture: uc_client (admin)
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def uc_client(db: AsyncSession, admin_user: User, admin_token: str):
    """AsyncClient with UC dependency overrides — logged in as admin."""

    async def override_get_db():
        yield db

    async def override_get_uc_db(request=None):
        yield db

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_uc_db] = override_get_uc_db

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac, admin_token

    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# TestListInboxes
# ---------------------------------------------------------------------------


class TestListInboxes:
    async def test_list_inboxes_returns_empty_list_for_admin(self, uc_client: tuple):
        """GET / with no inboxes returns an empty list for admin."""
        ac, token = uc_client
        response = await ac.get(
            BASE + "/", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        assert response.json() == []

    async def test_list_inboxes_admin_membership_only(
        self, uc_client: tuple, db: AsyncSession, admin_user: User
    ):
        """Even admin sees only inboxes for carriers they have explicit membership in."""
        ac, token = uc_client
        carrier = await _make_carrier(db, usdot="9990002")
        other_carrier = await _make_carrier(db, usdot="9990002b")

        # Admin only has membership in carrier (not other_carrier).
        await _assign_carrier_role(db, admin_user, carrier, "carrier_admin")

        await _make_inbox(db, name="Inbox A", carrier_id=carrier.id)
        await _make_inbox(db, name="Inbox B", carrier_id=other_carrier.id)

        response = await ac.get(
            BASE + "/", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        names = {d["name"] for d in response.json()}
        assert names == {"Inbox A"}

    async def test_list_inboxes_returns_empty_for_user_with_no_carriers(
        self, uc_client: tuple, db: AsyncSession
    ):
        """A non-admin user with no carrier memberships sees an empty list."""
        ac, _ = uc_client
        # Create an inbox that belongs to some carrier
        carrier = await _make_carrier(db, usdot="9990003")
        await _make_inbox(db, name="Invisible Inbox", carrier_id=carrier.id)

        # Non-admin user with no carrier memberships
        no_carrier_user = await _make_user(
            db, email="nocarrier@example.com", system_role=SystemRoleEnum.user
        )
        token = _token_for(no_carrier_user)

        async def override_get_db():
            yield db

        async def override_get_uc_db(request=None):
            yield db

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_uc_db] = override_get_uc_db

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac2:
            response = await ac2.get(
                BASE + "/", headers={"Authorization": f"Bearer {token}"}
            )
            assert response.status_code == 200
            assert response.json() == []

        app.dependency_overrides.clear()

    async def test_list_inboxes_non_admin_sees_own_carrier_inboxes(
        self, db: AsyncSession
    ):
        """A carrier-role user only sees inboxes belonging to their carrier."""
        carrier = await _make_carrier(db, usdot="9990004")
        other_carrier = await _make_carrier(db, usdot="9990005")

        await _make_inbox(db, name="My Inbox", carrier_id=carrier.id)
        await _make_inbox(db, name="Other Inbox", carrier_id=other_carrier.id)

        member = await _make_user(db, email="member@example.com")
        await _assign_carrier_role(db, member, carrier, "carrier_admin")
        token = _token_for(member)

        async def override_get_db():
            yield db

        async def override_get_uc_db(request=None):
            yield db

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_uc_db] = override_get_uc_db

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            response = await ac.get(
                BASE + "/", headers={"Authorization": f"Bearer {token}"}
            )
            assert response.status_code == 200
            data = response.json()
            assert len(data) == 1
            assert data[0]["name"] == "My Inbox"
            assert data[0]["carrier_id"] == carrier.id

        app.dependency_overrides.clear()

    async def test_list_inboxes_requires_auth(self):
        """GET / without a token returns 401."""
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            response = await ac.get(BASE + "/")
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# TestCreateInbox
# ---------------------------------------------------------------------------


class TestCreateInbox:
    async def test_create_inbox_without_carrier_id_returns_400(self, uc_client: tuple):
        """Creating an inbox without carrier_id returns 400 — all users need carrier_id."""
        ac, token = uc_client
        payload = {"name": "Platform Inbox"}
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 400
        assert "carrier_id" in response.json()["detail"].lower()

    async def test_create_inbox_admin_with_carrier_id(
        self, uc_client: tuple, db: AsyncSession, admin_user: User
    ):
        """Admin with carrier membership and inboxes.manage can create an inbox."""
        ac, token = uc_client
        carrier = await _make_carrier(db, usdot="9990006")
        # Admin must have explicit carrier_admin role (which has inboxes.manage)
        await _assign_carrier_role(db, admin_user, carrier, "carrier_admin")

        with patch(
            "src.api.v1.endpoints.uc_inboxes._provision_if_applicable",
            new_callable=AsyncMock,
        ):
            payload = {"name": "Carrier Inbox", "carrier_id": carrier.id}
            response = await ac.post(
                BASE + "/",
                json=payload,
                headers={"Authorization": f"Bearer {token}"},
            )
        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "Carrier Inbox"
        assert data["carrier_id"] == carrier.id

    async def test_create_inbox_non_admin_without_carrier_id_returns_400(
        self, db: AsyncSession
    ):
        """Non-admin must supply carrier_id; omitting it returns 400."""
        regular_user = await _make_user(db, email="nocarrier2@example.com")
        token = _token_for(regular_user)

        async def override_get_db():
            yield db

        async def override_get_uc_db(request=None):
            yield db

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_uc_db] = override_get_uc_db

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            response = await ac.post(
                BASE + "/",
                json={"name": "No Carrier Inbox"},
                headers={"Authorization": f"Bearer {token}"},
            )
            assert response.status_code == 400
            assert "carrier_id" in response.json()["detail"].lower()

        app.dependency_overrides.clear()

    async def test_create_inbox_non_admin_without_permission_returns_403(
        self, db: AsyncSession
    ):
        """Non-admin user without inboxes.manage permission gets 403."""
        carrier = await _make_carrier(db, usdot="9990007")

        # viewer role does not have inboxes.manage
        viewer = await _make_user(db, email="viewer@example.com")
        await _assign_carrier_role(db, viewer, carrier, "viewer")
        token = _token_for(viewer)

        async def override_get_db():
            yield db

        async def override_get_uc_db(request=None):
            yield db

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_uc_db] = override_get_uc_db

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            response = await ac.post(
                BASE + "/",
                json={"name": "Forbidden Inbox", "carrier_id": carrier.id},
                headers={"Authorization": f"Bearer {token}"},
            )
            assert response.status_code == 403

        app.dependency_overrides.clear()

    async def test_create_inbox_carrier_owner_with_permission_succeeds(
        self, db: AsyncSession
    ):
        """carrier_owner role has inboxes.manage and can create an inbox."""
        carrier = await _make_carrier(db, usdot="9990008")

        owner = await _make_user(db, email="owner@example.com")
        await _assign_carrier_role(db, owner, carrier, "carrier_owner")
        token = _token_for(owner)

        async def override_get_db():
            yield db

        async def override_get_uc_db(request=None):
            yield db

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_uc_db] = override_get_uc_db

        with patch(
            "src.api.v1.endpoints.uc_inboxes._provision_if_applicable",
            new_callable=AsyncMock,
        ):
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as ac:
                response = await ac.post(
                    BASE + "/",
                    json={"name": "Owner Inbox", "carrier_id": carrier.id},
                    headers={"Authorization": f"Bearer {token}"},
                )
                assert response.status_code == 201
                data = response.json()
                assert data["name"] == "Owner Inbox"
                assert data["carrier_id"] == carrier.id

        app.dependency_overrides.clear()

    async def test_create_inbox_returns_correct_schema_fields(
        self, uc_client: tuple, db: AsyncSession, admin_user: User
    ):
        """Created inbox response includes all expected schema fields."""
        ac, token = uc_client
        carrier = await _make_carrier(db, usdot="9990008b")
        await _assign_carrier_role(db, admin_user, carrier, "carrier_admin")

        with patch(
            "src.api.v1.endpoints.uc_inboxes._provision_if_applicable",
            new_callable=AsyncMock,
        ):
            payload = {
                "name": "Schema Test Inbox",
                "carrier_id": carrier.id,
                "greeting_enabled": True,
                "greeting_message": "Hello!",
                "enable_auto_assignment": False,
                "lock_to_single_conversation": True,
            }
            response = await ac.post(
                BASE + "/",
                json=payload,
                headers={"Authorization": f"Bearer {token}"},
            )
        assert response.status_code == 201
        data = response.json()
        assert data["id"] is not None
        assert data["name"] == "Schema Test Inbox"
        assert data["type"] == "custom"
        assert data["greeting_enabled"] is True
        assert data["enable_auto_assignment"] is False
        assert data["lock_to_single_conversation"] is True


# ---------------------------------------------------------------------------
# TestGetInbox
# ---------------------------------------------------------------------------


class TestGetInbox:
    async def test_get_inbox_success_as_admin(
        self, uc_client: tuple, db: AsyncSession, admin_user: User
    ):
        """GET /{id} returns the inbox when the admin has carrier membership."""
        ac, token = uc_client
        carrier = await _make_carrier(db, usdot="9990009")
        await _assign_carrier_role(db, admin_user, carrier, "carrier_admin")
        inbox = await _make_inbox(db, name="My Inbox", carrier_id=carrier.id)

        response = await ac.get(
            BASE + f"/{inbox.id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == inbox.id
        assert data["name"] == "My Inbox"
        assert data["carrier_id"] == carrier.id

    async def test_get_inbox_not_found_returns_404(self, uc_client: tuple):
        """GET /{id} returns 404 for a nonexistent inbox."""
        ac, token = uc_client
        response = await ac.get(
            BASE + "/99999",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404

    async def test_get_inbox_cross_tenant_returns_404(
        self, uc_client: tuple, db: AsyncSession
    ):
        """GET /{id} returns 404 (not 403) for an inbox outside the caller's scope."""
        ac, token = uc_client
        carrier_a = await _make_carrier(db, usdot="9990010")
        carrier_b = await _make_carrier(db, usdot="9990011")
        inbox_b = await _make_inbox(db, name="Inbox B", carrier_id=carrier_b.id)

        # Scope the caller to only carrier_a — inbox_b should be invisible.
        async def override_carrier_scope():
            return UcScope(carrier_ids=[carrier_a.id], include_null=False)

        app.dependency_overrides[get_uc_carrier_scope] = override_carrier_scope
        try:
            response = await ac.get(
                BASE + f"/{inbox_b.id}",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert response.status_code == 404
        finally:
            app.dependency_overrides.pop(get_uc_carrier_scope, None)

    async def test_get_inbox_non_admin_owns_carrier_succeeds(self, db: AsyncSession):
        """A carrier member can get their own carrier's inbox."""
        carrier = await _make_carrier(db, usdot="9990012")
        inbox = await _make_inbox(db, name="Member Inbox", carrier_id=carrier.id)

        member = await _make_user(db, email="member2@example.com")
        await _assign_carrier_role(db, member, carrier, "carrier_admin")
        token = _token_for(member)

        async def override_get_db():
            yield db

        async def override_get_uc_db(request=None):
            yield db

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_uc_db] = override_get_uc_db

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            response = await ac.get(
                BASE + f"/{inbox.id}",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert response.status_code == 200
            data = response.json()
            assert data["id"] == inbox.id

        app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# TestUpdateInbox
# ---------------------------------------------------------------------------


class TestUpdateInbox:
    async def test_update_inbox_name_as_admin(
        self, uc_client: tuple, db: AsyncSession, admin_user: User
    ):
        """PATCH /{id} updates the name of an inbox.

        Per RBAC v2 admins still need explicit `inboxes.manage` on the
        carrier — the endpoint no longer auto-bypasses for system roles.
        """
        ac, token = uc_client
        carrier = await _make_carrier(db, usdot="9990013")
        await _assign_carrier_role(db, admin_user, carrier, "carrier_owner")
        inbox = await _make_inbox(db, name="Old Name", carrier_id=carrier.id)

        response = await ac.patch(
            BASE + f"/{inbox.id}",
            json={"name": "New Name"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "New Name"
        assert data["id"] == inbox.id

    async def test_update_inbox_patch_fields(self, uc_client: tuple, db: AsyncSession):
        """PATCH /{id} updates only the provided fields and leaves others unchanged."""
        ac, token = uc_client
        inbox = await _make_inbox(db, name="Inbox To Patch", carrier_id=None)

        response = await ac.patch(
            BASE + f"/{inbox.id}",
            json={
                "greeting_enabled": True,
                "greeting_message": "Welcome!",
                "enable_auto_assignment": False,
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["greeting_enabled"] is True
        assert data["enable_auto_assignment"] is False
        # Name should be unchanged
        assert data["name"] == "Inbox To Patch"

    async def test_update_inbox_not_found_returns_404(self, uc_client: tuple):
        """PATCH /{id} returns 404 for a nonexistent inbox."""
        ac, token = uc_client
        response = await ac.patch(
            BASE + "/99999",
            json={"name": "Ghost"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404

    async def test_update_inbox_non_admin_cannot_reassign_carrier(
        self, db: AsyncSession
    ):
        """Non-admin user cannot move an inbox to a different carrier (403)."""
        carrier_a = await _make_carrier(db, usdot="9990014")
        carrier_b = await _make_carrier(db, usdot="9990015")
        inbox = await _make_inbox(db, name="Assignable Inbox", carrier_id=carrier_a.id)

        owner = await _make_user(db, email="owner2@example.com")
        await _assign_carrier_role(db, owner, carrier_a, "carrier_owner")
        token = _token_for(owner)

        async def override_get_db():
            yield db

        async def override_get_uc_db(request=None):
            yield db

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_uc_db] = override_get_uc_db

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            response = await ac.patch(
                BASE + f"/{inbox.id}",
                json={"carrier_id": carrier_b.id},
                headers={"Authorization": f"Bearer {token}"},
            )
            assert response.status_code == 403
            assert "carrier" in response.json()["detail"].lower()

        app.dependency_overrides.clear()

    async def test_update_inbox_non_admin_without_permission_returns_403(
        self, db: AsyncSession
    ):
        """Non-admin user without inboxes.manage cannot update an inbox."""
        carrier = await _make_carrier(db, usdot="9990016")
        inbox = await _make_inbox(db, name="Protected Inbox", carrier_id=carrier.id)

        viewer = await _make_user(db, email="viewer2@example.com")
        await _assign_carrier_role(db, viewer, carrier, "viewer")
        token = _token_for(viewer)

        async def override_get_db():
            yield db

        async def override_get_uc_db(request=None):
            yield db

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_uc_db] = override_get_uc_db

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            response = await ac.patch(
                BASE + f"/{inbox.id}",
                json={"name": "Sneaky Rename"},
                headers={"Authorization": f"Bearer {token}"},
            )
            assert response.status_code == 403

        app.dependency_overrides.clear()

    async def test_update_inbox_non_admin_cannot_update_primary_inbox(
        self, db: AsyncSession
    ):
        """Non-admin cannot update a primary inbox (carrier_id=None) — returns 404."""
        carrier = await _make_carrier(db, usdot="9990017")
        # Primary inbox: carrier_id is NULL
        primary_inbox = await _make_inbox(
            db, name="Primary Inbox", carrier_id=None, inbox_type=UcInboxType.primary
        )

        owner = await _make_user(db, email="owner3@example.com")
        await _assign_carrier_role(db, owner, carrier, "carrier_owner")
        token = _token_for(owner)

        async def override_get_db():
            yield db

        async def override_get_uc_db(request=None):
            yield db

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_uc_db] = override_get_uc_db

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            response = await ac.patch(
                BASE + f"/{primary_inbox.id}",
                json={"name": "Hijacked Primary"},
                headers={"Authorization": f"Bearer {token}"},
            )
            # Primary inboxes are 404 for non-admins — don't leak existence.
            assert response.status_code == 404

        app.dependency_overrides.clear()

    async def test_update_inbox_admin_cannot_reassign_carrier(
        self, uc_client: tuple, db: AsyncSession, admin_user: User
    ):
        """Carrier reassignment via PATCH is blocked uniformly — even an
        admin with `inboxes.manage` on both carriers cannot move an inbox
        between carriers (no admin bypass per RBAC v2)."""
        ac, token = uc_client
        carrier_a = await _make_carrier(db, usdot="9990018")
        carrier_b = await _make_carrier(db, usdot="9990019")
        await _assign_carrier_role(db, admin_user, carrier_a, "carrier_owner")
        await _assign_carrier_role(db, admin_user, carrier_b, "carrier_owner")
        inbox = await _make_inbox(db, name="Movable Inbox", carrier_id=carrier_a.id)

        with patch(
            "src.api.v1.endpoints.uc_inboxes._provision_if_applicable",
            new_callable=AsyncMock,
        ):
            response = await ac.patch(
                BASE + f"/{inbox.id}",
                json={"carrier_id": carrier_b.id},
                headers={"Authorization": f"Bearer {token}"},
            )
        assert response.status_code == 403
        assert "carrier" in response.json()["detail"].lower()


# ---------------------------------------------------------------------------
# TestMultipleInboxesPerCarrier
# ---------------------------------------------------------------------------


class TestMultipleInboxesPerCarrier:
    async def test_create_second_inbox_for_carrier_succeeds(
        self, uc_client: tuple, db: AsyncSession, admin_user: User
    ):
        """A carrier may have more than one custom inbox (the old
        one-per-carrier 409 guard was removed)."""
        ac, token = uc_client
        carrier = await _make_carrier(db, usdot="9990030")
        await _assign_carrier_role(db, admin_user, carrier, "carrier_owner")
        await _make_inbox(db, name="First Inbox", carrier_id=carrier.id)

        with patch(
            "src.api.v1.endpoints.uc_inboxes._provision_if_applicable",
            new_callable=AsyncMock,
        ):
            response = await ac.post(
                BASE + "/",
                json={"name": "Second Inbox", "carrier_id": carrier.id},
                headers={"Authorization": f"Bearer {token}"},
            )
        assert response.status_code == 201
        assert response.json()["name"] == "Second Inbox"

        result = await db.exec(select(UcInbox).where(UcInbox.carrier_id == carrier.id))
        assert len(list(result.all())) == 2


# ---------------------------------------------------------------------------
# TestDeleteInbox
# ---------------------------------------------------------------------------


class TestDeleteInbox:
    async def test_delete_inbox_as_owner_succeeds(self, db: AsyncSession):
        """carrier_owner (holds inboxes.manage) can delete a custom inbox."""
        carrier = await _make_carrier(db, usdot="9990031")
        owner = await _make_user(db, email="del-owner@example.com")
        await _assign_carrier_role(db, owner, carrier, "carrier_owner")
        token = _token_for(owner)
        inbox = await _make_inbox(db, name="Disposable", carrier_id=carrier.id)

        async def override_get_db():
            yield db

        async def override_get_uc_db(request=None):
            yield db

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_uc_db] = override_get_uc_db

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            response = await ac.delete(
                BASE + f"/{inbox.id}",
                headers={"Authorization": f"Bearer {token}"},
            )
        app.dependency_overrides.clear()

        assert response.status_code == 204
        assert await UcInbox.find(db, inbox.id) is None

    async def test_delete_inbox_releases_its_ringcentral_subscription(
        self, db: AsyncSession
    ):
        """The subscription delivers to this inbox's URL alone; left behind, it
        keeps RingCentral posting calls and texts to an inbox that is gone."""
        from unittest.mock import MagicMock

        from src.services.unifiedchat_service.inbox_channels import (
            update_ringcentral_subscription_id,
        )

        carrier = await _make_carrier(db, usdot="9990035")
        owner = await _make_user(db, email="del-rc-owner@example.com")
        await _assign_carrier_role(db, owner, carrier, "carrier_owner")
        inbox = await _make_inbox(db, name="RC line", carrier_id=carrier.id)
        update_ringcentral_subscription_id(inbox, "sub-123")
        await inbox.save(db)
        rc_service = MagicMock()
        rc_service.is_configured.return_value = True
        rc_service.delete_subscription = AsyncMock()

        async def override_get_uc_db(request=None):
            yield db

        app.dependency_overrides[get_db] = override_get_uc_db
        app.dependency_overrides[get_uc_db] = override_get_uc_db
        with patch(
            "src.services.unifiedchat_service.ringcentral_calls.subscription"
            ".get_ringcentral_service_for_inbox",
            return_value=rc_service,
        ):
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as ac:
                response = await ac.delete(
                    BASE + f"/{inbox.id}",
                    headers={"Authorization": f"Bearer {_token_for(owner)}"},
                )
        app.dependency_overrides.clear()

        assert response.status_code == 204
        rc_service.delete_subscription.assert_awaited_once_with("sub-123")

    async def test_delete_inbox_without_permission_returns_403(self, db: AsyncSession):
        """A viewer (no inboxes.manage) cannot delete an inbox."""
        carrier = await _make_carrier(db, usdot="9990032")
        viewer = await _make_user(db, email="del-viewer@example.com")
        await _assign_carrier_role(db, viewer, carrier, "viewer")
        token = _token_for(viewer)
        inbox = await _make_inbox(db, name="Protected", carrier_id=carrier.id)

        async def override_get_db():
            yield db

        async def override_get_uc_db(request=None):
            yield db

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_uc_db] = override_get_uc_db

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            response = await ac.delete(
                BASE + f"/{inbox.id}",
                headers={"Authorization": f"Bearer {token}"},
            )
        app.dependency_overrides.clear()

        assert response.status_code == 403
        assert await UcInbox.find(db, inbox.id) is not None

    async def test_delete_primary_inbox_is_rejected(
        self, uc_client: tuple, db: AsyncSession
    ):
        """The platform primary inbox (carrier_id IS NULL) cannot be deleted."""
        ac, token = uc_client
        primary = await _make_inbox(
            db,
            name="Primary",
            carrier_id=None,
            inbox_type=UcInboxType.primary,
        )

        response = await ac.delete(
            BASE + f"/{primary.id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 400
        assert await UcInbox.find(db, primary.id) is not None


# ---------------------------------------------------------------------------
# TestRingCentralConnectionStatus
# ---------------------------------------------------------------------------

_RC_PROVIDER = "src.services.unifiedchat_service.providers.ringcentral_provider"
_REAL_ASYNC_CLIENT = httpx.AsyncClient


def _ringcentral_answers(request: httpx.Request) -> httpx.Response:
    """RingCentral accepting the credentials and holding an active webhook."""
    if request.url.path == "/restapi/oauth/token":
        return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
    return httpx.Response(
        200,
        json={
            "id": "sub-1",
            "status": "Active",
            "expirationTime": "2026-10-20T12:00:00.000Z",
        },
    )


class TestRingCentralConnectionStatus:
    async def _get_status(self, db: AsyncSession, user: User, inbox_id: int):
        async def override_get_db():
            yield db

        async def override_get_uc_db(request=None):
            yield db

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_uc_db] = override_get_uc_db

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            with patch(
                f"{_RC_PROVIDER}.httpx.AsyncClient",
                lambda **_: _REAL_ASYNC_CLIENT(
                    transport=httpx.MockTransport(_ringcentral_answers)
                ),
            ):
                response = await ac.get(
                    BASE + f"/{inbox_id}/channels/phone/ringcentral/status",
                    headers={"Authorization": f"Bearer {_token_for(user)}"},
                )
        app.dependency_overrides.clear()
        return response

    async def test_status_as_owner_reports_a_live_connection(self, db: AsyncSession):
        """carrier_owner (holds inboxes.manage) sees what RingCentral answers."""
        carrier = await _make_carrier(db, usdot="9990041")
        owner = await _make_user(db, email="rc-owner@example.com")
        await _assign_carrier_role(db, owner, carrier, "carrier_owner")
        inbox = await _make_inbox(db, name="Dispatch", carrier_id=carrier.id)
        set_channel_config(
            inbox,
            CHANNEL_PHONE,
            {
                "provider": "ringcentral",
                "ringcentral_server_url": "https://rc.test",
                "ringcentral_client_id": "client-id",
                "ringcentral_client_secret": "client-secret",
                "ringcentral_jwt": "stored-jwt",
            },
        )
        update_ringcentral_subscription_id(inbox, "sub-1")
        await inbox.save(db)

        response = await self._get_status(db, owner, inbox.id)

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "connected"
        assert data["subscription_id"] == "sub-1"
        assert data["subscription_expires_at"] == "2026-10-20T12:00:00Z"
        assert data["checked_at"]

    async def test_status_without_ringcentral_settings_is_not_configured(
        self, db: AsyncSession
    ):
        carrier = await _make_carrier(db, usdot="9990042")
        owner = await _make_user(db, email="rc-empty@example.com")
        await _assign_carrier_role(db, owner, carrier, "carrier_owner")
        inbox = await _make_inbox(db, name="No phone", carrier_id=carrier.id)

        response = await self._get_status(db, owner, inbox.id)

        assert response.status_code == 200
        assert response.json()["status"] == "not_configured"

    async def test_status_without_permission_returns_403(self, db: AsyncSession):
        """A viewer (no inboxes.manage) cannot probe a carrier's connection."""
        carrier = await _make_carrier(db, usdot="9990043")
        viewer = await _make_user(db, email="rc-viewer@example.com")
        await _assign_carrier_role(db, viewer, carrier, "viewer")
        inbox = await _make_inbox(db, name="Protected", carrier_id=carrier.id)

        response = await self._get_status(db, viewer, inbox.id)

        assert response.status_code == 403

    async def test_status_not_found_returns_404(self, db: AsyncSession):
        user = await _make_user(db, email="rc-nobody@example.com")

        response = await self._get_status(db, user, 999999)

        assert response.status_code == 404
