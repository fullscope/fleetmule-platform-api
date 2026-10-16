"""
Integration tests for UC contacts endpoints.

Endpoints tested:
  GET    /api/v1/unifiedchat/contacts/
  POST   /api/v1/unifiedchat/contacts/
  GET    /api/v1/unifiedchat/contacts/{id}
  PATCH  /api/v1/unifiedchat/contacts/{id}
  DELETE /api/v1/unifiedchat/contacts/{id}
"""

from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import ASGITransport, AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import (
    UcScope,
    get_carrier_ids,
    get_uc_carrier_scope,
    get_uc_db,
    get_uc_dispatcher,
)
from src.core.security import create_access_token, get_password_hash
from src.db import get_db
from src.db.models import (
    UcContact,
    UcContactInbox,
    UcConversation,
    UcInbox,
    UcMessage,
)
from src.main import app

BASE = "/api/v1/unifiedchat/contacts"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, *, usdot: str = "8880001") -> Client:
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
    system_role: SystemRoleEnum = SystemRoleEnum.admin,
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


async def _make_contact(
    db: AsyncSession,
    *,
    name: str = "Test Contact",
    carrier_id: int | None = None,
    email: str | None = "contact@example.com",
    phone_number: str | None = "+15551234567",
    is_guest: bool = False,
    is_blocked: bool = False,
) -> UcContact:
    contact = UcContact(
        name=name,
        carrier_id=carrier_id,
        email=email,
        phone_number=phone_number,
        is_guest=is_guest,
        is_blocked=is_blocked,
    )
    await contact.save(db)
    return contact


async def _assign_carrier_admin(db: AsyncSession, user: User, carrier: Client) -> None:
    """Give `user` the `carrier_admin` role on `carrier` (grants
    `contacts.delete` among others — see fleetmule_core.rbac.seed)."""
    from fleetmule_core.models.carrier_role import CarrierRole
    from fleetmule_core.models.user_carrier_role import UserCarrierRole

    result = await db.exec(
        select(CarrierRole).where(CarrierRole.name == "carrier_admin")
    )
    role = result.one()
    db.add(
        UserCarrierRole(
            user_id=user.id,
            carrier_id=carrier.id,
            carrier_role_id=role.id,
        )
    )
    await db.commit()


async def _make_driver(db: AsyncSession, *, client_id: int) -> Driver:
    driver = Driver(
        first_name="John",
        last_name="Driver",
        client_id=client_id,
        email="driver@example.com",
        phone="+15559876543",
    )
    await driver.save(db)
    return driver


# ---------------------------------------------------------------------------
# Fixture: uc_client (admin with dispatcher mock)
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def uc_client(db: AsyncSession, admin_user: User, admin_token: str):
    """AsyncClient with UC dependency overrides — logged in as admin.

    The admin user is given a *permissive* UC carrier scope (all carriers
    currently in the db at request time).  In production every user — admins
    included — must hold an explicit ``user_carrier_roles`` row, but the CRUD
    tests below are orthogonal to that policy; pre-assigning the admin to
    every carrier created in a test would just be ceremony.  Tests that
    specifically assert the membership-only policy override
    ``get_uc_carrier_scope`` themselves to a narrower set.
    """
    mock_dispatcher = AsyncMock()
    mock_dispatcher.dispatch = AsyncMock()

    async def override_get_db():
        yield db

    async def override_get_uc_db(request=None):
        yield db

    async def override_get_uc_dispatcher(request=None):
        return mock_dispatcher

    async def override_carrier_scope():
        result = await db.exec(select(Client.id))
        return UcScope(carrier_ids=list(result.all()), include_null=True)

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_uc_db] = override_get_uc_db
    app.dependency_overrides[get_uc_dispatcher] = override_get_uc_dispatcher
    app.dependency_overrides[get_uc_carrier_scope] = override_carrier_scope

    # The permissive scope above stands in for real role rows, which the
    # write check reads; it has its own tests in test_uc_inbox_permissions.py.
    with patch(
        "src.api.v1.endpoints.uc_contacts.assert_can_act_on_contacts",
        new=AsyncMock(),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            yield ac, mock_dispatcher, admin_token

    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# TestListContacts
# ---------------------------------------------------------------------------


class TestListContacts:
    async def test_list_contacts_returns_empty_when_no_contacts(self, uc_client: tuple):
        """GET / returns an empty list when no contacts exist."""
        ac, _, token = uc_client
        response = await ac.get(
            BASE + "/", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        assert response.json() == []

    async def test_list_contacts_admin_sees_member_and_null_carrier(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Admin sees contacts for member carriers AND ``carrier_id IS NULL``
        (platform primary inbox).  Non-admins do not see the NULL rows."""
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8880002")
        await _make_contact(db, name="Contact A", carrier_id=carrier.id)
        await _make_contact(
            db, name="Contact B", carrier_id=None, email="b@example.com"
        )

        response = await ac.get(
            BASE + "/", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        names = {row["name"] for row in response.json()}
        assert names == {"Contact A", "Contact B"}

    async def test_list_contacts_excludes_blocked_by_default(
        self, uc_client: tuple, db: AsyncSession
    ):
        """GET / excludes blocked contacts unless is_blocked=true is passed."""
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8880003")
        await _make_contact(
            db, name="Visible", carrier_id=carrier.id, email="vis@example.com"
        )
        await _make_contact(
            db,
            name="Blocked",
            carrier_id=carrier.id,
            email="blocked@example.com",
            is_blocked=True,
        )

        response = await ac.get(
            BASE + "/", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["name"] == "Visible"

    async def test_list_contacts_filter_is_blocked_true(
        self, uc_client: tuple, db: AsyncSession
    ):
        """GET /?is_blocked=true returns only blocked contacts."""
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8880004")
        await _make_contact(
            db, name="Active", carrier_id=carrier.id, email="active@example.com"
        )
        await _make_contact(
            db,
            name="Blocked",
            carrier_id=carrier.id,
            email="blocked2@example.com",
            is_blocked=True,
        )

        response = await ac.get(
            BASE + "/?is_blocked=true", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["name"] == "Blocked"
        assert data[0]["is_blocked"] is True

    async def test_list_contacts_filter_contact_type_client(
        self, uc_client: tuple, db: AsyncSession
    ):
        """GET /?contact_type=client returns only client-type contacts."""
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8880005")
        driver = await _make_driver(db, client_id=carrier.id)

        # Client contact: has carrier_id, no driver_id, not guest
        await _make_contact(
            db,
            name="Client Contact",
            carrier_id=carrier.id,
            email="client@example.com",
            is_guest=False,
        )
        # Driver contact: has driver_id
        driver_contact = UcContact(
            name="Driver Contact",
            carrier_id=carrier.id,
            driver_id=driver.id,
            email="drv@example.com",
            is_guest=False,
            is_blocked=False,
        )
        await driver_contact.save(db)
        # Guest contact
        await _make_contact(
            db,
            name="Guest Contact",
            carrier_id=carrier.id,
            email="guest@example.com",
            is_guest=True,
        )

        response = await ac.get(
            BASE + "/?contact_type=client",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["name"] == "Client Contact"

    async def test_list_contacts_filter_contact_type_driver(
        self, uc_client: tuple, db: AsyncSession
    ):
        """GET /?contact_type=driver returns only driver-linked contacts."""
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8880006")
        driver = await _make_driver(db, client_id=carrier.id)

        await _make_contact(
            db,
            name="Client Contact",
            carrier_id=carrier.id,
            email="cl@example.com",
        )
        driver_contact = UcContact(
            name="Driver Contact",
            carrier_id=carrier.id,
            driver_id=driver.id,
            email="dr@example.com",
            is_guest=False,
            is_blocked=False,
        )
        await driver_contact.save(db)

        response = await ac.get(
            BASE + "/?contact_type=driver",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["driver_id"] == driver.id

    async def test_list_contacts_filter_contact_type_guest(
        self, uc_client: tuple, db: AsyncSession
    ):
        """GET /?contact_type=guest returns only guest contacts."""
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8880007")
        await _make_contact(
            db, name="Regular", carrier_id=carrier.id, email="reg@example.com"
        )
        await _make_contact(
            db,
            name="Guest",
            carrier_id=carrier.id,
            email="gst@example.com",
            is_guest=True,
        )

        response = await ac.get(
            BASE + "/?contact_type=guest",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["is_guest"] is True

    async def test_list_contacts_search_by_name(
        self, uc_client: tuple, db: AsyncSession
    ):
        """GET /?search= filters contacts by name (case-insensitive)."""
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8880008")
        await _make_contact(
            db, name="Alice Smith", carrier_id=carrier.id, email="alice@example.com"
        )
        await _make_contact(
            db, name="Bob Jones", carrier_id=carrier.id, email="bob@example.com"
        )

        response = await ac.get(
            BASE + "/?search=alice",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["name"] == "Alice Smith"

    async def test_list_contacts_requires_auth(self):
        """GET / without a token returns 401."""
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            response = await ac.get(BASE + "/")
        assert response.status_code == 401

    async def test_list_contacts_non_admin_scoped_to_own_carrier(
        self, db: AsyncSession
    ):
        """A non-admin user only sees contacts belonging to their carrier."""
        from fleetmule_core.models.carrier_role import CarrierRole
        from fleetmule_core.models.user_carrier_role import UserCarrierRole
        from sqlmodel import select

        carrier_a = await _make_carrier(db, usdot="8880009")
        carrier_b = await _make_carrier(db, usdot="8880010")
        await _make_contact(
            db, name="Mine", carrier_id=carrier_a.id, email="mine@example.com"
        )
        await _make_contact(
            db, name="Theirs", carrier_id=carrier_b.id, email="theirs@example.com"
        )

        member = await _make_user(
            db,
            email="member_contacts@example.com",
            system_role=SystemRoleEnum.user,
        )
        result = await db.exec(
            select(CarrierRole).where(CarrierRole.name == "carrier_admin")
        )
        role = result.one()
        db.add(
            UserCarrierRole(
                user_id=member.id,
                carrier_id=carrier_a.id,
                carrier_role_id=role.id,
            )
        )
        await db.commit()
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
            assert data[0]["name"] == "Mine"

        app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# TestCreateContact
# ---------------------------------------------------------------------------


class TestCreateContact:
    async def test_create_contact_with_valid_carrier_id(
        self, uc_client: tuple, db: AsyncSession
    ):
        """POST / creates a contact successfully when carrier_id exists."""
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8880011")
        payload = {
            "contact_type": "client",
            "carrier_id": carrier.id,
            "name": "New Contact",
            "email": "new@example.com",
            "phone_number": "+15550001111",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "New Contact"
        assert data["carrier_id"] == carrier.id
        assert data["is_guest"] is False
        assert data["id"] is not None

    async def test_create_contact_returns_403_for_carrier_id_out_of_scope(
        self, uc_client: tuple
    ):
        """POST / returns 403 when the carrier_id is outside the caller's scope.

        The scope check fires before the existence lookup so we don't leak
        existence of carriers the caller has no membership in.  This applies
        equally to genuinely non-existent carrier ids.
        """
        ac, _, token = uc_client
        payload = {
            "contact_type": "client",
            "carrier_id": 99999,
            "name": "Ghost Contact",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 403

    async def test_create_contact_with_valid_driver_id(
        self, uc_client: tuple, db: AsyncSession
    ):
        """POST / creates a driver-type contact when driver_id exists."""
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8880012")
        driver = await _make_driver(db, client_id=carrier.id)
        payload = {
            "contact_type": "driver",
            "driver_id": driver.id,
            "name": "Driver Contact",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 201
        data = response.json()
        assert data["driver_id"] == driver.id
        assert data["is_guest"] is False

    async def test_create_contact_returns_404_for_invalid_driver_id(
        self, uc_client: tuple
    ):
        """POST / returns 404 when the referenced driver_id does not exist."""
        ac, _, token = uc_client
        payload = {
            "contact_type": "driver",
            "driver_id": 99999,
            "name": "Phantom Driver",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404
        assert "driver" in response.json()["detail"].lower()

    async def test_create_contact_requires_carrier_id_for_client_type(
        self, uc_client: tuple
    ):
        """POST / returns 422 when contact_type=client but carrier_id is missing."""
        ac, _, token = uc_client
        payload = {
            "contact_type": "client",
            "name": "No Carrier",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 422

    async def test_create_contact_requires_driver_id_for_driver_type(
        self, uc_client: tuple
    ):
        """POST / returns 422 when contact_type=driver but driver_id is missing."""
        ac, _, token = uc_client
        payload = {
            "contact_type": "driver",
            "name": "No Driver",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 422

    async def test_create_contact_non_admin_cannot_access_other_carrier(
        self, db: AsyncSession
    ):
        """POST / returns 403 when a non-admin specifies a carrier outside their scope."""
        from fleetmule_core.models.carrier_role import CarrierRole
        from fleetmule_core.models.user_carrier_role import UserCarrierRole
        from sqlmodel import select

        my_carrier = await _make_carrier(db, usdot="8880013")
        other_carrier = await _make_carrier(db, usdot="8880014")

        member = await _make_user(
            db, email="member_create@example.com", system_role=SystemRoleEnum.user
        )
        result = await db.exec(
            select(CarrierRole).where(CarrierRole.name == "carrier_admin")
        )
        role = result.one()
        db.add(
            UserCarrierRole(
                user_id=member.id,
                carrier_id=my_carrier.id,
                carrier_role_id=role.id,
            )
        )
        await db.commit()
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
            response = await ac.post(
                BASE + "/",
                json={
                    "contact_type": "client",
                    "carrier_id": other_carrier.id,
                    "name": "Sneaky",
                },
                headers={"Authorization": f"Bearer {token}"},
            )
            assert response.status_code == 403

        app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# TestCreateContactDedupe — admin POST / dedupes on (carrier, driver_id) and
# on (carrier, email-or-phone). On a match the endpoint returns 200 with the
# updated existing row instead of inserting a duplicate.
# ---------------------------------------------------------------------------


class TestCreateContactDedupe:
    async def test_reuses_existing_contact_for_same_driver(
        self, uc_client: tuple, db: AsyncSession
    ):
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8881001")
        driver = await _make_driver(db, client_id=carrier.id)
        existing = UcContact(
            carrier_id=carrier.id,
            driver_id=driver.id,
            name="Pre-existing",
            email="old@example.com",
            is_guest=False,
        )
        await existing.save(db)

        payload = {
            "contact_type": "driver",
            "carrier_id": carrier.id,
            "driver_id": driver.id,
            "email": "new@example.com",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["id"] == existing.id
        assert body["email"] == "new@example.com"

    async def test_reuses_existing_contact_by_email_for_client_type(
        self, uc_client: tuple, db: AsyncSession
    ):
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8881002")
        existing = UcContact(
            carrier_id=carrier.id,
            email="dup@example.com",
            name="Original",
            is_guest=False,
        )
        await existing.save(db)

        payload = {
            "contact_type": "client",
            "carrier_id": carrier.id,
            "email": "dup@example.com",
            "name": "Updated",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["id"] == existing.id
        assert body["name"] == "Updated"

    async def test_reuses_existing_contact_by_phone_match(
        self, uc_client: tuple, db: AsyncSession
    ):
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8881003")
        existing = UcContact(
            carrier_id=carrier.id,
            phone_number="+15555550100",
            is_guest=False,
        )
        await existing.save(db)

        payload = {
            "contact_type": "client",
            "carrier_id": carrier.id,
            "phone_number": "5555550100",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        assert response.json()["id"] == existing.id

    async def test_create_new_when_no_match_returns_201(
        self, uc_client: tuple, db: AsyncSession
    ):
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8881004")
        payload = {
            "contact_type": "client",
            "carrier_id": carrier.id,
            "email": "fresh@example.com",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 201

    async def test_driver_record_backfills_missing_email_and_phone_on_create(
        self, uc_client: tuple, db: AsyncSession
    ):
        """When the admin attaches a driver without supplying contact details,
        the driver's email and phone are written onto the new contact so
        future lookups by either channel resolve here."""
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8881005")
        driver = await _make_driver(db, client_id=carrier.id)
        # Driver fixture seeds email="driver@example.com", phone="+15559876543"

        payload = {
            "contact_type": "driver",
            "carrier_id": carrier.id,
            "driver_id": driver.id,
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 201
        body = response.json()
        assert body["email"] == "driver@example.com"
        assert body["phone_number"] == "+15559876543"

    async def test_driver_dedupe_wins_when_email_differs(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Existing contact matched by driver_id but with a different email
        is reused (driver_id is the dominant dedupe key) and its email gets
        overwritten by the admin's input."""
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8881006")
        driver = await _make_driver(db, client_id=carrier.id)
        existing = UcContact(
            carrier_id=carrier.id,
            driver_id=driver.id,
            email="legacy@example.com",
            is_guest=False,
        )
        await existing.save(db)

        payload = {
            "contact_type": "driver",
            "carrier_id": carrier.id,
            "driver_id": driver.id,
            "email": "preferred@example.com",
        }
        response = await ac.post(
            BASE + "/",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["id"] == existing.id
        assert body["email"] == "preferred@example.com"


# ---------------------------------------------------------------------------
# TestGetContact
# ---------------------------------------------------------------------------


class TestGetContact:
    async def test_get_contact_success(self, uc_client: tuple, db: AsyncSession):
        """GET /{id} returns the contact for an admin."""
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8880015")
        contact = await _make_contact(
            db, name="My Contact", carrier_id=carrier.id, email="my@example.com"
        )

        response = await ac.get(
            BASE + f"/{contact.id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == contact.id
        assert data["name"] == "My Contact"
        assert data["carrier_id"] == carrier.id

    async def test_get_contact_not_found_returns_404(self, uc_client: tuple):
        """GET /{id} returns 404 for a nonexistent contact."""
        ac, _, token = uc_client
        response = await ac.get(
            BASE + "/99999",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404

    async def test_get_contact_cross_tenant_returns_403(
        self, uc_client: tuple, db: AsyncSession
    ):
        """GET /{id} returns 403 when carrier_scope excludes the contact's carrier."""
        ac, _, token = uc_client
        carrier_a = await _make_carrier(db, usdot="8880016")
        carrier_b = await _make_carrier(db, usdot="8880017")
        contact_b = await _make_contact(
            db, name="Other Contact", carrier_id=carrier_b.id, email="other@example.com"
        )

        async def override_carrier_scope():
            return UcScope(carrier_ids=[carrier_a.id], include_null=False)

        app.dependency_overrides[get_uc_carrier_scope] = override_carrier_scope
        try:
            response = await ac.get(
                BASE + f"/{contact_b.id}",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert response.status_code == 403
        finally:
            app.dependency_overrides.pop(get_uc_carrier_scope, None)

    async def test_get_contact_returns_correct_schema_fields(
        self, uc_client: tuple, db: AsyncSession
    ):
        """GET /{id} response includes all expected ContactRead fields."""
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8880018")
        contact = await _make_contact(
            db,
            name="Schema Contact",
            carrier_id=carrier.id,
            email="schema@example.com",
            phone_number="+15550002222",
        )

        response = await ac.get(
            BASE + f"/{contact.id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "id" in data
        assert "carrier_id" in data
        assert "driver_id" in data
        assert "name" in data
        assert "email" in data
        assert "phone_number" in data
        assert "is_blocked" in data
        assert "is_guest" in data
        assert "created_at" in data


# ---------------------------------------------------------------------------
# TestUpdateContact
# ---------------------------------------------------------------------------


class TestUpdateContact:
    async def test_update_contact_patch_name(self, uc_client: tuple, db: AsyncSession):
        """PATCH /{id} updates the name field."""
        ac, mock_dispatcher, token = uc_client
        carrier = await _make_carrier(db, usdot="8880019")
        contact = await _make_contact(
            db, name="Old Name", carrier_id=carrier.id, email="patch@example.com"
        )

        response = await ac.patch(
            BASE + f"/{contact.id}",
            json={"name": "New Name"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "New Name"
        assert data["id"] == contact.id
        mock_dispatcher.dispatch.assert_called_once()

    async def test_update_contact_patch_email(self, uc_client: tuple, db: AsyncSession):
        """PATCH /{id} updates the email field without touching other fields."""
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8880020")
        contact = await _make_contact(
            db,
            name="Unchanged Name",
            carrier_id=carrier.id,
            email="old@example.com",
        )

        response = await ac.patch(
            BASE + f"/{contact.id}",
            json={"email": "new@example.com"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["email"] == "new@example.com"
        assert data["name"] == "Unchanged Name"

    async def test_update_contact_not_found_returns_404(self, uc_client: tuple):
        """PATCH /{id} returns 404 for a nonexistent contact."""
        ac, _, token = uc_client
        response = await ac.patch(
            BASE + "/99999",
            json={"name": "Ghost"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404

    async def test_update_contact_cross_tenant_returns_403(
        self, uc_client: tuple, db: AsyncSession
    ):
        """PATCH /{id} returns 403 when carrier_scope excludes the contact's carrier."""
        ac, _, token = uc_client
        carrier_a = await _make_carrier(db, usdot="8880021")
        carrier_b = await _make_carrier(db, usdot="8880022")
        contact_b = await _make_contact(
            db,
            name="Other Contact",
            carrier_id=carrier_b.id,
            email="ct@example.com",
        )

        async def override_carrier_scope():
            return UcScope(carrier_ids=[carrier_a.id], include_null=False)

        app.dependency_overrides[get_uc_carrier_scope] = override_carrier_scope
        try:
            response = await ac.patch(
                BASE + f"/{contact_b.id}",
                json={"name": "Hijacked"},
                headers={"Authorization": f"Bearer {token}"},
            )
            assert response.status_code == 403
        finally:
            app.dependency_overrides.pop(get_uc_carrier_scope, None)

    async def test_update_contact_new_carrier_id_not_found_returns_404(
        self, uc_client: tuple, db: AsyncSession
    ):
        """PATCH /{id} returns 404 when reassigning to a nonexistent carrier_id."""
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8880023")
        contact = await _make_contact(
            db, name="Reassignable", carrier_id=carrier.id, email="reas@example.com"
        )

        response = await ac.patch(
            BASE + f"/{contact.id}",
            json={"carrier_id": 99999},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404

    async def test_update_contact_new_driver_id_not_found_returns_404(
        self, uc_client: tuple, db: AsyncSession
    ):
        """PATCH /{id} returns 404 when assigning a nonexistent driver_id."""
        ac, _, token = uc_client
        carrier = await _make_carrier(db, usdot="8880024")
        contact = await _make_contact(
            db, name="No Driver", carrier_id=carrier.id, email="nodrv@example.com"
        )

        response = await ac.patch(
            BASE + f"/{contact.id}",
            json={"driver_id": 99999},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404

    async def test_update_contact_auto_populates_name_from_new_carrier(
        self, uc_client: tuple, db: AsyncSession
    ):
        """PATCH /{id} auto-populates name from the new carrier when name is unset."""
        ac, _, token = uc_client
        original_carrier = await _make_carrier(db, usdot="8880025")
        new_carrier = Client(
            name="Big Trucking Co",
            usdot_number="8880026",
            driver_count=0,
            vehicle_count=0,
        )
        await new_carrier.save(db)
        await _make_inbox(db, carrier_id=new_carrier.id, name="New Carrier Inbox")

        # Contact without a name
        contact = UcContact(
            carrier_id=original_carrier.id,
            email="noname@example.com",
            is_guest=False,
            is_blocked=False,
        )
        await contact.save(db)

        response = await ac.patch(
            BASE + f"/{contact.id}",
            json={"carrier_id": new_carrier.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["carrier_id"] == new_carrier.id
        assert data["name"] == "Big Trucking Co"

    async def test_update_contact_assigning_carrier_moves_conversation_to_carrier_inbox(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Reassigning a contact to a carrier moves its existing conversation
        and messages onto the carrier's inbox so a callback from that carrier
        reuses the thread instead of starting a new one.

        The contact starts with ``carrier_id=NULL`` (guest on the platform
        primary inbox) which is accessible only to admin/super_admin.
        """
        from fleetmule_core.models.uc_inbox import UcInboxType

        ac, _, token = uc_client

        primary_inbox = UcInbox(
            name="Fleetmule Platform",
            type=UcInboxType.primary,
            carrier_id=None,
            phone_number="+15550000001",
        )
        await primary_inbox.save(db)

        carrier = await _make_carrier(db, usdot="8880030")
        carrier_inbox = await _make_inbox(
            db, carrier_id=carrier.id, name="Carrier Inbox"
        )

        contact = await _make_contact(
            db,
            name="Caller",
            carrier_id=None,
            email=None,
            phone_number="+15555550100",
        )
        link = UcContactInbox(
            contact_id=contact.id,
            inbox_id=primary_inbox.id,
            source_id="+15555550100",
        )
        await link.save(db)

        conv = await _make_conversation(
            db,
            inbox_id=primary_inbox.id,
            contact_id=contact.id,
            carrier_id=None,
        )
        msg = UcMessage(
            conversation_id=conv.id,
            inbox_id=primary_inbox.id,
            carrier_id=None,
            contact_id=contact.id,
            message_type="incoming",
            content="Incoming call from +15555550100",
            content_type="voice_call",
            channel_type="phone_call",
            status="pending",
            source_id="CA-test-sid",
        )
        await msg.save(db)

        response = await ac.patch(
            BASE + f"/{contact.id}",
            json={"carrier_id": carrier.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200

        await db.refresh(conv)
        await db.refresh(msg)
        assert conv.carrier_id == carrier.id
        assert conv.inbox_id == carrier_inbox.id
        assert msg.carrier_id == carrier.id
        assert msg.inbox_id == carrier_inbox.id

        ci_rows = (
            await db.exec(
                select(UcContactInbox).where(UcContactInbox.contact_id == contact.id)
            )
        ).all()
        carrier_links = [ci for ci in ci_rows if ci.inbox_id == carrier_inbox.id]
        assert len(carrier_links) == 1
        assert carrier_links[0].source_id == "+15555550100"

    async def test_update_contact_assign_carrier_without_inbox_returns_503(
        self, uc_client: tuple, db: AsyncSession
    ):
        """Reassignment fails fast with 503 when the target carrier has no inbox."""
        ac, _, token = uc_client
        original_carrier = await _make_carrier(db, usdot="8880031")
        new_carrier = Client(
            name="Carrier With No Inbox",
            usdot_number="8880032",
            driver_count=0,
            vehicle_count=0,
        )
        await new_carrier.save(db)

        contact = await _make_contact(
            db, name="Reassign", carrier_id=original_carrier.id
        )

        response = await ac.patch(
            BASE + f"/{contact.id}",
            json={"carrier_id": new_carrier.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 503

    async def test_update_contact_primary_guest_routes_to_system_default_inbox(
        self, uc_client: tuple, db: AsyncSession
    ):
        """A guest that reached us on the platform primary (system-default)
        number is routed to the carrier inbox flagged
        ``phone.use_system_default`` — not an arbitrary sibling inbox (e.g. one
        on its own RingCentral number)."""
        from fleetmule_core.models.uc_inbox import UcInboxType

        ac, _, token = uc_client

        primary_inbox = UcInbox(
            name="Fleetmule Platform",
            type=UcInboxType.primary,
            carrier_id=None,
            phone_number="+15550000002",
        )
        await primary_inbox.save(db)

        carrier = await _make_carrier(db, usdot="8880040")
        # Sibling inbox on the carrier's own number — created first so the old
        # ``.limit(1)`` (id order) would have wrongly picked it.
        ringcentral_inbox = UcInbox(
            carrier_id=carrier.id,
            name="RingCentral Inbox",
            phone_number="+15557770000",
        )
        await ringcentral_inbox.save(db)
        system_default_inbox = UcInbox(
            carrier_id=carrier.id,
            name="System Default Inbox",
            additional_attributes={
                "channel_defaults": {"phone": {"use_system_default": True}}
            },
        )
        await system_default_inbox.save(db)

        contact = await _make_contact(
            db,
            name="Caller",
            carrier_id=None,
            email=None,
            phone_number="+15555550200",
        )
        conv = await _make_conversation(
            db, inbox_id=primary_inbox.id, contact_id=contact.id, carrier_id=None
        )

        response = await ac.patch(
            BASE + f"/{contact.id}",
            json={"carrier_id": carrier.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200

        await db.refresh(conv)
        assert conv.inbox_id == system_default_inbox.id
        assert conv.inbox_id != ringcentral_inbox.id

    async def test_update_contact_non_primary_guest_uses_first_inbox(
        self, uc_client: tuple, db: AsyncSession
    ):
        """A contact whose thread did not originate on the primary inbox keeps
        the default behavior — the carrier's first inbox — even if a
        system-default-phone inbox exists."""
        ac, _, token = uc_client

        origin_carrier = await _make_carrier(db, usdot="8880041")
        origin_inbox = await _make_inbox(
            db, carrier_id=origin_carrier.id, name="Origin Inbox"
        )

        target_carrier = await _make_carrier(db, usdot="8880042")
        first_inbox = await _make_inbox(
            db, carrier_id=target_carrier.id, name="First Inbox"
        )
        system_default_inbox = UcInbox(
            carrier_id=target_carrier.id,
            name="System Default Inbox",
            additional_attributes={
                "channel_defaults": {"phone": {"use_system_default": True}}
            },
        )
        await system_default_inbox.save(db)

        contact = await _make_contact(
            db, name="Existing", carrier_id=origin_carrier.id, email=None
        )
        conv = await _make_conversation(
            db,
            inbox_id=origin_inbox.id,
            contact_id=contact.id,
            carrier_id=origin_carrier.id,
        )

        response = await ac.patch(
            BASE + f"/{contact.id}",
            json={"carrier_id": target_carrier.id},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200

        await db.refresh(conv)
        assert conv.inbox_id == first_inbox.id


# ---------------------------------------------------------------------------
# TestAssignableCarriers
# ---------------------------------------------------------------------------


class TestAssignableCarriers:
    async def test_lists_only_carriers_with_system_default_phone_inbox(
        self, uc_client: tuple, db: AsyncSession
    ):
        """GET /assignable-carriers returns only carriers that have an inbox
        flagged ``phone.use_system_default``."""
        ac, _, token = uc_client

        with_default = await _make_carrier(db, usdot="8880050")
        sd_inbox = UcInbox(
            carrier_id=with_default.id,
            name="System Default Inbox",
            additional_attributes={
                "channel_defaults": {"phone": {"use_system_default": True}}
            },
        )
        await sd_inbox.save(db)

        without_default = await _make_carrier(db, usdot="8880051")
        await _make_inbox(db, carrier_id=without_default.id, name="Own Number Inbox")

        response = await ac.get(
            BASE + "/assignable-carriers",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        ids = {row["id"] for row in response.json()}
        assert with_default.id in ids
        assert without_default.id not in ids

    async def test_honors_search_filter(self, uc_client: tuple, db: AsyncSession):
        """The optional ``search`` query narrows results by carrier name."""
        ac, _, token = uc_client

        acme = Client(
            name="Acme Trucking",
            usdot_number="8880052",
            driver_count=0,
            vehicle_count=0,
        )
        await acme.save(db)
        beta = Client(
            name="Beta Freight",
            usdot_number="8880053",
            driver_count=0,
            vehicle_count=0,
        )
        await beta.save(db)
        for carrier in (acme, beta):
            inbox = UcInbox(
                carrier_id=carrier.id,
                name=f"{carrier.name} SD Inbox",
                additional_attributes={
                    "channel_defaults": {"phone": {"use_system_default": True}}
                },
            )
            await inbox.save(db)

        response = await ac.get(
            BASE + "/assignable-carriers",
            params={"search": "Acme"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        names = {row["name"] for row in response.json()}
        assert names == {"Acme Trucking"}

    async def test_rejects_invalid_channel(self, uc_client: tuple, db: AsyncSession):
        """An unsupported ``channel`` value is rejected with 400."""
        ac, _, token = uc_client
        response = await ac.get(
            BASE + "/assignable-carriers",
            params={"channel": "carrier-pigeon"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 400


# ---------------------------------------------------------------------------
# TestDeleteContact
# ---------------------------------------------------------------------------


async def _make_inbox(
    db: AsyncSession,
    *,
    carrier_id: int | None = None,
    name: str = "Inbox",
    email: str | None = "inbox@example.com",
    phone_number: str | None = None,
) -> UcInbox:
    inbox = UcInbox(
        carrier_id=carrier_id,
        name=name,
        email=email,
        phone_number=phone_number,
    )
    await inbox.save(db)
    return inbox


async def _make_conversation(
    db: AsyncSession,
    *,
    inbox_id: int,
    contact_id: int,
    carrier_id: int | None = None,
) -> UcConversation:
    from sqlmodel import select

    result = await db.exec(select(UcConversation))
    display_id = max((c.display_id for c in result.all()), default=0) + 1
    conv = UcConversation(
        inbox_id=inbox_id,
        contact_id=contact_id,
        carrier_id=carrier_id,
        status="open",
        display_id=display_id,
    )
    await conv.save(db)
    return conv


class TestDeleteContact:
    async def test_delete_contact_success_admin(
        self, uc_client: tuple, db: AsyncSession, admin_user: User
    ):
        """DELETE /{id} returns 204, removes the contact and dispatches events.

        Admin requires explicit `contacts.delete` permission via
        user_carrier_roles — no admin bypass per RBAC v2.
        """
        ac, mock_dispatcher, token = uc_client
        carrier = await _make_carrier(db, usdot="8880030")
        await _assign_carrier_admin(db, admin_user, carrier)
        inbox = await _make_inbox(db, carrier_id=carrier.id)
        contact = await _make_contact(
            db,
            name="Doomed",
            carrier_id=carrier.id,
            email="doomed@example.com",
        )
        conv = await _make_conversation(
            db, inbox_id=inbox.id, contact_id=contact.id, carrier_id=carrier.id
        )
        msg = UcMessage(
            conversation_id=conv.id,
            inbox_id=inbox.id,
            contact_id=contact.id,
            content="hi",
            channel_type="email",
            message_type="incoming",
        )
        await msg.save(db)
        ci = UcContactInbox(contact_id=contact.id, inbox_id=inbox.id, source_id="src-1")
        await ci.save(db)
        contact_id = contact.id
        conv_id = conv.id
        ci_id = ci.id

        response = await ac.delete(
            BASE + f"/{contact_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 204
        assert response.content == b""

        assert await UcContact.find(db, contact_id) is None
        assert await UcConversation.find(db, conv_id) is None
        assert await UcContactInbox.find(db, ci_id) is None

        # CONTACT_UPDATED is always dispatched; INBOX_UPDATED is dispatched
        # once per affected (inbox, carrier) pair — here, exactly one.
        events = [call.args[0] for call in mock_dispatcher.dispatch.await_args_list]
        from src.events.types import UcEventType

        assert UcEventType.CONTACT_UPDATED in events
        assert events.count(UcEventType.INBOX_UPDATED) == 1

    async def test_delete_contact_with_no_conversations_dispatches_no_inbox_event(
        self, uc_client: tuple, db: AsyncSession, admin_user: User
    ):
        """A contact without conversations skips INBOX_UPDATED but still emits CONTACT_UPDATED."""
        ac, mock_dispatcher, token = uc_client
        carrier = await _make_carrier(db, usdot="8880031")
        await _assign_carrier_admin(db, admin_user, carrier)
        contact = await _make_contact(
            db, name="NoConvs", carrier_id=carrier.id, email="nc@example.com"
        )

        response = await ac.delete(
            BASE + f"/{contact.id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 204

        from src.events.types import UcEventType

        events = [call.args[0] for call in mock_dispatcher.dispatch.await_args_list]
        assert UcEventType.CONTACT_UPDATED in events
        assert UcEventType.INBOX_UPDATED not in events

    async def test_delete_contact_not_found_returns_404(self, uc_client: tuple):
        """DELETE /{id} returns 404 for a nonexistent contact."""
        ac, _, token = uc_client
        response = await ac.delete(
            BASE + "/99999",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404

    async def test_delete_contact_cross_tenant_returns_403(
        self, uc_client: tuple, db: AsyncSession
    ):
        """DELETE /{id} returns 403 when carrier_scope excludes the contact's carrier."""
        ac, _, token = uc_client
        carrier_a = await _make_carrier(db, usdot="8880032")
        carrier_b = await _make_carrier(db, usdot="8880033")
        contact_b = await _make_contact(
            db,
            name="Other Tenant",
            carrier_id=carrier_b.id,
            email="ot@example.com",
        )

        async def override_carrier_scope():
            return UcScope(carrier_ids=[carrier_a.id], include_null=False)

        app.dependency_overrides[get_uc_carrier_scope] = override_carrier_scope
        try:
            response = await ac.delete(
                BASE + f"/{contact_b.id}",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert response.status_code == 403
        finally:
            app.dependency_overrides.pop(get_uc_carrier_scope, None)

        # Contact must still exist after a forbidden delete
        assert await UcContact.find(db, contact_b.id) is not None

    async def test_delete_contact_requires_auth(self, db: AsyncSession):
        """DELETE /{id} without a token returns 401."""
        carrier = await _make_carrier(db, usdot="8880034")
        contact = await _make_contact(
            db, name="Anon", carrier_id=carrier.id, email="anon@example.com"
        )

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            response = await ac.delete(BASE + f"/{contact.id}")
        assert response.status_code == 401

    async def test_delete_contact_non_admin_with_permission_succeeds(
        self, db: AsyncSession, monkeypatch
    ):
        """A non-admin user with contacts.delete granted can delete the contact.

        The endpoint's permission check (`has_carrier_permission`) is patched to
        avoid coupling the test to fleetmule-core's RBAC seed contents.
        """
        from fleetmule_core.models.carrier_role import CarrierRole
        from fleetmule_core.models.user_carrier_role import UserCarrierRole
        from sqlmodel import select

        carrier = await _make_carrier(db, usdot="8880035")
        contact = await _make_contact(
            db, name="Bye", carrier_id=carrier.id, email="bye@example.com"
        )

        member = await _make_user(
            db, email="carrier_admin_del@example.com", system_role=SystemRoleEnum.user
        )
        result = await db.exec(
            select(CarrierRole).where(CarrierRole.name == "carrier_admin")
        )
        role = result.one()
        db.add(
            UserCarrierRole(
                user_id=member.id,
                carrier_id=carrier.id,
                carrier_role_id=role.id,
            )
        )
        await db.commit()
        token = _token_for(member)

        async def fake_has_perm(session, user, carrier_id, key):
            return True

        import src.api.v1.endpoints.uc_contacts as uc_contacts_mod

        monkeypatch.setattr(uc_contacts_mod, "has_carrier_permission", fake_has_perm)

        mock_dispatcher = AsyncMock()
        mock_dispatcher.dispatch = AsyncMock()

        async def override_get_db():
            yield db

        async def override_get_uc_db(request=None):
            yield db

        async def override_get_uc_dispatcher(request=None):
            return mock_dispatcher

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_uc_db] = override_get_uc_db
        app.dependency_overrides[get_uc_dispatcher] = override_get_uc_dispatcher

        try:
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as ac:
                response = await ac.delete(
                    BASE + f"/{contact.id}",
                    headers={"Authorization": f"Bearer {token}"},
                )
            assert response.status_code == 204
            assert await UcContact.find(db, contact.id) is None
        finally:
            app.dependency_overrides.clear()

    async def test_delete_contact_non_admin_without_permission_returns_403(
        self, db: AsyncSession, monkeypatch
    ):
        """A non-admin user without contacts.delete is rejected with 403."""
        from fleetmule_core.models.carrier_role import CarrierRole
        from fleetmule_core.models.user_carrier_role import UserCarrierRole
        from sqlmodel import select

        carrier = await _make_carrier(db, usdot="8880036")
        contact = await _make_contact(
            db, name="Spared", carrier_id=carrier.id, email="spared@example.com"
        )

        member = await _make_user(
            db, email="viewer_del@example.com", system_role=SystemRoleEnum.user
        )
        # Membership row puts the carrier in the user's UC scope so the 403
        # comes from the contacts.delete gate, not from cross-tenant scope.
        result = await db.exec(select(CarrierRole).where(CarrierRole.name == "viewer"))
        role = result.one()
        db.add(
            UserCarrierRole(
                user_id=member.id,
                carrier_id=carrier.id,
                carrier_role_id=role.id,
            )
        )
        await db.commit()
        token = _token_for(member)

        async def fake_has_perm(session, user, carrier_id, key):
            return False

        import src.api.v1.endpoints.uc_contacts as uc_contacts_mod

        monkeypatch.setattr(uc_contacts_mod, "has_carrier_permission", fake_has_perm)

        mock_dispatcher = AsyncMock()
        mock_dispatcher.dispatch = AsyncMock()

        async def override_get_db():
            yield db

        async def override_get_uc_db(request=None):
            yield db

        async def override_get_uc_dispatcher(request=None):
            return mock_dispatcher

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_uc_db] = override_get_uc_db
        app.dependency_overrides[get_uc_dispatcher] = override_get_uc_dispatcher

        try:
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as ac:
                response = await ac.delete(
                    BASE + f"/{contact.id}",
                    headers={"Authorization": f"Bearer {token}"},
                )
            assert response.status_code == 403
            assert await UcContact.find(db, contact.id) is not None
        finally:
            app.dependency_overrides.clear()


class TestContactWritesStayInScope:
    """PATCH and call checked the contact's carrier but not the carrier,
    driver or inbox the body named (ENG-993)."""

    async def test_moving_a_contact_to_a_carrier_outside_scope_is_not_found(
        self, uc_client: tuple, db: AsyncSession
    ):
        ac, _, token = uc_client
        ours = await _make_carrier(db, usdot="8889101")
        theirs = await _make_carrier(db, usdot="8889102")
        contact = await _make_contact(db, carrier_id=ours.id, email="mv@example.com")

        async def scope():
            return UcScope(carrier_ids=[ours.id], include_null=False)

        app.dependency_overrides[get_uc_carrier_scope] = scope
        try:
            response = await ac.patch(
                BASE + f"/{contact.id}",
                json={"carrier_id": theirs.id},
                headers={"Authorization": f"Bearer {token}"},
            )
        finally:
            app.dependency_overrides.pop(get_uc_carrier_scope, None)

        assert response.status_code == 404, response.text
        await db.refresh(contact)
        assert contact.carrier_id == ours.id

    @pytest.mark.parametrize("contact_carrier", ["own", "none"])
    async def test_linking_a_driver_outside_scope_is_not_found(
        self, uc_client: tuple, db: AsyncSession, contact_carrier: str
    ):
        """With no carrier on the contact the driver check was skipped and the
        driver's name, email and phone were copied onto the contact."""
        ac, _, token = uc_client
        ours = await _make_carrier(db, usdot="8889103")
        theirs = await _make_carrier(db, usdot="8889104")
        foreign_driver = await _make_driver(db, client_id=theirs.id)
        contact = await _make_contact(
            db,
            name="Unlinked",
            carrier_id=ours.id if contact_carrier == "own" else None,
            email="unlinked@example.com",
        )

        async def scope():
            return UcScope(carrier_ids=[ours.id], include_null=True)

        app.dependency_overrides[get_uc_carrier_scope] = scope
        try:
            response = await ac.patch(
                BASE + f"/{contact.id}",
                json={"driver_id": foreign_driver.id},
                headers={"Authorization": f"Bearer {token}"},
            )
        finally:
            app.dependency_overrides.pop(get_uc_carrier_scope, None)

        assert response.status_code == 404, response.text
        assert "driver@example.com" not in response.text
        await db.refresh(contact)
        assert contact.driver_id is None
        assert contact.name == "Unlinked"

    @pytest.mark.parametrize(
        ("inbox_owner", "expected"), [("theirs", 400), ("primary", 400), ("ours", 201)]
    )
    async def test_call_only_through_the_contacts_carriers_inbox(
        self, uc_client: tuple, db: AsyncSession, inbox_owner: str, expected: int
    ):
        ac, _, token = uc_client
        ours = await _make_carrier(db, usdot="8889105")
        theirs = await _make_carrier(db, usdot="8889106")
        contact = await _make_contact(db, carrier_id=ours.id, email="call@example.com")
        owner = {"ours": ours.id, "theirs": theirs.id, "primary": None}[inbox_owner]
        inbox = await _make_inbox(db, carrier_id=owner, phone_number="+15550001111")

        async def scope():
            return UcScope(carrier_ids=[ours.id], include_null=False)

        app.dependency_overrides[get_uc_carrier_scope] = scope
        conversation = MagicMock(id=1, carrier_id=ours.id, inbox_id=inbox.id)
        message = MagicMock(id=2)
        try:
            with (
                # The caller's per-role channel access has its own tests; this
                # one is about which carrier's inbox a call may go through.
                patch(
                    "src.api.v1.endpoints.uc_contacts.assert_can_send_channel",
                    AsyncMock(),
                ),
                patch(
                    "src.api.v1.endpoints.uc_twilio_voice.is_user_busy",
                    AsyncMock(return_value=False),
                ),
                patch(
                    "src.services.unifiedchat_service.calls.send.InitiateCallService.initiate",
                    AsyncMock(return_value=(conversation, message)),
                ) as initiate,
                patch(
                    "src.services.unifiedchat_service.inbox_resolver.resolve_transport_inbox",
                    AsyncMock(return_value=inbox),
                ),
            ):
                response = await ac.post(
                    BASE + f"/{contact.id}/call",
                    json={"inbox_id": inbox.id},
                    headers={"Authorization": f"Bearer {token}"},
                )
        finally:
            app.dependency_overrides.pop(get_uc_carrier_scope, None)

        assert response.status_code == expected, response.text
        assert initiate.await_count == (1 if expected == 201 else 0)
