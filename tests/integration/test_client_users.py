"""
Integration tests for client-scoped user endpoints.
GET /api/v1/carriers/{client_id}/users/
POST /api/v1/carriers/{client_id}/users/invite

Under RBAC v2 the invite endpoint gates on the carrier-tier ``members.invite``
permission.  All users (including admin/super_admin) must have explicit
carrier membership and the appropriate carrier-tier role.  Admin/super_admin
users are excluded from the list endpoint by filtering on
``users.system_role``.
"""

from datetime import timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_invite import CarrierInvite
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_client_with_membership(
    db: AsyncSession,
    user: User,
    usdot: str,
    carrier_role: str | None = None,
) -> Client:
    """Create a carrier client, give *user* full membership, and optionally
    assign a carrier-tier role (e.g. ``"carrier_admin"``).
    """
    carrier = Client(
        name="Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    if carrier_role:
        await _assign_carrier_role(db, user, carrier, carrier_role)
    return carrier


async def _make_user(
    db: AsyncSession,
    *,
    email: str,
    system_role: SystemRoleEnum = SystemRoleEnum.user,
    is_active: bool = True,
) -> User:
    """Create and persist a user with the given system role (default ``user``)."""
    user = User(
        email=email,
        first_name="Test",
        last_name="Person",
        hashed_password=get_password_hash("password123"),
        role=system_role,
        is_active=is_active,
    )
    await user.save(db)
    return user


async def _assign_carrier_role(
    db: AsyncSession, user: User, carrier: Client, role_name: str
) -> None:
    """Assign ``role_name`` (carrier-tier) to ``user`` on ``carrier``."""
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


def _token_for(user: User) -> str:
    return create_access_token(subject=user.id, expires_delta=timedelta(hours=24))


# ===========================================================================
# LIST  GET /api/v1/carriers/{client_id}/users/
# ===========================================================================


class TestListClientUsersEndpoint:
    """GET /api/v1/carriers/{client_id}/users/"""

    @pytest.mark.asyncio
    async def test_list_client_users_returns_only_non_admin_members(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """List returns regular members but NOT admin/super_admin."""
        carrier = await _make_client_with_membership(
            db, admin_user, "8100001", carrier_role="carrier_admin"
        )

        # Add a regular member with carrier role
        recruiter = await _make_user(db, email="rec@carrier.com")
        await UserClientMembership(
            user_id=recruiter.id, client_id=carrier.id, access_scope="full"
        ).save(db)
        await _assign_carrier_role(db, recruiter, carrier, "recruiter")

        # Add a manager-system-role member (still a non-admin) with carrier role
        manager = await _make_user(
            db, email="mgr@carrier.com", system_role=SystemRoleEnum.manager
        )
        await UserClientMembership(
            user_id=manager.id, client_id=carrier.id, access_scope="full"
        ).save(db)
        await _assign_carrier_role(db, manager, carrier, "fleet_manager")

        # admin_user is also a member but should be excluded.
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/users/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        emails = {u["email"] for u in data["items"]}
        assert "rec@carrier.com" in emails
        assert "mgr@carrier.com" in emails
        # admin is excluded
        assert "admin@example.com" not in emails

    @pytest.mark.asyncio
    async def test_list_client_users_excludes_inactive(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Inactive users are not returned."""
        carrier = await _make_client_with_membership(
            db, admin_user, "8100002", carrier_role="carrier_admin"
        )

        active_user = await _make_user(db, email="active@carrier.com", is_active=True)
        inactive_user = await _make_user(
            db, email="inactive@carrier.com", is_active=False
        )

        for u in [active_user, inactive_user]:
            await UserClientMembership(
                user_id=u.id, client_id=carrier.id, access_scope="full"
            ).save(db)
            await _assign_carrier_role(db, u, carrier, "recruiter")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/users/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        emails = {u["email"] for u in data["items"]}
        assert "active@carrier.com" in emails
        assert "inactive@carrier.com" not in emails

    @pytest.mark.asyncio
    async def test_list_client_users_empty_when_no_non_admin_members(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns empty list when only admin members exist."""
        carrier = await _make_client_with_membership(
            db, admin_user, "8100003", carrier_role="carrier_admin"
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/users/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["items"] == []

    @pytest.mark.asyncio
    async def test_list_client_users_requires_authentication(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated request returns 401."""
        carrier = await _make_client_with_membership(
            db, admin_user, "8100004", carrier_role="carrier_admin"
        )

        response = await client.get(f"/api/v1/carriers/{carrier.id}/users/")

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_list_client_users_forbidden_without_membership(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """User without membership for the client gets 403."""
        carrier = Client(
            name="No Access Carrier",
            usdot_number="8100005",
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/users/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403


# ===========================================================================
# INVITE  POST /api/v1/carriers/{client_id}/users/invite
# ===========================================================================


class TestInviteClientUserEndpoint:
    """POST /api/v1/carriers/{client_id}/users/invite"""

    @pytest.mark.asyncio
    async def test_inviting_a_new_address_creates_no_account_until_accepted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """An invitation is stored and emailed; the person's account is made
        when they open the link and choose a password (ENG-1024)."""
        carrier = await _make_client_with_membership(
            db, admin_user, "8200001", carrier_role="carrier_admin"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"email": "NewRecruiter@carrier.com", "carrier_role": "recruiter"},
        )

        assert response.status_code == 201, response.text
        data = response.json()
        assert data["email"] == "newrecruiter@carrier.com"
        assert (data["role"], data["status"]) == ("recruiter", "pending")
        assert (
            await db.exec(select(User).where(User.email == "newrecruiter@carrier.com"))
        ).one_or_none() is None
        invites = (
            await db.exec(
                select(CarrierInvite).where(CarrierInvite.carrier_id == carrier.id)
            )
        ).all()
        assert [i.id for i in invites] == [data["id"]]

    @pytest.mark.asyncio
    async def test_inviting_an_existing_account_answers_the_same_and_grants_nothing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The answer names nobody, so inviting does not say who is registered;
        and nothing is granted until they accept."""
        carrier = await _make_client_with_membership(
            db, admin_user, "8200002", carrier_role="carrier_admin"
        )
        existing = await _make_user(db, email="existing@carrier.com")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"email": "existing@carrier.com", "carrier_role": "recruiter"},
        )

        assert response.status_code == 201, response.text
        assert set(response.json()) == {
            "id",
            "email",
            "role",
            "status",
            "expires_at",
            "created_at",
        }
        roles = (
            await db.exec(
                select(UserCarrierRole).where(UserCarrierRole.user_id == existing.id)
            )
        ).all()
        assert roles == []

    @pytest.mark.asyncio
    async def test_inviting_a_member_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Someone who already holds a role here changes role on the members
        list; an email would only offer them a second one."""
        carrier = await _make_client_with_membership(
            db, admin_user, "8200003", carrier_role="carrier_admin"
        )
        existing = await _make_user(db, email="member@carrier.com")
        await _assign_carrier_role(db, existing, carrier, "viewer")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"email": "member@carrier.com", "carrier_role": "recruiter"},
        )

        assert response.status_code == 409, response.text

    @pytest.mark.asyncio
    async def test_user_without_carrier_invite_permission_cannot_invite(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A plain user with no carrier role gets 403 when trying to invite."""
        regular = await _make_user(db, email="plain@carrier.com")
        carrier = await _make_client_with_membership(db, regular, "8200004")
        token = _token_for(regular)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "email": "someone@carrier.com",
                "first_name": "Someone",
                "carrier_role": "recruiter",
            },
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_invite_rejects_unknown_carrier_role(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Sending a carrier_role that is not seeded returns 422, as the
        other invite route always has."""
        carrier = await _make_client_with_membership(
            db, admin_user, "8200005", carrier_role="carrier_admin"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "nobody@carrier.com",
                "first_name": "Nobody",
                "carrier_role": "not_a_real_role",
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_carrier_admin_role_can_invite(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A carrier_admin (carrier-tier role with ``members.invite``) can invite."""
        inviter = await _make_user(db, email="ca@carrier.com")
        carrier = await _make_client_with_membership(db, inviter, "8200006")
        await _assign_carrier_role(db, inviter, carrier, "carrier_admin")
        token = _token_for(inviter)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "email": "newrec@carrier.com",
                "first_name": "New",
                "carrier_role": "recruiter",
            },
        )

        assert response.status_code == 201

    @pytest.mark.asyncio
    @pytest.mark.parametrize("inviter_role", ["carrier_admin", "carrier_owner"])
    async def test_invite_carrier_owner_is_refused_and_creates_nothing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        inviter_role: str,
    ):
        """SEC-03: ownership is transfer-only; no invite, user or membership."""
        inviter = await _make_user(db, email=f"{inviter_role}-inv@carrier.com")
        carrier = await _make_client_with_membership(
            db, inviter, "8200090", carrier_role=inviter_role
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {_token_for(inviter)}"},
            json={
                "email": "wannabe-owner@carrier.com",
                "first_name": "Wanna",
                "carrier_role": "carrier_owner",
            },
        )

        assert response.status_code == 400
        assert "ownership transfer" in response.json()["detail"]
        created = await db.exec(
            select(User).where(User.email == "wannabe-owner@carrier.com")
        )
        assert created.one_or_none() is None
        invites = await db.exec(
            select(CarrierInvite).where(CarrierInvite.carrier_id == carrier.id)
        )
        assert invites.all() == []

    @pytest.mark.asyncio
    async def test_invite_existing_user_as_owner_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        inviter = await _make_user(db, email="ca-own@carrier.com")
        carrier = await _make_client_with_membership(
            db, inviter, "8200091", carrier_role="carrier_admin"
        )
        target = await _make_user(db, email="existing-target@carrier.com")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {_token_for(inviter)}"},
            json={
                "email": target.email,
                "first_name": "T",
                "carrier_role": "carrier_owner",
            },
        )

        assert response.status_code == 400
        rows = await db.exec(
            select(UserClientMembership).where(
                UserClientMembership.user_id == target.id
            )
        )
        assert rows.all() == []

    @pytest.mark.asyncio
    async def test_invite_with_another_carriers_custom_role_is_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """SEC-03: a custom role owned by a different carrier is not resolvable."""
        inviter = await _make_user(db, email="ca-x@carrier.com")
        carrier = await _make_client_with_membership(
            db, inviter, "8200092", carrier_role="carrier_admin"
        )
        other_owner = await _make_user(db, email="other-owner@carrier.com")
        other = await _make_client_with_membership(db, other_owner, "8200093")
        db.add(CarrierRole(name="other_custom", carrier_id=other.id, is_system=False))
        await db.commit()

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {_token_for(inviter)}"},
            json={
                "email": "xcarrier@carrier.com",
                "first_name": "X",
                "carrier_role": "other_custom",
            },
        )

        # An unknown role is a 422 on both invite routes (``send_invite``).
        assert response.status_code == 422
        assert "other_custom" in response.json()["detail"]
        created = await db.exec(
            select(User).where(User.email == "xcarrier@carrier.com")
        )
        assert created.one_or_none() is None
        invites = await db.exec(
            select(CarrierInvite).where(CarrierInvite.carrier_id == carrier.id)
        )
        assert invites.all() == []

    @pytest.mark.asyncio
    async def test_invite_with_this_carriers_custom_role_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        inviter = await _make_user(db, email="ca-own-custom@carrier.com")
        carrier = await _make_client_with_membership(
            db, inviter, "8200094", carrier_role="carrier_admin"
        )
        custom = CarrierRole(
            name="dispatch_lead", carrier_id=carrier.id, is_system=False
        )
        db.add(custom)
        await db.commit()
        await db.refresh(custom)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {_token_for(inviter)}"},
            json={
                "email": "dl@carrier.com",
                "first_name": "D",
                "carrier_role": "dispatch_lead",
            },
        )

        assert response.status_code == 201
        # The role is granted when the invite is accepted; until then it is
        # the invite's.
        invite = (
            await db.exec(
                select(CarrierInvite).where(CarrierInvite.email == "dl@carrier.com")
            )
        ).one()
        assert invite.carrier_role_id == custom.id
        assert invite.carrier_id == carrier.id

    @pytest.mark.asyncio
    async def test_invite_same_named_custom_roles_in_two_carriers_resolves_own(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Duplicate names across carriers used to hit one_or_none() -> 500."""
        inviter = await _make_user(db, email="ca-dup@carrier.com")
        carrier = await _make_client_with_membership(
            db, inviter, "8200095", carrier_role="carrier_admin"
        )
        other_owner = await _make_user(db, email="dup-owner@carrier.com")
        other = await _make_client_with_membership(db, other_owner, "8200096")
        mine = CarrierRole(name="shared_name", carrier_id=carrier.id, is_system=False)
        theirs = CarrierRole(name="shared_name", carrier_id=other.id, is_system=False)
        db.add(mine)
        db.add(theirs)
        await db.commit()
        await db.refresh(mine)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {_token_for(inviter)}"},
            json={
                "email": "dup@carrier.com",
                "first_name": "D",
                "carrier_role": "shared_name",
            },
        )

        assert response.status_code == 201
        invite = (
            await db.exec(
                select(CarrierInvite).where(CarrierInvite.email == "dup@carrier.com")
            )
        ).one()
        assert invite.carrier_role_id == mine.id

    @pytest.mark.asyncio
    async def test_invite_requires_authentication(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated invite returns 401."""
        carrier = await _make_client_with_membership(
            db, admin_user, "8200007", carrier_role="carrier_admin"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/users/invite",
            json={
                "email": "anon@carrier.com",
                "first_name": "Anon",
                "carrier_role": "recruiter",
            },
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_invite_missing_required_fields_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Missing email returns 422."""
        carrier = await _make_client_with_membership(
            db, admin_user, "8200008", carrier_role="carrier_admin"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "NoEmail"},
        )

        assert response.status_code == 422


class TestInviteCannotWidenAuthority:
    """The legacy invite wrote the role row itself, skipping the checks
    assign_carrier_role makes for the v2 invite."""

    @pytest.mark.asyncio
    async def test_invite_as_carrier_owner_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client_with_membership(
            db, admin_user, "8200101", carrier_role="carrier_admin"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "second-owner@carrier.com",
                "first_name": "Second",
                "last_name": "Owner",
                "carrier_role": "carrier_owner",
            },
        )

        assert response.status_code == 400, response.text
        assert (
            await db.exec(select(User).where(User.email == "second-owner@carrier.com"))
        ).one_or_none() is None

    @pytest.mark.asyncio
    async def test_another_carriers_custom_role_is_unknown_here(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_client_with_membership(
            db, admin_user, "8200102", carrier_role="carrier_admin"
        )
        other = Client(name="Other Carrier", usdot_number="8200103")
        await other.save(db)
        theirs = CarrierRole(
            name="night_dispatch", carrier_id=other.id, is_system=False
        )
        ours = CarrierRole(name="day_dispatch", carrier_id=carrier.id, is_system=False)
        db.add_all([theirs, ours])
        await db.commit()
        url = f"/api/v1/carriers/{carrier.id}/users/invite"
        headers = {"Authorization": f"Bearer {admin_token}"}

        foreign = await client.post(
            url,
            headers=headers,
            json={
                "email": "a@carrier.com",
                "first_name": "A",
                "last_name": "B",
                "carrier_role": "night_dispatch",
            },
        )
        own = await client.post(
            url,
            headers=headers,
            json={
                "email": "b@carrier.com",
                "first_name": "A",
                "last_name": "B",
                "carrier_role": "day_dispatch",
            },
        )

        assert foreign.status_code == 422, foreign.text
        assert own.status_code == 201, own.text
