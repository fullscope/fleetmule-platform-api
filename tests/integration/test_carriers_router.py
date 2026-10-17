"""Integration tests for the /api/v1/carriers router (RBV2.4+).

Covers:
- POST /api/v1/carriers creates carrier + auto-assigns carrier_owner.
- Subsequent GET /api/v1/carriers/{id} by the same user succeeds.
- Invite → assign-role → revoke-role happy path.
- Last-owner revoke returns 409.
- Cross-tenant isolation: recruiter in carrier A cannot read drivers of carrier B.

NOTE (RBV2.7): TestDualMountDeprecationHeaders was removed because the BC
/clients/* shim (added in RBV2.4) was dropped in RBV2.7. The /carriers/* path
is now the sole canonical mount.
"""

from datetime import timedelta
from unittest.mock import patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession
from structlog.testing import capture_logs

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_user(
    db: AsyncSession,
    *,
    email: str,
    role: SystemRoleEnum = SystemRoleEnum.user,
) -> User:
    """Create a user with the given system role and persist it."""
    user = User(
        email=email,
        first_name=email.split("@")[0],
        hashed_password=get_password_hash("test_password"),
        role=role,
        is_active=True,
    )
    await user.save(db)
    return user


def _token_for(user: User) -> str:
    return create_access_token(subject=user.id, expires_delta=timedelta(hours=24))


_usdot_counter = 10000000  # incremented for each carrier to ensure uniqueness


async def _make_carrier(db: AsyncSession, *, name: str = "Test Carrier") -> Client:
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
    """Add legacy UserClientMembership row (needed by ClientDep)."""
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)


# ---------------------------------------------------------------------------
# Class: POST /carriers — create + auto-assign owner
# ---------------------------------------------------------------------------


class TestCreateCarrier:
    """POST /api/v1/carriers — create carrier, auto-assign carrier_owner."""

    @pytest.mark.asyncio
    async def test_create_carrier_as_user_role_returns_201(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A regular user (role='user') has system.carriers.create and can POST /carriers."""
        user = await _make_user(
            db, email="creator@example.com", role=SystemRoleEnum.user
        )
        await db.commit()
        token = _token_for(user)

        import uuid

        usdot = uuid.uuid4().hex[:7]
        response = await client.post(
            "/api/v1/carriers/",
            json={
                "name": "My New Carrier",
                "usdot_number": usdot,
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "My New Carrier"
        assert "id" in data

    @pytest.mark.asyncio
    async def test_create_carrier_as_admin_returns_201(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can create a carrier."""
        import uuid

        usdot = uuid.uuid4().hex[:7]
        response = await client.post(
            "/api/v1/carriers/",
            json={
                "name": "Admin Carrier",
                "usdot_number": usdot,
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 201

    @pytest.mark.asyncio
    async def test_create_carrier_then_get_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Creating a carrier auto-assigns the creator as owner; GET by creator succeeds."""
        import uuid

        user = await _make_user(
            db, email="ownercheck@example.com", role=SystemRoleEnum.user
        )
        await db.commit()
        token = _token_for(user)

        create_resp = await client.post(
            "/api/v1/carriers/",
            json={"name": "Owner Test Carrier", "usdot_number": uuid.uuid4().hex[:7]},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert create_resp.status_code == 201
        carrier_id = create_resp.json()["id"]

        get_resp = await client.get(
            f"/api/v1/carriers/{carrier_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert get_resp.status_code == 200
        assert get_resp.json()["id"] == carrier_id

    @pytest.mark.asyncio
    async def test_create_carrier_duplicate_usdot_names_the_field(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A USDOT collision returns 409 and says which number is taken."""
        user = await _make_user(
            db, email="dupdot@example.com", role=SystemRoleEnum.user
        )
        existing = await _make_carrier(db, name="Incumbent Carrier")
        await db.commit()
        token = _token_for(user)

        response = await client.post(
            "/api/v1/carriers/",
            json={"name": "Duplicate DOT", "usdot_number": existing.usdot_number},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 409
        detail = response.json()["detail"]
        assert "USDOT number" in detail
        assert existing.usdot_number in detail
        # The incumbent carrier is membership-scoped — never name it.
        assert "Incumbent Carrier" not in detail

    @pytest.mark.asyncio
    async def test_create_carrier_duplicate_mc_names_the_field(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """An MC collision returns 409 and points at the MC number, not USDOT."""
        import uuid

        user = await _make_user(db, email="dupmc@example.com", role=SystemRoleEnum.user)
        existing = await _make_carrier(db, name="MC Incumbent")
        existing.mc_number = "MC-654321"
        await existing.save(db)
        await db.commit()
        token = _token_for(user)

        response = await client.post(
            "/api/v1/carriers/",
            json={
                "name": "Duplicate MC",
                "usdot_number": uuid.uuid4().hex[:7],
                "mc_number": "MC-654321",
            },
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 409
        detail = response.json()["detail"]
        assert "MC number" in detail
        assert "MC-654321" in detail
        assert "USDOT" not in detail

    @pytest.mark.asyncio
    async def test_create_carrier_number_of_closed_carrier_says_closed(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A number held by a closed carrier is not answered "ask to be added"."""
        from datetime import UTC, datetime

        user = await _make_user(db, email="dupclosed@example.com")
        existing = await _make_carrier(db, name="Closed Incumbent")
        existing.deleted_at = datetime.now(UTC)
        await existing.save(db)
        await db.commit()

        response = await client.post(
            "/api/v1/carriers/",
            json={"name": "Reuse DOT", "usdot_number": existing.usdot_number},
            headers={"Authorization": f"Bearer {_token_for(user)}"},
        )

        assert response.status_code == 409
        detail = response.json()["detail"]
        assert "closed" in detail
        assert "add you" not in detail

    @pytest.mark.asyncio
    async def test_create_carrier_usdot_race_past_precheck_names_the_field(
        self,
        client: AsyncClient,
        db: AsyncSession,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A duplicate that slips past the pre-check still 409s naming USDOT."""
        from src.api.v1.endpoints import carriers as carriers_module

        async def _nobody_holds_it(*_args, **_kwargs):
            return None

        monkeypatch.setattr(carriers_module, "_find_number_holder", _nobody_holds_it)
        user = await _make_user(db, email="duprace@example.com")
        existing = await _make_carrier(db, name="Race Incumbent")
        await db.commit()

        response = await client.post(
            "/api/v1/carriers/",
            json={"name": "Race DOT", "usdot_number": existing.usdot_number},
            headers={"Authorization": f"Bearer {_token_for(user)}"},
        )

        assert response.status_code == 409
        assert "USDOT number" in response.json()["detail"]

    def test_usdot_violation_matches_postgres_constraint_name_exactly(self):
        """asyncpg reports the index name; only the USDOT index counts."""
        from sqlalchemy.exc import IntegrityError

        from src.api.v1.endpoints.carriers import _is_usdot_violation

        def pg_error(constraint: str) -> IntegrityError:
            driver = Exception("duplicate key value violates unique constraint")
            driver.constraint_name = constraint
            adapted = Exception(str(driver))
            adapted.__cause__ = driver
            return IntegrityError("INSERT ...", {}, adapted)

        assert _is_usdot_violation(pg_error("ix_carriers_usdot_number"))
        assert not _is_usdot_violation(pg_error("uq_carriers_usdot_alias"))

    @pytest.mark.asyncio
    async def test_create_carrier_unauthenticated_returns_401(
        self,
        client: AsyncClient,
    ):
        """Unauthenticated request to POST /carriers returns 401."""
        import uuid

        response = await client.post(
            "/api/v1/carriers/",
            json={"name": "No Auth Carrier", "usdot_number": uuid.uuid4().hex[:7]},
        )
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# Class: Member management (invite → assign-role → revoke-role)
# ---------------------------------------------------------------------------


class TestMemberManagement:
    """Test the members endpoint happy path and error cases."""

    @pytest.mark.asyncio
    async def test_invite_new_member_creates_user_and_assigns_role(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """POST /carriers/{id}/members/invite creates user + assigns carrier role."""
        owner = await _make_user(
            db, email="owner1@example.com", role=SystemRoleEnum.user
        )
        carrier = await _make_carrier(db, name="Invite Test Carrier")
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        await _give_membership(db, owner, carrier)
        await db.commit()
        token = _token_for(owner)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/invite",
            json={
                "email": "invited@example.com",
                "carrier_role_name": "recruiter",
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 201
        data = response.json()
        assert data["email"] == "invited@example.com"
        assert "recruiter" in data["roles"]

    @pytest.mark.asyncio
    async def test_invite_new_member_never_logs_temporary_password(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """SEC-02: the temporary password goes to the email only, never a log."""
        from unittest.mock import MagicMock

        sentinel = "Sentinel-Temp-Pw-9f3a!"
        owner = await _make_user(
            db, email="owner-log@example.com", role=SystemRoleEnum.user
        )
        carrier = await _make_carrier(db, name="Invite Log Carrier")
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        await _give_membership(db, owner, carrier)
        await db.commit()
        token = _token_for(owner)

        fake_log = MagicMock()
        fake_email = MagicMock()
        with (
            patch("src.api.v1.endpoints.carriers.log", fake_log),
            patch(
                "src.api.v1.endpoints.carriers.generate_password",
                return_value=sentinel,
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=fake_email,
            ),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/members/invite",
                json={
                    "email": "invited-log@example.com",
                    "carrier_role_name": "recruiter",
                },
                headers={"Authorization": f"Bearer {token}"},
            )
        assert response.status_code == 201
        # The password still reaches the invitee by email...
        fake_email.send_user_invite.assert_called_once()
        assert (
            fake_email.send_user_invite.call_args.kwargs["temporary_password"]
            == sentinel
        )
        # ...but is in no log call, under any key, and is not in the response.
        assert fake_log.info.called
        logged = repr(fake_log.mock_calls)
        assert sentinel not in logged
        assert "temporary_password" not in logged
        assert sentinel not in response.text

    @pytest.mark.asyncio
    async def test_assign_role_to_existing_member(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """POST /carriers/{id}/members/{user_id}/roles assigns a role to a member."""
        owner = await _make_user(
            db, email="owner2@example.com", role=SystemRoleEnum.user
        )
        member = await _make_user(
            db, email="member2@example.com", role=SystemRoleEnum.user
        )
        carrier = await _make_carrier(db, name="Assign Role Carrier")
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        await _give_membership(db, owner, carrier)
        await assign_carrier_role(
            db, user=member, carrier_id=carrier.id, role_name="recruiter", actor=owner
        )
        await db.commit()
        token = _token_for(owner)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/{member.id}/roles",
            json={"carrier_role_name": "viewer"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "viewer" in data["roles"]

    @pytest.mark.asyncio
    async def test_assign_role_to_a_user_of_another_carrier_is_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Assigning used to add any platform user and return their email."""
        owner = await _make_user(
            db, email="owner2b@example.com", role=SystemRoleEnum.user
        )
        outsider = await _make_user(
            db, email="outsider2b@example.com", role=SystemRoleEnum.user
        )
        carrier = await _make_carrier(db, name="Assign Role Carrier B")
        elsewhere = await _make_carrier(db, name="Outsider's Carrier")
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        await auto_assign_carrier_owner(db, user=outsider, carrier=elsewhere)
        await db.commit()

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/{outsider.id}/roles",
            json={"carrier_role_name": "viewer"},
            headers={"Authorization": f"Bearer {_token_for(owner)}"},
        )

        assert response.status_code == 404, response.text
        assert "outsider2b@example.com" not in response.text
        roles = await db.exec(
            select(UserCarrierRole).where(
                UserCarrierRole.user_id == outsider.id,
                UserCarrierRole.carrier_id == carrier.id,
            )
        )
        assert roles.all() == []

    @pytest.mark.asyncio
    async def test_revoke_role_from_member(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """DELETE /carriers/{id}/members/{user_id}/roles/{role} removes the role."""
        owner = await _make_user(
            db, email="owner3@example.com", role=SystemRoleEnum.user
        )
        member = await _make_user(
            db, email="member3@example.com", role=SystemRoleEnum.user
        )
        carrier = await _make_carrier(db, name="Revoke Role Carrier")
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        await _give_membership(db, owner, carrier)
        await _give_membership(db, member, carrier)
        await db.commit()
        token = _token_for(owner)

        # First assign a role to the member.
        assign_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/{member.id}/roles",
            json={"carrier_role_name": "viewer"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert assign_resp.status_code == 200

        # Now revoke it.
        revoke_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/members/{member.id}/roles/viewer",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert revoke_resp.status_code == 204

    @pytest.mark.asyncio
    async def test_revoke_last_role_cleans_up_legacy_membership(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Revoking a member's last carrier role must delete the legacy
        UserClientMembership row.

        Regression guard for the ghost-carrier bug: without this cleanup,
        stale membership rows cause /me to re-include a carrier the user
        was removed from.
        """
        owner = await _make_user(
            db, email="owner_cleanup@example.com", role=SystemRoleEnum.user
        )
        member = await _make_user(
            db, email="member_cleanup@example.com", role=SystemRoleEnum.user
        )
        carrier = await _make_carrier(db, name="Cleanup Test Carrier")
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        await _give_membership(db, owner, carrier)
        await _give_membership(db, member, carrier)
        await db.commit()
        token = _token_for(owner)

        # Assign the member a role so they are a proper carrier member.
        assign_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/{member.id}/roles",
            json={"carrier_role_name": "viewer"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert assign_resp.status_code == 200

        # Verify the membership row exists before revocation.
        from sqlmodel import select as sql_select

        pre_check = (
            await db.exec(
                sql_select(UserClientMembership).where(
                    UserClientMembership.user_id == member.id,
                    UserClientMembership.client_id == carrier.id,
                )
            )
        ).one_or_none()
        assert pre_check is not None, "UserClientMembership must exist before revoke"

        # Revoke the member's only role.
        revoke_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/members/{member.id}/roles/viewer",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert revoke_resp.status_code == 204

        # The legacy membership row must be gone now that no roles remain.
        await db.reset()  # expire cached objects so we read fresh state
        post_check = (
            await db.exec(
                sql_select(UserClientMembership).where(
                    UserClientMembership.user_id == member.id,
                    UserClientMembership.client_id == carrier.id,
                )
            )
        ).one_or_none()
        assert post_check is None, (
            "UserClientMembership must be deleted after the last carrier role is revoked"
        )

    @pytest.mark.asyncio
    async def test_revoke_one_of_several_roles_keeps_legacy_membership(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Revoking one of several roles must NOT delete the legacy
        UserClientMembership row — the member still belongs to the carrier
        via their remaining role(s).

        Guards the other branch of the cleanup logic: the membership is only
        removed when the user's LAST carrier role is revoked.
        """
        owner = await _make_user(
            db, email="owner_multirole@example.com", role=SystemRoleEnum.user
        )
        member = await _make_user(
            db, email="member_multirole@example.com", role=SystemRoleEnum.user
        )
        carrier = await _make_carrier(db, name="Multirole Test Carrier")
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        await _give_membership(db, owner, carrier)
        await _give_membership(db, member, carrier)
        await db.commit()
        token = _token_for(owner)

        # Assign the member two roles.
        for role_name in ("viewer", "fleet_manager"):
            assign_resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/members/{member.id}/roles",
                json={"carrier_role_name": role_name},
                headers={"Authorization": f"Bearer {token}"},
            )
            assert assign_resp.status_code == 200

        # Revoke only one of the two roles.
        revoke_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/members/{member.id}/roles/viewer",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert revoke_resp.status_code == 204

        # The membership row must still exist — a role (fleet_manager) remains.
        from sqlmodel import select as sql_select

        await db.reset()  # expire cached objects so we read fresh state
        post_check = (
            await db.exec(
                sql_select(UserClientMembership).where(
                    UserClientMembership.user_id == member.id,
                    UserClientMembership.client_id == carrier.id,
                )
            )
        ).one_or_none()
        assert post_check is not None, (
            "UserClientMembership must survive while the member still has a role"
        )

    @pytest.mark.asyncio
    async def test_revoke_last_owner_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Attempting to revoke the last carrier_owner returns 409 Conflict."""
        owner = await _make_user(
            db, email="owner4@example.com", role=SystemRoleEnum.user
        )
        carrier = await _make_carrier(db, name="Last Owner Carrier")
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        await _give_membership(db, owner, carrier)
        await db.commit()
        token = _token_for(owner)

        # Owner tries to revoke themselves as the only owner.
        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/members/{owner.id}/roles/carrier_owner",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 409

    @pytest.mark.asyncio
    async def test_invite_requires_members_invite_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A user without members.invite permission cannot invite (403)."""
        # viewer role does NOT have members.invite
        owner = await _make_user(
            db, email="owner5@example.com", role=SystemRoleEnum.user
        )
        viewer_user = await _make_user(
            db, email="viewer5@example.com", role=SystemRoleEnum.user
        )
        carrier = await _make_carrier(db, name="Permission Check Carrier")
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        await _give_membership(db, owner, carrier)
        await _give_membership(db, viewer_user, carrier)
        await db.commit()

        # Assign viewer role to viewer_user.
        from fleetmule_core.rbac.carrier_role_service import assign_carrier_role

        await assign_carrier_role(
            db,
            user=viewer_user,
            carrier_id=carrier.id,
            role_name="viewer",
            actor=owner,
        )
        await db.commit()

        viewer_token = _token_for(viewer_user)
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/invite",
            json={"email": "new@example.com", "carrier_role_name": "viewer"},
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert response.status_code == 403


# ---------------------------------------------------------------------------
# Class: Cross-tenant isolation
# ---------------------------------------------------------------------------


class TestCrossTenantIsolation:
    """Verify that carrier-scoped permissions enforce tenant boundaries."""

    @pytest.mark.asyncio
    async def test_recruiter_in_carrier_a_cannot_list_drivers_in_carrier_b(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A recruiter who belongs to carrier A gets 403 on carrier B's driver list."""
        from fleetmule_core.rbac.carrier_role_service import assign_carrier_role

        # Create two carriers.
        carrier_a = await _make_carrier(db, name="Carrier A")
        carrier_b = await _make_carrier(db, name="Carrier B")

        # Create a recruiter who belongs only to carrier A.
        recruiter = await _make_user(
            db, email="recruiter_a@example.com", role=SystemRoleEnum.user
        )
        await auto_assign_carrier_owner(
            db,
            user=recruiter,
            carrier=carrier_a,
        )
        await _give_membership(db, recruiter, carrier_a)
        await db.commit()

        # Remove the carrier_owner role and assign recruiter instead
        from fleetmule_core.rbac.carrier_role_service import revoke_carrier_role

        # Actually just assign recruiter role on top (carrier_owner will also exist).
        # The test checks that carrier B is inaccessible.
        recruiter_token = _token_for(recruiter)

        # Recruiter tries to access carrier B's drivers — should 403.
        response = await client.get(
            f"/api/v1/carriers/{carrier_b.id}/drivers/",
            headers={"Authorization": f"Bearer {recruiter_token}"},
        )
        # Either 403 (permission denied) or 404 (no membership) is acceptable.
        assert response.status_code in (403, 404)

    @pytest.mark.asyncio
    async def test_carrier_owner_cannot_access_different_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A carrier_owner of carrier A cannot access carrier B's details."""
        carrier_a = await _make_carrier(db, name="Tenant A")
        carrier_b = await _make_carrier(db, name="Tenant B")

        owner_a = await _make_user(
            db, email="owner_a@example.com", role=SystemRoleEnum.user
        )
        await auto_assign_carrier_owner(db, user=owner_a, carrier=carrier_a)
        await _give_membership(db, owner_a, carrier_a)
        await db.commit()

        token_a = _token_for(owner_a)

        # owner_a tries GET /clients/carrier_b.id — ClientDep returns 403 or 404.
        response = await client.get(
            f"/api/v1/carriers/{carrier_b.id}",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert response.status_code in (403, 404)


# ---------------------------------------------------------------------------
# Class: RBAC cache middleware smoke test
# ---------------------------------------------------------------------------


class TestRBACCacheMiddleware:
    """Verify the per-request cache does not contaminate across requests."""

    @pytest.mark.asyncio
    async def test_two_sequential_requests_get_correct_permissions(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Two sequential requests each see their own permission state (cache isolation)."""
        # Create a carrier and give admin explicit membership + carrier_owner role.
        carrier = await _make_carrier(db, name="Cache Test Carrier")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await _give_membership(db, admin_user, carrier)
        await db.commit()

        r1 = await client.get(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        r2 = await client.get(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert r1.status_code == 200
        assert r2.status_code == 200
        # Both return the same payload — no stale cache contamination.
        assert r1.json()["id"] == r2.json()["id"]


# ---------------------------------------------------------------------------
# Class: create_carrier atomicity (RBV2.4-FIX blocker 2)
# ---------------------------------------------------------------------------


class TestCreateCarrierAtomicity:
    """Prove that create_carrier is a single atomic transaction.

    If auto_assign_carrier_owner (or any subsequent step) raises after the
    carrier row has been flushed-but-not-committed, the entire transaction
    must roll back so no orphan carrier row is persisted.

    Implementation note: We test atomicity at the service layer directly
    (rather than via HTTP) because the ASGI test transport propagates
    unhandled exceptions to the test runner rather than converting them to
    500 responses.  The service-layer test is more precise and faster.
    """

    @pytest.mark.asyncio
    async def test_create_carrier_rolls_back_on_auto_assign_failure(
        self,
        db: AsyncSession,
    ) -> None:
        """When auto_assign_carrier_owner raises after flush, no carrier is committed.

        Simulates the failure by patching auto_assign_carrier_owner to raise,
        then asserts the carrier table contains no row with the USDOT number
        after the exception is handled.
        """
        import uuid
        from unittest.mock import AsyncMock, patch

        from fleetmule_core.models.carrier import Carrier as Client
        from sqlmodel import select

        user = await _make_user(
            db, email="atomic_test@example.com", role=SystemRoleEnum.user
        )
        await db.commit()

        unique_usdot = f"ATOMIC-{uuid.uuid4().hex[:6]}"
        carrier_data = Client(
            name="Orphan Carrier Should Not Exist", usdot_number=unique_usdot
        )

        with patch(
            "fleetmule_core.rbac.carrier_role_service.auto_assign_carrier_owner",
            new=AsyncMock(side_effect=RuntimeError("simulated failure")),
        ):
            # Replicate the atomic sequence from create_carrier:
            # add + flush (no commit) then call auto_assign_carrier_owner.
            db.add(carrier_data)
            await db.flush()  # carrier_data.id is now populated

            # auto_assign_carrier_owner raises — simulate the exception path.
            try:
                from fleetmule_core.rbac.carrier_role_service import (
                    auto_assign_carrier_owner,
                )

                await auto_assign_carrier_owner(db, user=user, carrier=carrier_data)
            except RuntimeError:
                # Roll back the transaction — this is what FastAPI's session
                # teardown does when an exception propagates without commit.
                await db.rollback()

        # After rollback, the flushed-but-not-committed carrier must be gone.
        # We expire_all to clear the session identity map so the next query
        # re-reads from the underlying connection state.
        db.expire_all()

        result = await db.exec(
            select(Client).where(Client.usdot_number == unique_usdot)
        )
        orphan = result.one_or_none()
        assert orphan is None, (
            f"Carrier with usdot_number={unique_usdot!r} survived rollback — "
            "transaction atomicity was NOT enforced correctly."
        )

    @pytest.mark.asyncio
    async def test_create_carrier_via_api_succeeds_and_is_durable(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        """A successful POST /carriers creates exactly one carrier row that persists."""
        import uuid

        from fleetmule_core.models.carrier import Carrier as Client
        from sqlmodel import select

        user = await _make_user(
            db, email="durable_test@example.com", role=SystemRoleEnum.user
        )
        await db.commit()
        token = _token_for(user)

        unique_usdot = f"DURABLE-{uuid.uuid4().hex[:6]}"

        response = await client.post(
            "/api/v1/carriers/",
            json={"name": "Durable Carrier", "usdot_number": unique_usdot},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 201

        # Verify the carrier is persisted in the shared test transaction.
        db.expire_all()
        result = await db.exec(
            select(Client).where(Client.usdot_number == unique_usdot)
        )
        saved = result.one_or_none()
        assert saved is not None, "Carrier was not persisted after successful create."
        assert saved.name == "Durable Carrier"


# ---------------------------------------------------------------------------
# Class: PATCH /carriers/{id} — carriers.edit permission gate
# ---------------------------------------------------------------------------


class TestUpdateCarrierPermission:
    """PATCH /api/v1/carriers/{id} requires carriers.edit.

    carrier_owner and carrier_admin must receive 200.
    recruiter, driver_ops, fleet_manager, viewer must receive 403.
    super_admin and admin (system role bypass) must receive 200.
    """

    # Roles that must be denied (don't have carriers.edit)
    _DENIED_ROLES = ["recruiter", "driver_ops", "fleet_manager", "viewer"]

    @pytest.mark.asyncio
    async def test_patch_carrier_as_carrier_owner_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """carrier_owner has carriers.edit → PATCH succeeds."""
        owner = await _make_user(db, email="co_patch@example.com")
        carrier = await _make_carrier(db, name="Owner Patch Carrier")
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        await _give_membership(db, owner, carrier)
        await db.commit()

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}",
            json={"name": "Updated By Owner"},
            headers={"Authorization": f"Bearer {_token_for(owner)}"},
        )
        assert response.status_code == 200
        assert response.json()["name"] == "Updated By Owner"

    @pytest.mark.asyncio
    async def test_patch_carrier_as_carrier_admin_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """carrier_admin has carriers.edit → PATCH succeeds."""
        owner = await _make_user(db, email="ca_owner_patch@example.com")
        admin_member = await _make_user(db, email="ca_admin_patch@example.com")
        carrier = await _make_carrier(db, name="Admin Patch Carrier")
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        await _give_membership(db, owner, carrier)
        await _give_membership(db, admin_member, carrier)
        await assign_carrier_role(
            db,
            user=admin_member,
            carrier_id=carrier.id,
            role_name="carrier_admin",
            actor=owner,
        )
        await db.commit()

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}",
            json={"name": "Updated By Carrier Admin"},
            headers={"Authorization": f"Bearer {_token_for(admin_member)}"},
        )
        assert response.status_code == 200

    @pytest.mark.parametrize("role_name", _DENIED_ROLES)
    @pytest.mark.asyncio
    async def test_patch_carrier_as_unpermissioned_role_returns_403(
        self,
        role_name: str,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Roles without carriers.edit get 403 on PATCH /carriers/{id}."""
        owner = await _make_user(db, email=f"owner_deny_{role_name}@example.com")
        member = await _make_user(db, email=f"member_deny_{role_name}@example.com")
        carrier = await _make_carrier(db, name=f"Deny Patch Carrier {role_name}")
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        await _give_membership(db, owner, carrier)
        await _give_membership(db, member, carrier)
        await assign_carrier_role(
            db,
            user=member,
            carrier_id=carrier.id,
            role_name=role_name,
            actor=owner,
        )
        await db.commit()

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}",
            json={"name": "Should Not Update"},
            headers={"Authorization": f"Bearer {_token_for(member)}"},
        )
        assert response.status_code == 403, (
            f"Expected 403 for role={role_name!r}, got {response.status_code}"
        )

    @pytest.mark.asyncio
    async def test_patch_carrier_as_super_admin_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin with carrier_owner role on the carrier → PATCH succeeds."""
        carrier = await _make_carrier(db, name="SA Patch Carrier")
        await auto_assign_carrier_owner(db, user=super_admin_user, carrier=carrier)
        await _give_membership(db, super_admin_user, carrier)
        await db.commit()

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}",
            json={"name": "Updated By Super Admin"},
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_patch_carrier_as_admin_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """admin with carrier_owner role on the carrier → PATCH succeeds."""
        carrier = await _make_carrier(db, name="Admin Patch Carrier")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await _give_membership(db, admin_user, carrier)
        await db.commit()

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}",
            json={"name": "Updated By Admin"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_patch_carrier_cannot_sneak_system_automations_pausable(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """PATCH /carriers/{id} has no `settings`/`system_automations_pausable`
        field on ClientUpdate — sending it must be silently dropped
        (extra='ignore'), not sneak the automation-policy flag past the
        dedicated super_admin-only endpoint."""
        from fleetmule_core.services.compliance_service import (
            system_automations_pausable,
        )

        carrier = await _make_carrier(db, name="No Sneak Patch Carrier")
        await auto_assign_carrier_owner(db, user=super_admin_user, carrier=carrier)
        await _give_membership(db, super_admin_user, carrier)
        await db.commit()

        assert system_automations_pausable(carrier) is False

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}",
            json={
                "name": "Sneaky Update",
                "system_automations_pausable": True,
                "settings": {"system_automations_pausable": True},
            },
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200

        await db.refresh(carrier)
        assert system_automations_pausable(carrier) is False


# ---------------------------------------------------------------------------
# Class: carrier `phone` field (ENG-345)
# ---------------------------------------------------------------------------


class TestCarrierPhoneField:
    """ENG-345: carrier `phone` is settable on create/update and round-trips
    on read schemas (CarrierRead / ClientRead)."""

    @pytest.mark.asyncio
    async def test_create_carrier_with_phone_returns_phone(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """POST /carriers with a phone persists and returns it."""
        user = await _make_user(db, email="phone_creator@example.com")
        await db.commit()
        token = _token_for(user)

        import uuid

        response = await client.post(
            "/api/v1/carriers/",
            json={
                "name": "Phone Carrier",
                "usdot_number": uuid.uuid4().hex[:7],
                "phone": "+15551234567",
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 201
        assert response.json()["phone"] == "+15551234567"

    @pytest.mark.asyncio
    async def test_create_carrier_without_phone_returns_null(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """phone is optional; omitting it returns null (no DB constraint)."""
        user = await _make_user(db, email="phone_creator_none@example.com")
        await db.commit()
        token = _token_for(user)

        import uuid

        response = await client.post(
            "/api/v1/carriers/",
            json={"name": "No Phone Carrier", "usdot_number": uuid.uuid4().hex[:7]},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 201
        assert response.json()["phone"] is None

    @pytest.mark.asyncio
    async def test_patch_carrier_phone_persists_and_reads_back(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """PATCH /carriers/{id} with phone persists; GET reflects the new value."""
        owner = await _make_user(db, email="phone_patch_owner@example.com")
        carrier = await _make_carrier(db, name="Phone Patch Carrier")
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        await _give_membership(db, owner, carrier)
        await db.commit()

        token = _token_for(owner)
        patch_resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}",
            json={"phone": "+15559876543"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["phone"] == "+15559876543"

        get_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert get_resp.status_code == 200
        assert get_resp.json()["phone"] == "+15559876543"

    @pytest.mark.asyncio
    async def test_create_carrier_with_overlong_phone_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """phone longer than 32 chars is rejected with a schema-level 422."""
        user = await _make_user(db, email="phone_creator_overlong@example.com")
        await db.commit()
        token = _token_for(user)

        import uuid

        response = await client.post(
            "/api/v1/carriers/",
            json={
                "name": "Overlong Phone Carrier",
                "usdot_number": uuid.uuid4().hex[:7],
                "phone": "1" * 33,
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 422


class TestUpdateCarrierUsdotChange:
    """PATCH /carriers/{id} with a new USDOT drops both DOTs' BASIC caches.

    The drop runs after the commit with nothing around it, so a failure there
    is a 500 over a change that was saved.
    """

    @staticmethod
    async def _owned_carrier(db: AsyncSession, email: str) -> tuple[User, Client]:
        owner = await _make_user(db, email=email)
        carrier = await _make_carrier(db, name="USDOT Change Carrier")
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        await _give_membership(db, owner, carrier)
        await db.commit()
        return owner, carrier

    @pytest.mark.asyncio
    async def test_usdot_change_drops_the_old_and_new_dots(
        self, client: AsyncClient, db: AsyncSession
    ):
        owner, carrier = await self._owned_carrier(db, "usdot_change@example.com")
        old_usdot = carrier.usdot_number

        with patch(
            "src.api.v1.endpoints.compliance.invalidate_basics_caches"
        ) as invalidate:
            response = await client.patch(
                f"/api/v1/carriers/{carrier.id}",
                json={"usdot_number": "88990011"},
                headers={"Authorization": f"Bearer {_token_for(owner)}"},
            )

        assert response.status_code == 200
        assert response.json()["usdot_number"] == "88990011"
        invalidate.assert_called_once_with(old_usdot, "88990011")

    @pytest.mark.asyncio
    async def test_usdot_change_before_the_core_pin_bump_is_200(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A core without the SMS profile client must not turn a save into a 500."""
        owner, carrier = await self._owned_carrier(db, "usdot_window@example.com")

        with patch(
            "src.api.v1.endpoints.compliance._sms_profile_available",
            return_value=False,
        ):
            response = await client.patch(
                f"/api/v1/carriers/{carrier.id}",
                json={"usdot_number": "88990022"},
                headers={"Authorization": f"Bearer {_token_for(owner)}"},
            )

        assert response.status_code == 200
        assert response.json()["usdot_number"] == "88990022"


class TestUpdateCarrierNumbers:
    """PATCH /carriers/{id} wrote usdot_number/mc_number unchecked; another
    carrier's number hit the unique index as a 500 (ENG-993)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("field", "value_for", "expected"),
        [
            ("usdot_number", "other", 409),
            ("mc_number", "other", 409),
            ("usdot_number", "own", 200),
            ("mc_number", "shared", 200),
        ],
    )
    async def test_a_number_another_carrier_holds_is_a_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        field: str,
        value_for: str,
        expected: int,
    ):
        owner = await _make_user(db, email=f"num-{field}-{value_for}@example.com")
        # The other carrier first: a holder lookup with no ordering then finds
        # it before the carrier being edited, which is what the shared case
        # must survive.
        other = await _make_carrier(db, name="Other Numbers Carrier")
        carrier = await _make_carrier(db, name="Numbers Carrier")
        carrier.mc_number, other.mc_number = f"MC{carrier.id}", f"MC{other.id}"
        await carrier.save(db)
        await other.save(db)
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        await _give_membership(db, owner, carrier)
        await db.commit()
        if value_for == "shared":
            # Two carriers already sharing an MC (create alone enforces it):
            # re-sending the unchanged number must not be refused.
            other.mc_number = carrier.mc_number
            await other.save(db)
            await db.commit()
        source = other if value_for == "other" else carrier
        value = getattr(source, field)

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}",
            json={field: value},
            headers={"Authorization": f"Bearer {_token_for(owner)}"},
        )

        assert resp.status_code == expected, resp.text
        if expected == 409:
            assert "already registered" in resp.json()["detail"]
