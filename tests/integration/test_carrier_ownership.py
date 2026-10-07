"""Integration tests for RBV2.9 — single carrier owner + transfer ownership.

Covers:
- ``POST /carriers`` sets ``carrier.owner_id`` to the creator.
- ``balance_service.resolve_billing_owner`` resolves the ``owner_id`` user.
- ``POST /carriers/{carrier_id}/transfer-ownership`` happy path, permission
  gating, and validation errors.
- Post-transfer billing access flips: the new owner gains
  ``/users/me/billing/balance`` access and the old owner (demoted to
  ``carrier_admin``) loses it.
- The carrier's paid subscription follows the transfer, so the new owner is not
  sent back through the "choose a plan" onboarding step.
- ``members/invite`` and ``members/{user_id}/roles`` reject the
  ``carrier_owner`` role name with a clean 400 (ownership is transfer-only).
"""

from datetime import timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.onboarding import CarrierOnboardingState, OnboardingStep
from fleetmule_core.models.subscription import CarrierSubscription, SubscriptionStatus
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_admin_service import create_custom_carrier_role
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from fleetmule_core.services.billing import balance_service, subscription_service
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash
from tests.conftest import give_carrier_access

pytestmark = pytest.mark.asyncio

# Guard: the subscription/pricing hand-off runs inside core's
# ``transfer_carrier_owner``, and lands in core before the pin here is bumped.
# Same shape as the usage guards in test_usage.py — the test starts running by
# itself once the installed core carries the helpers.
_SUBSCRIPTION_TRANSFER_AVAILABLE = hasattr(
    subscription_service, "transfer_subscription"
)

_skip_if_no_subscription_transfer = pytest.mark.skipif(
    not _SUBSCRIPTION_TRANSFER_AVAILABLE,
    reason=(
        "subscription_service.transfer_subscription not available in the "
        "installed core version"
    ),
)

_usdot_counter = 20000000  # incremented per carrier to keep usdot_number unique


async def _make_user(
    db: AsyncSession, *, email: str, role: SystemRoleEnum = SystemRoleEnum.user
) -> User:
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
    return create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=24)
    )


async def _make_carrier(
    db: AsyncSession, *, name: str = "Ownership Test Carrier"
) -> Client:
    global _usdot_counter
    _usdot_counter += 1
    carrier = Client(
        name=name, usdot_number=str(_usdot_counter), driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


async def _give_membership(db: AsyncSession, user: User, carrier: Client) -> None:
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)


class TestCreateCarrierSetsOwner:
    async def test_create_carrier_sets_owner_id_to_creator(
        self, client: AsyncClient, db: AsyncSession
    ):
        user = await _make_user(db, email="creator_owner@example.com")
        await db.commit()
        token = _token_for(user)

        resp = await client.post(
            "/api/v1/carriers/",
            json={"name": "Creator Owned Carrier", "usdot_number": "OWNER0001"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["owner_id"] == user.id
        assert body["owner"]["id"] == user.id
        assert body["owner"]["email"] == user.email

        # GET reflects the same owner.
        get_resp = await client.get(
            f"/api/v1/carriers/{body['id']}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert get_resp.status_code == 200
        assert get_resp.json()["owner_id"] == user.id


class TestResolveBillingOwner:
    async def test_resolve_billing_owner_returns_owner_id_user(
        self, db: AsyncSession, test_user: User
    ):
        carrier = await _make_carrier(db, name="Billing Owner Resolve Carrier")
        await give_carrier_access(db, test_user, carrier)

        owner = await balance_service.resolve_billing_owner(db, carrier.id)
        assert owner is not None
        assert owner.id == test_user.id


class TestTransferOwnership:
    async def test_sitting_owner_can_transfer(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        new_owner = await _make_user(db, email="new_owner_1@example.com")
        carrier = await _make_carrier(db, name="Transfer Happy Path Carrier")
        await give_carrier_access(db, test_user, carrier)
        await _give_membership(db, new_owner, carrier)
        await assign_carrier_role(db, new_owner, carrier.id, "viewer", actor=test_user)
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/transfer-ownership",
            json={"new_owner_user_id": new_owner.id},
            headers={"Authorization": f"Bearer {_token_for(test_user)}"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["owner_id"] == new_owner.id
        assert body["owner"]["email"] == new_owner.email

        await db.refresh(carrier)
        assert carrier.owner_id == new_owner.id

    async def test_non_owner_member_gets_403(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        """A carrier_admin (holds no carriers.transfer_ownership) can't transfer."""
        admin_member = await _make_user(db, email="carrier_admin_member@example.com")
        target = await _make_user(db, email="transfer_target_1@example.com")
        carrier = await _make_carrier(db, name="Non Owner Transfer Carrier")
        await give_carrier_access(db, test_user, carrier)
        await _give_membership(db, admin_member, carrier)
        await _give_membership(db, target, carrier)
        await assign_carrier_role(
            db, admin_member, carrier.id, "carrier_admin", actor=test_user
        )
        await assign_carrier_role(db, target, carrier.id, "viewer", actor=test_user)
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/transfer-ownership",
            json={"new_owner_user_id": target.id},
            headers={"Authorization": f"Bearer {_token_for(admin_member)}"},
        )
        assert resp.status_code == 403

    async def test_carrier_owner_role_holder_not_sitting_owner_gets_403(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Exercises the endpoint's in-handler "are you the sitting owner"
        guard, not the ``carriers.transfer_ownership`` permission gate.

        User B is granted the ``carrier_owner`` ROLE directly (via
        ``auto_assign_carrier_owner``), which is enough to satisfy the
        permission dependency on the route. But ``carrier.owner_id`` still
        points at user A, so B is not the sitting owner and must still be
        rejected by the handler's own ``carrier.owner_id != current_user.id``
        check.
        """
        owner_a = await _make_user(db, email="sitting_owner_a@example.com")
        role_holder_b = await _make_user(
            db, email="role_holder_not_owner_b@example.com"
        )
        target = await _make_user(db, email="transfer_target_role_holder@example.com")
        carrier = await _make_carrier(db, name="Role Holder Not Owner Carrier")

        await give_carrier_access(db, owner_a, carrier)
        await _give_membership(db, role_holder_b, carrier)
        await auto_assign_carrier_owner(db, user=role_holder_b, carrier=carrier)
        await _give_membership(db, target, carrier)
        await assign_carrier_role(db, target, carrier.id, "viewer", actor=owner_a)
        await db.commit()
        await db.refresh(carrier)

        # Sanity check: B did NOT become the sitting owner just by holding
        # the role — owner_id still belongs to A.
        assert carrier.owner_id == owner_a.id

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/transfer-ownership",
            json={"new_owner_user_id": target.id},
            headers={"Authorization": f"Bearer {_token_for(role_holder_b)}"},
        )
        assert resp.status_code == 403

    async def test_unauthenticated_request_gets_401(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        carrier = await _make_carrier(db, name="Unauthenticated Transfer Carrier")
        await give_carrier_access(db, test_user, carrier)
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/transfer-ownership",
            json={"new_owner_user_id": test_user.id},
        )
        assert resp.status_code == 401

    async def test_system_admin_not_sitting_owner_is_still_refused(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Holding ``carrier_owner`` is not being the owner, super_admin or not.

        ``c657426c`` removed the handler's ``is_system_admin`` branch, so the
        only caller who may transfer is the sitting ``owner_id``. This is the
        reachable case that removal turned from a bypass into a refusal: the
        route's ``carriers.transfer_ownership`` gate is satisfied — the
        super_admin has been granted ``carrier_owner`` here — and the handler
        still refuses because a different user is the sitting owner.

        Pinned as a refusal rather than deleted: an admin bypass reappearing at
        either layer is what this asserts against.
        """
        owner_a = await _make_user(db, email="sitting_owner_for_admin_test@example.com")
        super_admin = await _make_user(
            db,
            email="super_admin_not_owner@example.com",
            role=SystemRoleEnum.super_admin,
        )
        target = await _make_user(db, email="transfer_target_for_admin@example.com")
        carrier = await _make_carrier(db, name="Super Admin Bypass Carrier")

        await give_carrier_access(db, owner_a, carrier)
        await _give_membership(db, super_admin, carrier)
        await auto_assign_carrier_owner(db, user=super_admin, carrier=carrier)
        await _give_membership(db, target, carrier)
        await assign_carrier_role(db, target, carrier.id, "viewer", actor=owner_a)
        await db.commit()
        await db.refresh(carrier)

        assert carrier.owner_id == owner_a.id

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/transfer-ownership",
            json={"new_owner_user_id": target.id},
            headers={"Authorization": f"Bearer {_token_for(super_admin)}"},
        )
        assert resp.status_code == 403
        assert "current carrier owner" in resp.json()["detail"]
        await db.refresh(carrier)
        assert carrier.owner_id == owner_a.id, "ownership moved despite the refusal"

    async def test_non_member_target_gets_400(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        outsider = await _make_user(db, email="outsider_not_member@example.com")
        carrier = await _make_carrier(db, name="Non Member Target Carrier")
        await give_carrier_access(db, test_user, carrier)
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/transfer-ownership",
            json={"new_owner_user_id": outsider.id},
            headers={"Authorization": f"Bearer {_token_for(test_user)}"},
        )
        assert resp.status_code == 400

    async def test_core_service_permission_denied_maps_to_403(
        self, client: AsyncClient, db: AsyncSession
    ):
        """The endpoint's own guards (permission gate + sitting-owner check)
        both pass here — the ``PermissionDenied`` in this test comes from
        deeper inside ``carrier_ownership_service.transfer_carrier_owner``,
        when it tries to demote the previous owner and discovers the actor
        lacks ``members.assign_role``.

        This is reachable when a custom carrier role grants
        ``carriers.transfer_ownership`` without also granting
        ``members.assign_role`` — unlike the built-in ``carrier_owner`` role,
        which always grants every carrier permission together. It is an
        authorization failure (not a resource conflict), so the endpoint
        maps it to 403.
        """
        owner_a = await _make_user(db, email="core_denied_owner_a@example.com")
        actor_b = await _make_user(db, email="core_denied_actor_b@example.com")
        target = await _make_user(db, email="core_denied_target@example.com")
        carrier = await _make_carrier(db, name="Core Service Permission Denied Carrier")

        await give_carrier_access(
            db, owner_a, carrier
        )  # owner_a: carrier_owner + owner_id
        await _give_membership(db, actor_b, carrier)
        await _give_membership(db, target, carrier)
        await assign_carrier_role(db, target, carrier.id, "viewer", actor=owner_a)

        # Custom role: only the transfer-ownership permission, deliberately
        # missing members.assign_role.
        custom_role = await create_custom_carrier_role(
            db,
            carrier_id=carrier.id,
            name="transfer_only",
            description="Can initiate transfers but cannot manage members",
            permission_keys=["carriers.transfer_ownership"],
            actor=owner_a,
        )
        await assign_carrier_role(
            db, actor_b, carrier.id, custom_role.name, actor=owner_a
        )
        # actor_b is made the sitting owner directly (bypassing the normal
        # transfer flow) so the in-handler owner check passes, isolating the
        # core-service PermissionDenied this test targets.
        carrier.owner_id = actor_b.id
        await carrier.save(db)
        await db.commit()
        await db.refresh(carrier)
        assert carrier.owner_id == actor_b.id

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/transfer-ownership",
            json={"new_owner_user_id": target.id},
            headers={"Authorization": f"Bearer {_token_for(actor_b)}"},
        )
        assert resp.status_code == 403

    async def test_after_transfer_new_owner_gains_billing_old_owner_loses_it(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        new_owner = await _make_user(db, email="new_owner_billing@example.com")
        carrier = await _make_carrier(db, name="Transfer Billing Flip Carrier")
        await give_carrier_access(db, test_user, carrier)
        await _give_membership(db, new_owner, carrier)
        await assign_carrier_role(db, new_owner, carrier.id, "viewer", actor=test_user)
        await db.commit()

        old_owner_token = _token_for(test_user)
        new_owner_token = _token_for(new_owner)

        # Before transfer: old owner has balance access, new owner does not.
        pre_old = await client.get(
            "/api/v1/users/me/billing/balance",
            headers={"Authorization": f"Bearer {old_owner_token}"},
        )
        assert pre_old.status_code == 200
        pre_new = await client.get(
            "/api/v1/users/me/billing/balance",
            headers={"Authorization": f"Bearer {new_owner_token}"},
        )
        assert pre_new.status_code == 403

        transfer_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/transfer-ownership",
            json={"new_owner_user_id": new_owner.id},
            headers={"Authorization": f"Bearer {old_owner_token}"},
        )
        assert transfer_resp.status_code == 200

        # After transfer: new owner has balance access.
        post_new = await client.get(
            "/api/v1/users/me/billing/balance",
            headers={"Authorization": f"Bearer {new_owner_token}"},
        )
        assert post_new.status_code == 200

        # Old owner is demoted to carrier_admin and loses billing access.
        post_old = await client.get(
            "/api/v1/users/me/billing/balance",
            headers={"Authorization": f"Bearer {old_owner_token}"},
        )
        assert post_old.status_code == 403

        members_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/members",
            headers={"Authorization": f"Bearer {new_owner_token}"},
        )
        assert members_resp.status_code == 200
        members_by_id = {m["user_id"]: m for m in members_resp.json()}
        assert "carrier_admin" in members_by_id[test_user.id]["roles"]
        assert "carrier_owner" not in members_by_id[test_user.id]["roles"]
        assert "carrier_owner" in members_by_id[new_owner.id]["roles"]


class TestTransferBalanceFollowsCarrier:
    """RBV2.9 — the outgoing owner's prepaid balance follows the carrier."""

    async def test_transfer_moves_prepaid_balance_to_new_owner(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        new_owner = await _make_user(db, email="balance_follows_new@example.com")
        carrier = await _make_carrier(db, name="Balance Follows Carrier")
        await give_carrier_access(db, test_user, carrier)
        await _give_membership(db, new_owner, carrier)
        await assign_carrier_role(db, new_owner, carrier.id, "viewer", actor=test_user)
        # Outgoing owner has $50.00 prepaid.
        await balance_service.credit(db, test_user.id, 5000, description="top-up")
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/transfer-ownership",
            json={"new_owner_user_id": new_owner.id},
            headers={"Authorization": f"Bearer {_token_for(test_user)}"},
        )
        assert resp.status_code == 200

        # New owner sees the $50.00; the balance followed the carrier.
        new_balance = await client.get(
            "/api/v1/users/me/billing/balance",
            headers={"Authorization": f"Bearer {_token_for(new_owner)}"},
        )
        assert new_balance.status_code == 200
        assert new_balance.json()["balance_cents"] == 5000

        # Outgoing owner's account is drained to zero.
        old_account = await balance_service.get_account(db, test_user.id)
        assert old_account is not None
        assert old_account.balance_cents == 0

    async def test_shared_balance_across_carriers_returns_409(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        new_owner = await _make_user(db, email="shared_balance_new@example.com")
        carrier = await _make_carrier(db, name="Shared Balance Carrier A")
        # Same owner also owns a second carrier — the balance is shared, so the
        # per-carrier amount to move is ambiguous and the transfer is blocked.
        carrier_b = await _make_carrier(db, name="Shared Balance Carrier B")
        await give_carrier_access(db, test_user, carrier)
        await give_carrier_access(db, test_user, carrier_b)
        await _give_membership(db, new_owner, carrier)
        await assign_carrier_role(db, new_owner, carrier.id, "viewer", actor=test_user)
        await balance_service.credit(db, test_user.id, 5000, description="top-up")
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/transfer-ownership",
            json={"new_owner_user_id": new_owner.id},
            headers={"Authorization": f"Bearer {_token_for(test_user)}"},
        )
        assert resp.status_code == 409

        # Nothing moved: the owner still owns the carrier and keeps the balance.
        await db.refresh(carrier)
        assert carrier.owner_id == test_user.id
        old_account = await balance_service.get_account(db, test_user.id)
        assert old_account.balance_cents == 5000


class TestOwnerRoleAssignmentRejected:
    """Direct assignment of the ``carrier_owner`` role is transfer-only."""

    async def test_invite_with_carrier_owner_role_returns_400(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        carrier = await _make_carrier(db, name="Invite Owner Reject Carrier")
        await give_carrier_access(db, test_user, carrier)
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/invite",
            json={
                "email": "invited_as_owner@example.com",
                "carrier_role_name": "carrier_owner",
            },
            headers={"Authorization": f"Bearer {_token_for(test_user)}"},
        )
        assert resp.status_code == 400

    async def test_assign_member_role_with_carrier_owner_returns_400(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        member = await _make_user(db, email="assign_owner_reject_member@example.com")
        carrier = await _make_carrier(db, name="Assign Owner Reject Carrier")
        await give_carrier_access(db, test_user, carrier)
        await _give_membership(db, member, carrier)
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/{member.id}/roles",
            json={"carrier_role_name": "carrier_owner"},
            headers={"Authorization": f"Bearer {_token_for(test_user)}"},
        )
        assert resp.status_code == 400


class TestMollyServiceRoleAssignmentRejected:
    """Molly's service role is never given to a person, by either route.

    Both routes reach ``assign_carrier_role``, which refuses the role too — but
    as a raw ``PermissionDenied``. The routes pre-check it for a clean 400, the
    same way they pre-check ``carrier_owner``. These run at any core pin: the
    refusal happens before the role is looked up, so they do not depend on the
    seed having created ``molly_agent`` yet.
    """

    async def test_invite_with_molly_agent_role_returns_400(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        carrier = await _make_carrier(db, name="Invite Molly Reject Carrier")
        await give_carrier_access(db, test_user, carrier)
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/invite",
            json={
                "email": "invited_as_molly@example.com",
                "carrier_role_name": "molly_agent",
            },
            headers={"Authorization": f"Bearer {_token_for(test_user)}"},
        )
        assert resp.status_code == 400
        # The pre-check's own message — not a RoleNotFound that happens to
        # share the status code on a pin where the role is not seeded.
        assert "service role" in resp.json()["detail"]

    async def test_assign_member_role_with_molly_agent_returns_400(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        member = await _make_user(db, email="assign_molly_reject_member@example.com")
        carrier = await _make_carrier(db, name="Assign Molly Reject Carrier")
        await give_carrier_access(db, test_user, carrier)
        await _give_membership(db, member, carrier)
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/{member.id}/roles",
            json={"carrier_role_name": "molly_agent"},
            headers={"Authorization": f"Bearer {_token_for(test_user)}"},
        )
        assert resp.status_code == 400
        assert "service role" in resp.json()["detail"]

    async def test_assigning_an_ordinary_role_still_works(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        """The exempt side — the refusal must not have refused everything."""
        member = await _make_user(db, email="assign_viewer_ok_member@example.com")
        carrier = await _make_carrier(db, name="Assign Viewer OK Carrier")
        await give_carrier_access(db, test_user, carrier)
        await _give_membership(db, member, carrier)
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/{member.id}/roles",
            json={"carrier_role_name": "viewer"},
            headers={"Authorization": f"Bearer {_token_for(test_user)}"},
        )
        assert resp.status_code in (200, 201), resp.text


@_skip_if_no_subscription_transfer
class TestTransferOwnershipCarriesSubscription:
    """The plan someone else set the carrier up on stays with the carrier.

    Reproduces the reported flow: a safety manager creates the carrier and pays
    for the subscription, then hands ownership to the real owner — who used to
    be met by the onboarding wizard demanding they pick a tier and pay again,
    because the subscription is keyed on the owner *user*.
    """

    async def test_subscription_and_plan_step_survive_the_transfer(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        new_owner = await _make_user(db, email="carrier_real_owner@example.com")
        carrier = await _make_carrier(db, name="Subscription Transfer Carrier")
        await give_carrier_access(db, test_user, carrier)
        await _give_membership(db, new_owner, carrier)
        await assign_carrier_role(db, new_owner, carrier.id, "viewer", actor=test_user)

        # The safety manager subscribed and finished the plan step.
        await CarrierSubscription(
            user_id=test_user.id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_transfer_test",
        ).save(db)
        await CarrierOnboardingState(
            client_id=carrier.id,
            completed_steps=[OnboardingStep.select_plan],
            skipped_steps=[],
            current_step=None,
        ).save(db)
        await db.commit()

        # Ids read before expiring the session below — an expired ORM attribute
        # would try to lazy-load synchronously and blow up on the async session.
        carrier_id, old_owner_id = carrier.id, test_user.id
        new_owner_id, new_owner_token = new_owner.id, _token_for(new_owner)

        resp = await client.post(
            f"/api/v1/carriers/{carrier_id}/transfer-ownership",
            json={"new_owner_user_id": new_owner_id},
            headers={"Authorization": f"Bearer {_token_for(test_user)}"},
        )
        assert resp.status_code == 200

        db.expire_all()
        assert await subscription_service.get_subscription(db, old_owner_id) is None
        moved = await subscription_service.get_subscription(db, new_owner_id)
        assert moved is not None
        assert moved.status == SubscriptionStatus.active
        assert moved.stripe_subscription_id == "sub_transfer_test"

        # The new owner is not asked to choose a plan: onboarding's self-heal
        # finds their (inherited) live subscription and leaves the step done.
        onboarding_resp = await client.get(
            f"/api/v1/carriers/{carrier_id}/onboarding",
            headers={"Authorization": f"Bearer {new_owner_token}"},
        )
        assert onboarding_resp.status_code == 200
        body = onboarding_resp.json()
        assert OnboardingStep.select_plan in body["completed_steps"]
        assert OnboardingStep.select_plan not in body["remaining_steps"]
