"""Integration tests for carrier soft-delete behaviour.

Covers:
- DELETE /api/v1/carriers/{id} returns 200 and sets deleted_at (row retained).
- After soft-delete: GET single carrier returns 404.
- After soft-delete: carriers list and admin list omit the deleted carrier.
- A second DELETE on an already-deleted carrier returns 404.
- Permission: `system.carriers.delete` alone is not enough — only the carrier
  owner (by `carrier.owner_id` or the `carrier_owner` carrier role) or
  platform staff (`super_admin`/`admin`) may delete a carrier; any other
  member or non-member gets 403.
"""

from datetime import timedelta

import fleetmule_core.integrations.stripe as core_stripe
import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_permit_card import CarrierPermitCard
from fleetmule_core.models.subscription import CarrierSubscription, SubscriptionStatus
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from fleetmule_core.services.billing import subscription_service
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_usdot_counter = 90000000


async def _make_user(
    db: AsyncSession,
    *,
    email: str,
    role: SystemRoleEnum = SystemRoleEnum.user,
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
    # As after the 2FA step: an admin's token without the claim holds no admin
    # power (ENG-1067).
    return create_access_token(
        subject=user.id, expires_delta=timedelta(hours=24), mfa=True
    )


async def _make_carrier(db: AsyncSession, *, name: str = "SD Carrier") -> Client:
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


# ---------------------------------------------------------------------------
# Soft-delete tests
# ---------------------------------------------------------------------------


class TestCarrierSoftDelete:
    """DELETE /api/v1/carriers/{id} — soft-delete behaviour."""

    @pytest.mark.asyncio
    async def test_delete_returns_200_and_sets_deleted_at(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """DELETE sets deleted_at, returns 200, and retains the row in the DB."""
        carrier = await _make_carrier(db, name="SoftDel Carrier")
        carrier_id = carrier.id  # capture before commit expires attrs
        await auto_assign_carrier_owner(db, user=super_admin_user, carrier=carrier)
        await _give_membership(db, super_admin_user, carrier)
        await db.commit()

        response = await client.delete(
            f"/api/v1/carriers/{carrier_id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200

        # Row must still exist in the DB with deleted_at set.
        db.expire_all()
        result = await db.execute(select(Client).where(Client.id == carrier_id))
        row = result.scalars().one_or_none()
        assert row is not None, "Carrier row was hard-deleted instead of soft-deleted"
        assert row.deleted_at is not None

    @pytest.mark.asyncio
    async def test_get_soft_deleted_carrier_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """GET /carriers/{id} returns 404 after soft-delete."""
        carrier = await _make_carrier(db, name="Get404 Carrier")
        await auto_assign_carrier_owner(db, user=super_admin_user, carrier=carrier)
        await _give_membership(db, super_admin_user, carrier)
        await db.commit()

        # Delete it.
        del_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert del_resp.status_code == 200

        # GET should now 404.
        get_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert get_resp.status_code == 404

    @pytest.mark.asyncio
    async def test_carriers_list_omits_soft_deleted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """GET /carriers list does not include soft-deleted carriers."""
        carrier = await _make_carrier(db, name="ListOmit Carrier")
        await auto_assign_carrier_owner(db, user=super_admin_user, carrier=carrier)
        await _give_membership(db, super_admin_user, carrier)
        await db.commit()

        # Delete the carrier.
        del_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert del_resp.status_code == 200

        # List should not contain the deleted carrier.
        list_resp = await client.get(
            "/api/v1/carriers/",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert list_resp.status_code == 200
        carrier_ids = [c["id"] for c in list_resp.json()["items"]]
        assert carrier.id not in carrier_ids

    @pytest.mark.asyncio
    async def test_admin_list_omits_soft_deleted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """GET /admin/carriers list does not include soft-deleted carriers."""
        carrier = await _make_carrier(db, name="AdminOmit Carrier")
        await db.commit()

        # Delete the carrier.
        del_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert del_resp.status_code == 200

        # Admin list should not contain the deleted carrier.
        list_resp = await client.get(
            "/api/v1/admin/carriers",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert list_resp.status_code == 200
        carrier_ids = [c["id"] for c in list_resp.json()["items"]]
        assert carrier.id not in carrier_ids

    @pytest.mark.asyncio
    async def test_second_delete_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Deleting an already soft-deleted carrier returns 404."""
        carrier = await _make_carrier(db, name="DoubleDel Carrier")
        await auto_assign_carrier_owner(db, user=super_admin_user, carrier=carrier)
        await _give_membership(db, super_admin_user, carrier)
        await db.commit()

        # First delete.
        first_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert first_resp.status_code == 200

        # Second delete.
        second_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert second_resp.status_code == 404


class TestCarrierSoftDeletePermissions:
    """Permission checks for DELETE /api/v1/carriers/{id}."""

    @pytest.mark.asyncio
    async def test_delete_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Unauthenticated request to DELETE /carriers/{id} returns 401."""
        carrier = await _make_carrier(db, name="NoAuth Carrier")
        await db.commit()

        response = await client.delete(f"/api/v1/carriers/{carrier.id}")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_delete_as_super_admin_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin has system.carriers.delete and can soft-delete a carrier."""
        carrier = await _make_carrier(db, name="SA Del Carrier")
        await auto_assign_carrier_owner(db, user=super_admin_user, carrier=carrier)
        await _give_membership(db, super_admin_user, carrier)
        await db.commit()

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_delete_as_non_member_user_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A `user`-role account with no membership/role on the carrier is 403'd
        even though `system.carriers.delete` is granted to every `user`."""
        carrier = await _make_carrier(db, name="NonMemberUser Carrier")
        outsider = await _make_user(
            db, email="outsider-user@example.com", role=SystemRoleEnum.user
        )
        carrier_id = carrier.id
        await db.commit()

        response = await client.delete(
            f"/api/v1/carriers/{carrier_id}",
            headers={"Authorization": f"Bearer {_token_for(outsider)}"},
        )
        assert response.status_code == 403

        db.expire_all()
        row = (
            await db.execute(select(Client).where(Client.id == carrier_id))
        ).scalar_one()
        assert row.deleted_at is None

    @pytest.mark.asyncio
    async def test_delete_as_non_member_manager_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A `manager`-role account with no membership/role on the carrier is
        403'd too — `system.carriers.delete` alone is not ownership."""
        carrier = await _make_carrier(db, name="NonMemberManager Carrier")
        outsider = await _make_user(
            db, email="outsider-manager@example.com", role=SystemRoleEnum.manager
        )
        carrier_id = carrier.id
        await db.commit()

        response = await client.delete(
            f"/api/v1/carriers/{carrier_id}",
            headers={"Authorization": f"Bearer {_token_for(outsider)}"},
        )
        assert response.status_code == 403

        db.expire_all()
        row = (
            await db.execute(select(Client).where(Client.id == carrier_id))
        ).scalar_one()
        assert row.deleted_at is None

    @pytest.mark.asyncio
    async def test_delete_as_carrier_admin_member_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
    ):
        """A `carrier_admin` member (not the owner) cannot delete the carrier."""
        carrier = await _make_carrier(db, name="CarrierAdminMember Carrier")
        member = await _make_user(
            db, email="carrier-admin-member@example.com", role=SystemRoleEnum.user
        )
        await auto_assign_carrier_owner(db, user=super_admin_user, carrier=carrier)
        await assign_carrier_role(
            db,
            user=member,
            carrier_id=carrier.id,
            role_name="carrier_admin",
            actor=super_admin_user,
        )
        carrier_id = carrier.id
        await db.commit()

        response = await client.delete(
            f"/api/v1/carriers/{carrier_id}",
            headers={"Authorization": f"Bearer {_token_for(member)}"},
        )
        assert response.status_code == 403

        db.expire_all()
        row = (
            await db.execute(select(Client).where(Client.id == carrier_id))
        ).scalar_one()
        assert row.deleted_at is None

    @pytest.mark.asyncio
    async def test_delete_as_owner_user_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A `user`-role account that owns the carrier (both `owner_id` and the
        `carrier_owner` role) can delete it."""
        carrier = await _make_carrier(db, name="OwnerUser Carrier")
        owner = await _make_user(
            db, email="owner-user@example.com", role=SystemRoleEnum.user
        )
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        carrier.owner_id = owner.id
        await carrier.save(db)
        carrier_id = carrier.id
        await db.commit()

        response = await client.delete(
            f"/api/v1/carriers/{carrier_id}",
            headers={"Authorization": f"Bearer {_token_for(owner)}"},
        )
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_delete_as_owner_via_role_only_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Owner via the `carrier_owner` role row alone (legacy carrier with
        `owner_id` left NULL) can still delete it."""
        carrier = await _make_carrier(db, name="OwnerViaRoleOnly Carrier")
        owner = await _make_user(
            db, email="owner-role-only@example.com", role=SystemRoleEnum.user
        )
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
        assert carrier.owner_id is None
        carrier_id = carrier.id
        await db.commit()

        response = await client.delete(
            f"/api/v1/carriers/{carrier_id}",
            headers={"Authorization": f"Bearer {_token_for(owner)}"},
        )
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_delete_as_admin_non_member_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Platform staff (`admin`) may delete any carrier without membership."""
        carrier = await _make_carrier(db, name="AdminNonMember Carrier")
        admin = await _make_user(
            db, email="admin-non-member@example.com", role=SystemRoleEnum.admin
        )
        carrier_id = carrier.id
        await db.commit()

        response = await client.delete(
            f"/api/v1/carriers/{carrier_id}",
            headers={"Authorization": f"Bearer {_token_for(admin)}"},
        )
        assert response.status_code == 200


class TestCarrierSoftDeleteDataRetention:
    """Verify that soft-delete retains linked data."""

    @pytest.mark.asyncio
    async def test_soft_delete_retains_carrier_row(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """After soft-delete the carrier row and its data remain in the DB."""
        carrier = await _make_carrier(db, name="Retain Carrier")
        await auto_assign_carrier_owner(db, user=super_admin_user, carrier=carrier)
        await _give_membership(db, super_admin_user, carrier)
        await db.commit()

        carrier_id = carrier.id

        response = await client.delete(
            f"/api/v1/carriers/{carrier_id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200

        # Verify the row exists with deleted_at set.
        db.expire_all()
        result = await db.execute(select(Client).where(Client.id == carrier_id))
        row = result.scalars().one_or_none()
        assert row is not None
        assert row.deleted_at is not None
        assert row.name == "Retain Carrier"


class TestCarrierSoftDeleteDisablesScheduledTasks:
    """DELETE /carriers/{id} disables the carrier's scheduled automations too.

    Regression for ENG-497: soft-deleted carriers kept running scheduled
    automations (and emailing former members) forever.
    """

    @pytest.mark.asyncio
    async def test_delete_disables_all_active_scheduled_tasks(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        from fleetmule_core.models.scheduled_task import (
            ScheduledTask,
            ScheduledTaskStatus,
            ScheduledTaskType,
        )

        carrier = await _make_carrier(db, name="ScheduledTaskTeardown Carrier")
        await auto_assign_carrier_owner(db, user=super_admin_user, carrier=carrier)
        await _give_membership(db, super_admin_user, carrier)

        active_task = ScheduledTask(
            client_id=carrier.id,
            name="FMCSA Auto-Sync",
            task_type=ScheduledTaskType.fmcsa_auto_sync,
            interval_minutes=1440,
            status=ScheduledTaskStatus.active,
            delivery_channels=[],
            is_system=True,
        )
        await active_task.save(db)
        already_disabled_task = ScheduledTask(
            client_id=carrier.id,
            name="Document Analysis",
            task_type=ScheduledTaskType.document_ai_backfill,
            interval_minutes=1440,
            status=ScheduledTaskStatus.disabled,
            delivery_channels=[],
            is_system=True,
        )
        await already_disabled_task.save(db)
        carrier_id = carrier.id
        active_task_id = active_task.id
        await db.commit()

        resp = await client.delete(
            f"/api/v1/carriers/{carrier_id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 200

        db.expire_all()
        result = await db.execute(
            select(ScheduledTask).where(ScheduledTask.client_id == carrier_id)
        )
        tasks = result.scalars().all()
        assert len(tasks) == 2
        assert all(t.status == ScheduledTaskStatus.disabled for t in tasks)

        # The previously-active task in particular flipped to disabled.
        flipped = next(t for t in tasks if t.id == active_task_id)
        assert flipped.status == ScheduledTaskStatus.disabled


class _FakeStripe:
    """Records cancel calls so teardown behaviour can be asserted."""

    configured = True

    def __init__(self):
        self.cancel_calls: list[dict] = []

    def cancel_subscription(self, subscription_id, *, at_period_end=True):
        self.cancel_calls.append(
            {"subscription_id": subscription_id, "at_period_end": at_period_end}
        )
        return {"id": subscription_id, "status": "canceled"}


class _FakeStripeNotConfigured(_FakeStripe):
    configured = False


class _FakeStripeRefusing(_FakeStripe):
    def cancel_subscription(self, subscription_id, *, at_period_end=True):
        raise RuntimeError("stripe is down")


class TestCarrierSoftDeleteBillingTeardown:
    """DELETE /carriers/{id} tears down the owner's billing (full teardown).

    - The orphaned permit-card assignment is removed.
    - Deleting the owner's LAST active carrier cancels their subscription,
      before anything is closed: when Stripe refuses, nothing is (ENG-1148).
    - Deleting one of several carriers leaves the subscription intact.
    """

    async def _owned_carrier_with_sub(
        self,
        db: AsyncSession,
        owner: User,
        *,
        name: str,
        stripe_sub_id: str = "sub_teardown",
    ) -> tuple[Client, CarrierSubscription]:
        carrier = await _make_carrier(db, name=name)
        carrier.owner_id = owner.id
        await carrier.save(db)
        tiers = await subscription_service.get_or_seed_tiers(db)
        sub = CarrierSubscription(
            user_id=owner.id,
            tier_id=tiers[0].id,
            status=SubscriptionStatus.active,
            stripe_subscription_id=stripe_sub_id,
            cancel_at_period_end=False,
        )
        await sub.save(db)
        return carrier, sub

    @pytest.mark.asyncio
    async def test_last_carrier_delete_cancels_subscription(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
        monkeypatch,
    ):
        fake = _FakeStripe()
        monkeypatch.setattr(core_stripe, "get_stripe_service", lambda: fake)

        carrier, sub = await self._owned_carrier_with_sub(
            db, super_admin_user, name="LastCarrier Teardown"
        )
        sub_id = sub.id
        await db.commit()

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 200

        # Stripe cancel was requested at period end...
        assert fake.cancel_calls == [
            {"subscription_id": "sub_teardown", "at_period_end": True}
        ]
        # ...and the local row reflects the pending cancellation.
        db.expire_all()
        row = (
            (
                await db.execute(
                    select(CarrierSubscription).where(CarrierSubscription.id == sub_id)
                )
            )
            .scalars()
            .one()
        )
        assert row.cancel_at_period_end is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("close", ["delete", "archive"])
    async def test_stripe_refusal_closes_nothing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
        monkeypatch,
        close: str,
    ):
        monkeypatch.setattr(
            core_stripe, "get_stripe_service", lambda: _FakeStripeRefusing()
        )
        carrier, sub = await self._owned_carrier_with_sub(
            db, super_admin_user, name=f"Refused {close}"
        )
        carrier_id, sub_id = carrier.id, sub.id
        await db.commit()

        headers = {"Authorization": f"Bearer {super_admin_token}"}
        if close == "delete":
            resp = await client.delete(
                f"/api/v1/carriers/{carrier_id}", headers=headers
            )
        else:
            resp = await client.post(
                f"/api/v1/carriers/{carrier_id}/archive", headers=headers
            )

        assert resp.status_code == 502, resp.text
        db.expire_all()
        row = await db.get(Client, carrier_id)
        assert row.deleted_at is None and row.archived_at is None
        kept = await db.get(CarrierSubscription, sub_id)
        assert kept.cancel_at_period_end is False

    @pytest.mark.asyncio
    async def test_delete_with_another_carrier_keeps_subscription(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
        monkeypatch,
    ):
        fake = _FakeStripe()
        monkeypatch.setattr(core_stripe, "get_stripe_service", lambda: fake)

        carrier1, sub = await self._owned_carrier_with_sub(
            db, super_admin_user, name="MultiCarrier A"
        )
        # A second, surviving carrier owned by the same owner.
        carrier2 = await _make_carrier(db, name="MultiCarrier B")
        carrier2.owner_id = super_admin_user.id
        await carrier2.save(db)
        sub_id = sub.id
        await db.commit()

        resp = await client.delete(
            f"/api/v1/carriers/{carrier1.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 200

        # Owner still has carrier2 → subscription untouched.
        assert fake.cancel_calls == []
        db.expire_all()
        row = (
            (
                await db.execute(
                    select(CarrierSubscription).where(CarrierSubscription.id == sub_id)
                )
            )
            .scalars()
            .one()
        )
        assert row.cancel_at_period_end is False

    @pytest.mark.asyncio
    async def test_delete_removes_orphaned_permit_card_assignment(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
        monkeypatch,
    ):
        monkeypatch.setattr(core_stripe, "get_stripe_service", lambda: _FakeStripe())

        carrier = await _make_carrier(db, name="PermitAssign Teardown")
        carrier.owner_id = super_admin_user.id
        await carrier.save(db)
        assignment = CarrierPermitCard(client_id=carrier.id, card_id=None)
        await assignment.save(db)
        carrier_id = carrier.id
        await db.commit()

        resp = await client.delete(
            f"/api/v1/carriers/{carrier_id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 200

        db.expire_all()
        row = (
            (
                await db.execute(
                    select(CarrierPermitCard).where(
                        CarrierPermitCard.client_id == carrier_id
                    )
                )
            )
            .scalars()
            .one_or_none()
        )
        assert row is None, "orphaned permit-card assignment was not cleaned up"

    @pytest.mark.asyncio
    async def test_stripe_not_configured_does_not_fail_delete(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
        monkeypatch,
    ):
        # A Stripe outage / no-config must never turn a delete into an error.
        monkeypatch.setattr(
            core_stripe, "get_stripe_service", lambda: _FakeStripeNotConfigured()
        )
        carrier, _ = await self._owned_carrier_with_sub(
            db, super_admin_user, name="NoStripe Teardown", stripe_sub_id="sub_nocfg"
        )
        await db.commit()

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 200


class TestPlatformStatisticsExcludesSoftDeleted:
    """GET /api/v1/admin/statistics — carrier count excludes soft-deleted."""

    @pytest.mark.asyncio
    async def test_statistics_carrier_count_excludes_deleted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Platform statistics total_carriers does not count soft-deleted carriers."""
        # Get baseline count.
        baseline_resp = await client.get(
            "/api/v1/admin/statistics",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert baseline_resp.status_code == 200
        baseline_count = baseline_resp.json()["total_carriers"]

        # Create a carrier, verify count goes up, then soft-delete and verify
        # it goes back down.
        carrier = await _make_carrier(db, name="Stats Exclude Carrier")
        await db.commit()

        after_create_resp = await client.get(
            "/api/v1/admin/statistics",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert after_create_resp.json()["total_carriers"] == baseline_count + 1

        # Soft-delete.
        del_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert del_resp.status_code == 200

        after_delete_resp = await client.get(
            "/api/v1/admin/statistics",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert after_delete_resp.json()["total_carriers"] == baseline_count
