"""``notify_task_assigned_if_member`` — the defence-in-depth membership gate.

The shared ``notify_task_assigned`` (in ``fleetmule-core``, a separately
released package) dispatches in-app/email/Telegram to whatever
``assignee_id`` it is given, with no carrier-membership check of its own.
Every call site in this repo goes through this wrapper instead, so it is the
last line of defence against handing one carrier's task data to a user whose
only carrier membership is a different one.
"""

from __future__ import annotations

import logging

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.notification import UserNotification
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.services.task_notifications import notify_task_assigned_if_member


async def _make_carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(name="Notify Test Carrier LLC", usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _make_user(db: AsyncSession, email: str) -> User:
    user = User(
        email=email,
        first_name="Notify",
        last_name="Target",
        hashed_password="x",
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    return user


class TestNotifyTaskAssignedIfMember:
    async def test_member_assignee_is_notified(self, db: AsyncSession):
        """A real carrier member gets the in-app notification, as before."""
        carrier = await _make_carrier(db, "8880001")
        member = await _make_user(db, "member@example.com")
        await auto_assign_carrier_owner(db, user=member, carrier=carrier)

        notification = await notify_task_assigned_if_member(
            db,
            client_id=carrier.id,
            task_id=123,
            task_title="Collect MVR",
            assignee_id=member.id,
            assigner_name="Ada Admin",
        )

        assert notification is not None
        result = await db.exec(
            select(UserNotification).where(UserNotification.user_id == member.id)
        )
        stored = result.first()
        assert stored is not None
        assert "Collect MVR" in stored.message

    async def test_non_member_assignee_is_skipped_with_warning(
        self, db: AsyncSession, caplog
    ):
        """A non-member is never notified, and the call never raises."""
        carrier = await _make_carrier(db, "8880002")
        outsider = await _make_user(db, "outsider@example.com")
        # Deliberately no membership row for `outsider` on `carrier`.

        with caplog.at_level(logging.WARNING):
            notification = await notify_task_assigned_if_member(
                db,
                client_id=carrier.id,
                task_id=456,
                task_title="Carrier A's private task",
                assignee_id=outsider.id,
                assigner_name="Ada Admin",
            )

        assert notification is None
        assert "task_assigned_notify_skipped_non_member" in caplog.text

        result = await db.exec(
            select(UserNotification).where(UserNotification.user_id == outsider.id)
        )
        assert result.first() is None

    async def test_non_member_assignee_never_raises(self, db: AsyncSession):
        """A carrier or assignee id that resolves to nothing must not raise."""
        outsider = await _make_user(db, "outsider2@example.com")

        # No carrier at all — carrier_id 999999 has no membership rows either.
        notification = await notify_task_assigned_if_member(
            db,
            client_id=999999,
            task_id=789,
            task_title="Whatever",
            assignee_id=outsider.id,
            assigner_name="Ada Admin",
        )

        assert notification is None
