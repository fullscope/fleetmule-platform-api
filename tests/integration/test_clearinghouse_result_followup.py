"""Clearinghouse outcomes: urgent notice + owned task, once (P4R-25).

A prohibited result is human-only: it must reach someone urgently and own a task,
without anything blocking the candidate. A query that ends without a result needs
a human too. Every path is idempotent.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.notification import (
    NotificationPriority,
    UserNotification,
)
from fleetmule_core.models.notification_preferences import NotificationEventType
from fleetmule_core.models.task import Task, TaskPriority
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.services import clearinghouse_result_followup as followup


async def _setup(db: AsyncSession, owner: User, **driver_fields) -> Driver:
    carrier = Client(
        name="CH Carrier", usdot_number="CH250001", driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
    driver = Driver(
        client_id=carrier.id,
        first_name="Pat",
        last_name="Lee",
        status=DriverStatus.lead,
        **driver_fields,
    )
    await driver.save(db)
    return driver


async def _tasks(db: AsyncSession, client_id: int) -> list[Task]:
    return list((await db.exec(select(Task).where(Task.client_id == client_id))).all())


async def _notes(db: AsyncSession, event_type) -> list[UserNotification]:
    return list(
        (
            await db.exec(
                select(UserNotification).where(
                    UserNotification.type == event_type.value
                )
            )
        ).all()
    )


class TestProhibited:
    @pytest.mark.asyncio
    async def test_prohibited_creates_urgent_owned_task_and_urgent_notice(
        self, db: AsyncSession, admin_user: User
    ):
        driver = await _setup(db, admin_user)

        created = await followup.handle_prohibited_result(
            db, driver=driver, query_type="full", query_ref="q-1"
        )

        assert created is True
        (task,) = await _tasks(db, driver.client_id)
        assert task.priority == TaskPriority.urgent
        assert task.assignee_ids == [admin_user.id]  # owner fallback
        assert "must not perform safety-sensitive" in task.title
        assert task.due_date is not None
        notes = await _notes(db, NotificationEventType.clearinghouse_completed)
        assert len(notes) == 1
        assert notes[0].priority == NotificationPriority.urgent
        assert "prohibited" in notes[0].message
        # Facts only: no recommendation of adverse action, no automatic block.
        assert "terminate" not in notes[0].message.lower()
        refreshed = await Driver.find(db, driver.id)
        assert refreshed.status == DriverStatus.lead

    @pytest.mark.asyncio
    async def test_rerun_of_same_result_adds_no_second_task_or_notice(
        self, db: AsyncSession, admin_user: User
    ):
        driver = await _setup(db, admin_user)
        for _ in range(2):
            await followup.handle_prohibited_result(
                db, driver=driver, query_type="full", query_ref="q-1"
            )

        assert len(await _tasks(db, driver.client_id)) == 1
        assert len(await _notes(db, NotificationEventType.clearinghouse_completed)) == 1

    @pytest.mark.asyncio
    async def test_task_goes_to_active_recruiter_member(
        self, db: AsyncSession, admin_user: User, test_user: User
    ):
        driver = await _setup(db, admin_user, recruiter_user_id=test_user.id)
        await assign_carrier_role(
            db,
            user=test_user,
            carrier_id=driver.client_id,
            role_name="recruiter",
            actor=admin_user,
        )

        await followup.handle_prohibited_result(
            db, driver=driver, query_type="limited", query_ref="q-2"
        )

        (task,) = await _tasks(db, driver.client_id)
        assert task.assignee_ids == [test_user.id]

    @pytest.mark.asyncio
    async def test_recruiter_who_left_the_carrier_falls_back_to_owner(
        self, db: AsyncSession, admin_user: User, test_user: User
    ):
        driver = await _setup(db, admin_user, recruiter_user_id=test_user.id)

        ids = await followup.resolve_assignee_ids(
            db, driver=driver, carrier_id=driver.client_id
        )

        assert ids == [admin_user.id]

    @pytest.mark.asyncio
    async def test_service_account_recruiter_falls_back_to_owner(
        self, db: AsyncSession, admin_user: User
    ):
        molly = User(
            email="molly-ch@example.com",
            first_name="Molly",
            last_name="Agent",
            is_active=True,
            is_service=True,
        )
        await molly.save(db)
        driver = await _setup(db, admin_user, recruiter_user_id=molly.id)
        role = (
            await db.exec(select(CarrierRole).where(CarrierRole.name == "recruiter"))
        ).first()
        # A service account that holds a real carrier role (as Molly does).
        await UserCarrierRole(
            user_id=molly.id,
            carrier_id=driver.client_id,
            carrier_role_id=role.id,
        ).save(db)

        ids = await followup.resolve_assignee_ids(
            db, driver=driver, carrier_id=driver.client_id
        )

        assert ids == [admin_user.id]

    @pytest.mark.asyncio
    async def test_service_account_admin_or_owner_is_never_assigned(
        self, db: AsyncSession, admin_user: User
    ):
        molly = User(
            email="molly-ch2@example.com",
            first_name="Molly",
            last_name="Agent",
            is_active=True,
            is_service=True,
        )
        await molly.save(db)
        driver = await _setup(db, admin_user)
        for name in ("carrier_admin", "carrier_owner"):
            role = (
                await db.exec(select(CarrierRole).where(CarrierRole.name == name))
            ).first()
            await UserCarrierRole(
                user_id=molly.id,
                carrier_id=driver.client_id,
                carrier_role_id=role.id,
            ).save(db)

        ids = await followup.resolve_assignee_ids(
            db, driver=driver, carrier_id=driver.client_id
        )

        assert molly.id not in ids
        assert ids == [admin_user.id]


class TestNotCompleted:
    @pytest.mark.asyncio
    async def test_failure_creates_task_and_notifies_once(
        self, db: AsyncSession, admin_user: User
    ):
        driver = await _setup(db, admin_user)

        first = await followup.handle_not_completed(
            db,
            driver=driver,
            query_type="full",
            reason="consent_refused",
            detail="Driver refused consent.",
        )
        second = await followup.handle_not_completed(
            db,
            driver=driver,
            query_type="full",
            reason="consent_refused",
            detail="Driver refused consent.",
        )

        assert (first, second) == (True, False)
        (task,) = await _tasks(db, driver.client_id)
        assert task.assignee_ids == [admin_user.id]
        assert len(await _notes(db, NotificationEventType.candidate_flagged)) == 1

    @pytest.mark.asyncio
    async def test_different_reasons_are_different_work(
        self, db: AsyncSession, admin_user: User
    ):
        driver = await _setup(db, admin_user)
        for reason in ("consent_refused", "query_failed"):
            await followup.handle_not_completed(
                db, driver=driver, query_type="full", reason=reason, detail="x"
            )

        assert len(await _tasks(db, driver.client_id)) == 2


class TestClaim:
    def test_no_redis_url_fails_open(self):
        assert followup.claim_result_once(None, "k") is True
