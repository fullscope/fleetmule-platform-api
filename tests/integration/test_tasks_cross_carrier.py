"""Tasks stay inside their carrier: links, visibility on writes, assignees.

A task's ``linked_entity_id`` is polymorphic with no foreign key, and
completing a ``pev_request`` or ``insurance_notification`` task writes to the
linked row. PUT and ``/complete`` answer with the whole task, so they follow
the read rule. An assignee is someone who can open the task.
"""

import pytest
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.insurance_notification import InsuranceNotification
from fleetmule_core.models.pev import PevRequest, PevRequestStatus
from fleetmule_core.models.subtask import Subtask
from fleetmule_core.models.task import Task, TaskStatus
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from tests.integration.test_tasks import (
    _add_membership,
    _make_carrier,
    _make_non_admin_member,
    _make_task,
)


async def _make_pev(db: AsyncSession, client_id: int) -> PevRequest:
    driver = Driver(
        client_id=client_id,
        first_name="Jane",
        last_name="Applicant",
        status=DriverStatus.screening,
    )
    await driver.save(db)
    pev = PevRequest(
        driver_id=driver.id,
        client_id=client_id,
        employer_name="Old Trucking Co",
        employer_email="hr@oldtrucking.example.com",
        status=PevRequestStatus.sent,
    )
    await pev.save(db)
    return pev


async def _make_insurance_notification(
    db: AsyncSession, client_id: int
) -> InsuranceNotification:
    driver = Driver(
        client_id=client_id,
        first_name="Sam",
        last_name="Applicant",
        status=DriverStatus.screening,
    )
    await driver.save(db)
    notification = InsuranceNotification(driver_id=driver.id, client_id=client_id)
    await notification.save(db)
    return notification


def _url(carrier_id: int, suffix: str = "") -> str:
    return f"/api/v1/carriers/{carrier_id}/tasks/{suffix}"


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------------------
# Links to another carrier's records
# ---------------------------------------------------------------------------


class TestLinkedRecordOwnership:
    @pytest.mark.asyncio
    async def test_create_refuses_another_carriers_pev_request(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _make_carrier(db, "9996101")
        theirs = await _make_carrier(db, "9996102", name="Other Carrier")
        await _add_membership(db, admin_user, mine)
        foreign_pev = await _make_pev(db, theirs.id)

        response = await client.post(
            _url(mine.id),
            headers=_auth(admin_token),
            json={
                "title": "Verify PEV",
                "linked_entity_type": "pev_request",
                "linked_entity_id": foreign_pev.id,
            },
        )

        assert response.status_code == 422
        assert response.json()["detail"] == "PEV request not found for this carrier"

    @pytest.mark.asyncio
    async def test_create_accepts_own_pev_request(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _make_carrier(db, "9996103")
        await _add_membership(db, admin_user, mine)
        pev = await _make_pev(db, mine.id)

        response = await client.post(
            _url(mine.id),
            headers=_auth(admin_token),
            json={
                "title": "Verify PEV",
                "linked_entity_type": "pev_request",
                "linked_entity_id": pev.id,
            },
        )

        assert response.status_code == 201

    @pytest.mark.asyncio
    async def test_create_refuses_another_carriers_insurance_notification(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _make_carrier(db, "9996104")
        theirs = await _make_carrier(db, "9996105", name="Other Carrier")
        await _add_membership(db, admin_user, mine)
        foreign = await _make_insurance_notification(db, theirs.id)

        response = await client.post(
            _url(mine.id),
            headers=_auth(admin_token),
            json={
                "title": "Insurance reply",
                "linked_entity_type": "insurance_notification",
                "linked_entity_id": foreign.id,
            },
        )

        assert response.status_code == 422
        assert (
            response.json()["detail"] == "Insurance notice not found for this carrier"
        )

    @pytest.mark.asyncio
    async def test_update_refuses_another_carriers_pev_request(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _make_carrier(db, "9996106")
        theirs = await _make_carrier(db, "9996107", name="Other Carrier")
        await _add_membership(db, admin_user, mine)
        foreign_pev = await _make_pev(db, theirs.id)
        task = await _make_task(db, mine.id, created_by=admin_user.id)

        response = await client.put(
            _url(mine.id, str(task.id)),
            headers=_auth(admin_token),
            json={
                "linked_entity_type": "pev_request",
                "linked_entity_id": foreign_pev.id,
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_completing_a_stored_foreign_link_leaves_that_pev_alone(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A link stored before the write check is caught where it is applied."""
        mine = await _make_carrier(db, "9996108")
        theirs = await _make_carrier(db, "9996109", name="Other Carrier")
        await _add_membership(db, admin_user, mine)
        foreign_pev = await _make_pev(db, theirs.id)
        task = await _make_task(
            db,
            mine.id,
            created_by=admin_user.id,
            linked_entity_type="pev_request",
            linked_entity_id=foreign_pev.id,
        )

        response = await client.post(
            _url(mine.id, f"{task.id}/complete"), headers=_auth(admin_token)
        )

        assert response.status_code == 200
        await db.refresh(foreign_pev)
        assert foreign_pev.status == PevRequestStatus.sent

    @pytest.mark.asyncio
    async def test_bulk_done_on_a_stored_foreign_link_leaves_that_pev_alone(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _make_carrier(db, "9996110")
        theirs = await _make_carrier(db, "9996111", name="Other Carrier")
        await _add_membership(db, admin_user, mine)
        foreign_pev = await _make_pev(db, theirs.id)
        task = await _make_task(
            db,
            mine.id,
            created_by=admin_user.id,
            linked_entity_type="pev_request",
            linked_entity_id=foreign_pev.id,
        )

        response = await client.post(
            _url(mine.id, "bulk-status"),
            headers=_auth(admin_token),
            json={"task_ids": [task.id], "status": "done"},
        )

        assert response.status_code == 200
        assert response.json()["updated_ids"] == [task.id]
        await db.refresh(foreign_pev)
        assert foreign_pev.status == PevRequestStatus.sent

    @pytest.mark.asyncio
    async def test_completing_an_own_link_still_verifies_the_pev(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _make_carrier(db, "9996112")
        await _add_membership(db, admin_user, mine)
        pev = await _make_pev(db, mine.id)
        task = await _make_task(
            db,
            mine.id,
            created_by=admin_user.id,
            linked_entity_type="pev_request",
            linked_entity_id=pev.id,
        )

        response = await client.post(
            _url(mine.id, f"{task.id}/complete"), headers=_auth(admin_token)
        )

        assert response.status_code == 200
        await db.refresh(pev)
        assert pev.status == PevRequestStatus.completed


# ---------------------------------------------------------------------------
# Writes follow the read rule
# ---------------------------------------------------------------------------


class TestWritesNeedVisibility:
    @pytest.mark.asyncio
    async def test_put_on_a_task_the_caller_cannot_read_is_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, "9996120")
        await _add_membership(db, admin_user, carrier)
        author, _ = await _make_non_admin_member(
            db, carrier, admin_user, "author_vis@example.com"
        )
        _outsider, outsider_token = await _make_non_admin_member(
            db, carrier, admin_user, "outsider_vis@example.com"
        )
        task = await _make_task(
            db, carrier.id, created_by=author.id, description="Private notes"
        )

        response = await client.put(
            _url(carrier.id, str(task.id)), headers=_auth(outsider_token), json={}
        )

        assert response.status_code == 404
        assert "Private notes" not in response.text

    @pytest.mark.asyncio
    async def test_complete_on_a_task_the_caller_cannot_read_is_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, "9996121")
        await _add_membership(db, admin_user, carrier)
        author, _ = await _make_non_admin_member(
            db, carrier, admin_user, "author_cmp@example.com"
        )
        _outsider, outsider_token = await _make_non_admin_member(
            db, carrier, admin_user, "outsider_cmp@example.com"
        )
        task = await _make_task(db, carrier.id, created_by=author.id)

        response = await client.post(
            _url(carrier.id, f"{task.id}/complete"), headers=_auth(outsider_token)
        )

        assert response.status_code == 404
        await db.refresh(task)
        assert task.status != TaskStatus.done

    @pytest.mark.asyncio
    async def test_assignee_can_still_complete(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, "9996122")
        await _add_membership(db, admin_user, carrier)
        author, _ = await _make_non_admin_member(
            db, carrier, admin_user, "author_asg@example.com"
        )
        assignee, assignee_token = await _make_non_admin_member(
            db, carrier, admin_user, "assignee_asg@example.com"
        )
        task = await _make_task(
            db, carrier.id, created_by=author.id, assignee_ids=[assignee.id]
        )

        response = await client.post(
            _url(carrier.id, f"{task.id}/complete"), headers=_auth(assignee_token)
        )

        assert response.status_code == 200


# ---------------------------------------------------------------------------
# Assignees are members
# ---------------------------------------------------------------------------


class TestAssigneesAreMembers:
    @pytest.mark.asyncio
    async def test_create_refuses_a_user_from_another_carrier(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _make_carrier(db, "9996130")
        theirs = await _make_carrier(db, "9996131", name="Other Carrier")
        await _add_membership(db, admin_user, mine)
        await _add_membership(db, admin_user, theirs)
        stranger, _ = await _make_non_admin_member(
            db, theirs, admin_user, "stranger_asg@example.com"
        )

        response = await client.post(
            _url(mine.id),
            headers=_auth(admin_token),
            json={"title": "Do the thing", "assignee_ids": [stranger.id]},
        )

        assert response.status_code == 422
        assert str(stranger.id) in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_create_refuses_a_deactivated_member(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9996132")
        await _add_membership(db, admin_user, carrier)
        former, _ = await _make_non_admin_member(
            db, carrier, admin_user, "former_asg@example.com"
        )
        former.is_active = False
        await former.save(db)

        response = await client.post(
            _url(carrier.id),
            headers=_auth(admin_token),
            json={"title": "Do the thing", "assignee_ids": [former.id]},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_accepts_a_member(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9996133")
        await _add_membership(db, admin_user, carrier)
        member, _ = await _make_non_admin_member(
            db, carrier, admin_user, "member_asg@example.com"
        )

        response = await client.post(
            _url(carrier.id),
            headers=_auth(admin_token),
            json={"title": "Do the thing", "assignee_ids": [member.id]},
        )

        assert response.status_code == 201
        assert response.json()["assignee_ids"] == [member.id]

    @pytest.mark.asyncio
    async def test_update_refuses_adding_a_non_member(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _make_carrier(db, "9996134")
        theirs = await _make_carrier(db, "9996135", name="Other Carrier")
        await _add_membership(db, admin_user, mine)
        await _add_membership(db, admin_user, theirs)
        stranger, _ = await _make_non_admin_member(
            db, theirs, admin_user, "stranger_upd@example.com"
        )
        task = await _make_task(db, mine.id, created_by=admin_user.id)

        response = await client.put(
            _url(mine.id, str(task.id)),
            headers=_auth(admin_token),
            json={"assignee_ids": [stranger.id]},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_update_resending_a_departed_assignee_still_saves(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The edit form resends the stored list; a departed assignee on it must
        not make every other edit fail."""
        carrier = await _make_carrier(db, "9996136")
        await _add_membership(db, admin_user, carrier)
        departed, _ = await _make_non_admin_member(
            db, carrier, admin_user, "departed_upd@example.com"
        )
        task = await _make_task(
            db, carrier.id, created_by=admin_user.id, assignee_ids=[departed.id]
        )
        departed.is_active = False
        await departed.save(db)

        response = await client.put(
            _url(carrier.id, str(task.id)),
            headers=_auth(admin_token),
            json={"title": "Renamed", "assignee_ids": [departed.id]},
        )

        assert response.status_code == 200
        assert response.json()["title"] == "Renamed"

    @pytest.mark.asyncio
    async def test_subtask_create_refuses_a_non_member(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _make_carrier(db, "9996137")
        theirs = await _make_carrier(db, "9996138", name="Other Carrier")
        await _add_membership(db, admin_user, mine)
        await _add_membership(db, admin_user, theirs)
        stranger, _ = await _make_non_admin_member(
            db, theirs, admin_user, "stranger_sub@example.com"
        )
        task = await _make_task(db, mine.id, created_by=admin_user.id)

        response = await client.post(
            _url(mine.id, f"{task.id}/subtasks"),
            headers=_auth(admin_token),
            json={"title": "Step one", "assignee_id": stranger.id},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_subtask_update_refuses_a_non_member(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _make_carrier(db, "9996139")
        theirs = await _make_carrier(db, "9996140", name="Other Carrier")
        await _add_membership(db, admin_user, mine)
        await _add_membership(db, admin_user, theirs)
        stranger, _ = await _make_non_admin_member(
            db, theirs, admin_user, "stranger_sub2@example.com"
        )
        task = await _make_task(db, mine.id, created_by=admin_user.id)
        subtask = Subtask(
            task_id=task.id, client_id=mine.id, title="Step one", sort_order=1
        )
        await subtask.save(db)

        response = await client.put(
            _url(mine.id, f"{task.id}/subtasks/{subtask.id}"),
            headers=_auth(admin_token),
            json={"assignee_id": stranger.id},
        )

        assert response.status_code == 422


@pytest.mark.asyncio
async def test_task_rows_are_untouched_by_a_refused_create(
    client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
):
    """A refusal comes before the insert: nothing is left behind."""
    from sqlmodel import func, select

    carrier = await _make_carrier(db, "9996150")
    await _add_membership(db, admin_user, carrier)

    response = await client.post(
        _url(carrier.id),
        headers=_auth(admin_token),
        json={"title": "Ghost", "assignee_ids": [987654]},
    )

    assert response.status_code == 422
    count = await db.exec(
        select(func.count()).select_from(Task).where(Task.client_id == carrier.id)
    )
    assert count.one() == 0
