"""An email-reply task's completion is applied after the task is committed.

Completing a task linked to a PEV request or an insurance notification applies
the emailed answer through core helpers that commit. Run before the caller's
commit, they committed its transaction partway through, and when they failed
the rollback took the completion with them and the request answered 500.
"""

import pytest
import pytest_asyncio
from fleetmule_core.models.audit_log import AuditLog
from fleetmule_core.models.task import Task, TaskStatus
from fleetmule_core.rbac.seed import seed_rbac_v2
from fleetmule_core.services.pev_service import pev_service
from httpx import AsyncClient
from sqlalchemy import update
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.v1.endpoints import tasks as tasks_ep
from tests.integration.test_tasks import _add_membership, _make_carrier, _make_task


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class TestAFailingReplyApply:
    """The reply apply fails the way a failed commit does: the session is
    rolled back, then it raises.

    conftest's ``db`` runs each test inside one outer transaction, which a
    route's ``rollback()`` ends, taking the test's own rows with it. Production
    rows are committed by then, so these tests use a file-backed database whose
    writes commit, and read the task back through a session of their own.
    """

    @pytest_asyncio.fixture()
    async def engine_on_disk(self, tmp_path):
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path / 'committed.db'}",
            connect_args={"check_same_thread": False},
        )
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async with AsyncSession(engine, expire_on_commit=False) as seed:
            await seed_rbac_v2(seed)
        yield engine
        await engine.dispose()

    @pytest_asyncio.fixture()
    async def db(self, engine_on_disk):
        async with AsyncSession(engine_on_disk, expire_on_commit=False) as session:
            yield session

    @pytest.fixture()
    def committed_status(self, engine_on_disk):
        async def read(task_id: int) -> TaskStatus:
            async with AsyncSession(engine_on_disk) as other:
                return (
                    await other.exec(select(Task.status).where(Task.id == task_id))
                ).one()

        return read

    @pytest.fixture()
    def failing_apply(self, monkeypatch, committed_status):
        """Records what was committed when the apply ran, then fails."""
        seen: list[tuple[int, TaskStatus]] = []
        watched: list[int] = []

        async def complete_via_email_reply(db, *, pev_request_id, actor_id):
            for task_id in watched:
                seen.append((task_id, await committed_status(task_id)))
            await db.rollback()
            raise RuntimeError("pev write failed")

        monkeypatch.setattr(
            pev_service, "complete_via_email_reply", complete_via_email_reply
        )
        return seen, watched

    async def _setup(self, db, admin_user, usdot: str):
        carrier = await _make_carrier(db, usdot)
        await _add_membership(db, admin_user, carrier)
        reply_task = await _make_task(
            db,
            carrier.id,
            title="Accept the employer's reply",
            linked_entity_type="pev_request",
            linked_entity_id=987,
        )
        return carrier, reply_task

    async def test_complete_keeps_the_completion(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user,
        admin_token,
        failing_apply,
        committed_status,
    ):
        seen, watched = failing_apply
        carrier, task = await self._setup(db, admin_user, "9997101")
        watched.append(task.id)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/complete",
            headers=_auth(admin_token),
        )

        assert response.status_code == 200, response.text
        assert response.json()["status"] == "done"
        assert seen == [(task.id, TaskStatus.done)]
        assert await committed_status(task.id) == TaskStatus.done

    async def test_update_to_done_keeps_the_completion(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user,
        admin_token,
        failing_apply,
        committed_status,
    ):
        seen, watched = failing_apply
        carrier, task = await self._setup(db, admin_user, "9997102")
        watched.append(task.id)

        response = await client.put(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers=_auth(admin_token),
            json={"status": "done"},
        )

        assert response.status_code == 200, response.text
        assert response.json()["status"] == "done"
        assert seen == [(task.id, TaskStatus.done)]
        assert await committed_status(task.id) == TaskStatus.done

    async def test_bulk_done_commits_the_whole_batch_first(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user,
        admin_token,
        failing_apply,
        committed_status,
    ):
        seen, watched = failing_apply
        carrier, reply_task = await self._setup(db, admin_user, "9997103")
        plain = await _make_task(db, carrier.id, title="Plain task")
        watched.extend([reply_task.id, plain.id])

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/bulk-status",
            headers=_auth(admin_token),
            json={"task_ids": [reply_task.id, plain.id], "status": "done"},
        )

        assert response.status_code == 200, response.text
        assert response.json()["updated_ids"] == [reply_task.id, plain.id]
        # The reply task comes first in the batch, and the task after it was
        # already committed when its apply ran.
        assert seen == [
            (reply_task.id, TaskStatus.done),
            (plain.id, TaskStatus.done),
        ]
        assert await committed_status(plain.id) == TaskStatus.done


async def test_an_update_beaten_to_done_does_not_audit_the_status(
    client: AsyncClient, db: AsyncSession, admin_user, admin_token, monkeypatch
):
    carrier = await _make_carrier(db, "9997104")
    await _add_membership(db, admin_user, carrier)
    task = await _make_task(db, carrier.id, title="Old title")
    complete = tasks_ep._complete_task

    async def completed_elsewhere_first(db, task, current_user):
        await db.execute(
            update(Task)
            .where(Task.id == task.id)
            .values(status=TaskStatus.done)
            .execution_options(synchronize_session=False)
        )
        return await complete(db, task, current_user)

    monkeypatch.setattr(tasks_ep, "_complete_task", completed_elsewhere_first)

    response = await client.put(
        f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
        headers=_auth(admin_token),
        json={"status": "done", "title": "New title"},
    )

    assert response.status_code == 200, response.text
    entries = (
        await db.exec(
            select(AuditLog).where(
                AuditLog.action == "task.updated", AuditLog.target_id == task.id
            )
        )
    ).all()
    assert [set(e.metadata_["changes"]) for e in entries] == [{"title"}]
