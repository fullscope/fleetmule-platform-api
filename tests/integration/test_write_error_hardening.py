"""Integration tests for write-path handler try/except hardening (Batch C1).

Verifies that POST/PATCH write handlers wrap their internals so an unexpected
RuntimeError from a service/DB call surfaces as a clean JSON 500 response
(with a ``detail`` key) — NOT an unhandled exception that would bypass
CORSMiddleware and produce a browser net::ERR_FAILED.

Covered handlers: create_candidate, create_task, complete_task.

Also includes one happy-path smoke test each for create_candidate and
create_task to confirm the hardening does not alter normal behaviour.
"""

from datetime import timedelta
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.task import Task, TaskPriority, TaskStatus
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_usdot_seq = 90000000


async def _make_carrier(
    db: AsyncSession, name: str = "Write Hardening Carrier"
) -> Client:
    global _usdot_seq
    _usdot_seq += 1
    carrier = Client(
        name=name,
        usdot_number=str(_usdot_seq),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _make_user(
    db: AsyncSession,
    email: str,
    role: SystemRoleEnum = SystemRoleEnum.admin,
) -> User:
    user = User(
        email=email,
        first_name="WriteHarden",
        last_name="Test",
        hashed_password=get_password_hash("pw"),
        role=role,
        is_active=True,
    )
    await user.save(db)
    return user


def _token(user: User) -> str:
    return create_access_token(subject=user.id, expires_delta=timedelta(hours=1))


async def _give_access(db: AsyncSession, user: User, carrier: Client) -> None:
    """Give user full membership + carrier_owner role on carrier."""
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _make_task(
    db: AsyncSession,
    client_id: int,
    created_by: int,
    title: str = "Hardening Test Task",
) -> Task:
    task = Task(
        client_id=client_id,
        title=title,
        created_by=created_by,
        priority=TaskPriority.normal,
        status=TaskStatus.todo,
    )
    await task.save(db)
    return task


async def _make_candidate(
    db: AsyncSession,
    client_id: int,
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Hardening",
        last_name="Candidate",
        lifecycle_stage=LifecycleStage.lead,
    )
    await driver.save(db)
    return driver


# ---------------------------------------------------------------------------
# create_candidate — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestCreateCandidateErrorHardening:
    """create_candidate raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_create_candidate_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_create_candidate@example.com")
        carrier = await _make_carrier(db)
        await _give_access(db, user, carrier)
        token = _token(user)

        with patch(
            "src.api.v1.endpoints.candidates.hiring_service.create_candidate",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated DB explosion"),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/",
                json={
                    "first_name": "Test",
                    "last_name": "Candidate",
                    "email": "tc@example.com",
                },
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        assert "Failed to create candidate" in body["detail"]

    @pytest.mark.asyncio
    async def test_create_candidate_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        """Happy path: create_candidate still returns 201 after hardening."""
        user = await _make_user(db, "harden_create_candidate_ok@example.com")
        carrier = await _make_carrier(db)
        await _give_access(db, user, carrier)
        token = _token(user)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/",
            json={
                "first_name": "Happy",
                "last_name": "Path",
                "email": "happypath@example.com",
            },
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 201
        body = response.json()
        assert body["first_name"] == "Happy"
        assert body["last_name"] == "Path"


# ---------------------------------------------------------------------------
# create_task — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestCreateTaskErrorHardening:
    """create_task raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_create_task_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_create_task@example.com")
        carrier = await _make_carrier(db)
        await _give_access(db, user, carrier)
        token = _token(user)

        # Patch Task.save to raise a RuntimeError inside the handler body
        with patch(
            "src.api.v1.endpoints.tasks.Task.save",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated ORM save failure"),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/tasks/",
                json={
                    "title": "Exploding Task",
                    "priority": "normal",
                    "status": "todo",
                },
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        assert "Failed to create task" in body["detail"]

    @pytest.mark.asyncio
    async def test_create_task_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        """Happy path: create_task still returns 201 after hardening."""
        user = await _make_user(db, "harden_create_task_ok@example.com")
        carrier = await _make_carrier(db)
        await _give_access(db, user, carrier)
        token = _token(user)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/tasks/",
            json={
                "title": "Happy Task",
                "priority": "normal",
                "status": "todo",
            },
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 201
        body = response.json()
        assert body["title"] == "Happy Task"


# ---------------------------------------------------------------------------
# complete_task — service raises RuntimeError → clean 500
# ---------------------------------------------------------------------------


class TestCompleteTaskErrorHardening:
    """complete_task raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_complete_task_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_complete_task@example.com")
        carrier = await _make_carrier(db)
        await _give_access(db, user, carrier)
        token = _token(user)

        task = await _make_task(db, carrier.id, user.id)

        # Patch audit_service.record to raise inside the handler after task.save
        with patch(
            "src.api.v1.endpoints.tasks.audit_service.record",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated audit service failure"),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/tasks/{task.id}/complete",
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        assert "Failed to complete task" in body["detail"]
