"""What the scheduled-task write routes refuse, and what they still let through.

Each refusal is checked against the value the store or the runner would choke
on, and beside it the edit that leaves an already-stored value alone.
"""

import itertools

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.scheduled_task import (
    ScheduledTask,
    ScheduledTaskStatus,
    ScheduledTaskType,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

_usdot = itertools.count(1_297_001)


async def _carrier(db: AsyncSession, user: User) -> Client:
    carrier = Client(
        name="Validation Carrier LLC",
        usdot_number=str(next(_usdot)),
        driver_count=1,
        vehicle_count=1,
    )
    await carrier.save(db)
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _stored(db: AsyncSession, carrier: Client, **fields) -> ScheduledTask:
    """A row as an older release could have written it, bypassing the API."""
    values = {
        "client_id": carrier.id,
        "name": "Stored task",
        "task_type": ScheduledTaskType.weekly_kpi_report,
        "interval_minutes": 1440,
        "status": ScheduledTaskStatus.active,
        "delivery_channels": ["in_app"],
    }
    values.update(fields)
    task = ScheduledTask(**values)
    await task.save(db)
    return task


def _url(carrier: Client, task_id: int | None = None) -> str:
    base = f"/api/v1/carriers/{carrier.id}/scheduled-tasks/"
    return base if task_id is None else f"{base}{task_id}"


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


_CREATE = {
    "name": "KPI report",
    "task_type": "weekly_kpi_report",
    "interval_minutes": 1440,
}


class TestTextLengths:
    """Longer than the column, PostgreSQL refuses the insert and the route
    answered 500. SQLite does not enforce the length, so these were 201s
    here."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("field", "limit"), [("name", 255), ("description", 1000)])
    async def test_create_refuses_text_longer_than_its_column(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        field: str,
        limit: int,
    ):
        carrier = await _carrier(db, admin_user)

        at_limit = await client.post(
            _url(carrier),
            headers=_auth(admin_token),
            json={**_CREATE, field: "x" * limit},
        )
        over = await client.post(
            _url(carrier),
            headers=_auth(admin_token),
            json={**_CREATE, field: "x" * (limit + 1)},
        )

        assert at_limit.status_code == 201, at_limit.text
        assert over.status_code == 422
        assert field in over.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("field", "limit"), [("name", 255), ("description", 1000)])
    async def test_update_refuses_text_longer_than_its_column(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        field: str,
        limit: int,
    ):
        carrier = await _carrier(db, admin_user)
        task = await _stored(db, carrier)

        response = await client.patch(
            _url(carrier, task.id),
            headers=_auth(admin_token),
            json={field: "x" * (limit + 1)},
        )

        assert response.status_code == 422
        assert field in response.text
