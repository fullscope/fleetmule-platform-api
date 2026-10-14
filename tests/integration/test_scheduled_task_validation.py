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


class TestDeliveryChannels:
    """``deliver_output`` handles in_app, telegram and email and passes over
    anything else, so a misspelt channel was stored and never delivered."""

    @pytest.mark.asyncio
    async def test_create_refuses_a_channel_nothing_delivers_to(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user)

        response = await client.post(
            _url(carrier),
            headers=_auth(admin_token),
            json={**_CREATE, "delivery_channels": ["in_app", "sms"]},
        )

        assert response.status_code == 422
        assert "delivery_channels" in response.text

    @pytest.mark.asyncio
    async def test_update_refuses_a_channel_nothing_delivers_to(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user)
        task = await _stored(db, carrier)

        response = await client.patch(
            _url(carrier, task.id),
            headers=_auth(admin_token),
            json={"delivery_channels": ["slack"]},
        )

        assert response.status_code == 422
        assert "delivery_channels" in response.text

    @pytest.mark.asyncio
    async def test_every_delivered_channel_is_accepted_and_stored_as_text(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user)

        response = await client.post(
            _url(carrier),
            headers=_auth(admin_token),
            json={**_CREATE, "delivery_channels": ["in_app", "Telegram", "email"]},
        )

        assert response.status_code == 201, response.text
        assert response.json()["delivery_channels"] == ["in_app", "telegram", "email"]
        stored = await db.get(ScheduledTask, response.json()["id"])
        await db.refresh(stored)
        assert stored.delivery_channels == ["in_app", "telegram", "email"]

    @pytest.mark.asyncio
    async def test_a_stored_unknown_channel_does_not_block_other_edits(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Rows written before the check keep saving when the edit leaves the
        channels alone, and the edit that removes the bad one is accepted."""
        carrier = await _carrier(db, admin_user)
        task = await _stored(db, carrier, delivery_channels=["in_app", "sms"])

        rename = await client.patch(
            _url(carrier, task.id),
            headers=_auth(admin_token),
            json={"name": "Renamed"},
        )
        fix = await client.patch(
            _url(carrier, task.id),
            headers=_auth(admin_token),
            json={"delivery_channels": ["in_app"]},
        )

        assert rename.status_code == 200, rename.text
        assert fix.status_code == 200, fix.text
        assert fix.json()["delivery_channels"] == ["in_app"]


_FOLLOWUP = {
    "name": "Follow-ups",
    "task_type": "inactive_candidate_followup",
    "interval_minutes": 1440,
}


class TestConfig:
    """The numeric config keys a handler turns into time windows."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("body", "key"),
        [
            # At zero the first run archived the whole early pipeline.
            (
                {**_FOLLOWUP, "config": {"archive_after_hours": 0}},
                "archive_after_hours",
            ),
            ({**_FOLLOWUP, "config": {"inactive_hours": -1}}, "inactive_hours"),
            ({**_FOLLOWUP, "config": {"inactive_hours": "24"}}, "inactive_hours"),
            ({**_FOLLOWUP, "config": {"inactive_hours": None}}, "inactive_hours"),
            ({**_FOLLOWUP, "config": {"inactive_hours": True}}, "inactive_hours"),
            ({**_FOLLOWUP, "config": {"inactive_hours": 1.5}}, "inactive_hours"),
            ({**_CREATE, "config": {"days": 0}}, "days"),
            ({**_CREATE, "config": {"days": 10**9}}, "days"),
        ],
    )
    async def test_create_refuses_a_value_the_handler_cannot_run(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        body: dict,
        key: str,
    ):
        carrier = await _carrier(db, admin_user)

        response = await client.post(
            _url(carrier), headers=_auth(admin_token), json=body
        )

        assert response.status_code == 422
        assert f"config.{key}" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_create_accepts_values_in_range_and_keys_nobody_reads(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user)
        config = {"inactive_hours": 1, "archive_after_hours": 24, "note": "x"}

        response = await client.post(
            _url(carrier),
            headers=_auth(admin_token),
            json={**_FOLLOWUP, "config": config},
        )

        assert response.status_code == 201, response.text
        assert response.json()["config"] == config

    @pytest.mark.asyncio
    async def test_a_type_with_no_numeric_config_is_left_alone(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user)

        response = await client.post(
            _url(carrier),
            headers=_auth(admin_token),
            json={
                "name": "Scan",
                "task_type": "compliance_scan",
                "interval_minutes": 1440,
                "config": {"days": 0},
            },
        )

        assert response.status_code == 201, response.text

    @pytest.mark.asyncio
    async def test_update_refuses_an_out_of_range_value(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user)
        task = await _stored(
            db, carrier, task_type=ScheduledTaskType.inactive_candidate_followup
        )

        response = await client.patch(
            _url(carrier, task.id),
            headers=_auth(admin_token),
            json={"config": {"archive_after_hours": 0}},
        )

        assert response.status_code == 422
        assert "config.archive_after_hours" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_a_stored_bad_config_does_not_block_other_edits(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user)
        task = await _stored(
            db,
            carrier,
            task_type=ScheduledTaskType.inactive_candidate_followup,
            config={"archive_after_hours": 0},
        )

        response = await client.patch(
            _url(carrier, task.id),
            headers=_auth(admin_token),
            json={"name": "Renamed"},
        )

        assert response.status_code == 200, response.text

    @pytest.mark.asyncio
    async def test_task_types_publishes_the_ranges_the_routes_enforce(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/task-types",
            headers=_auth(admin_token),
        )

        schemas = {t["type"]: t["config_schema"] for t in response.json()}
        assert schemas["inactive_candidate_followup"]["archive_after_hours"] == {
            "type": "integer",
            "default": 72,
            "minimum": 24,
            "maximum": 8760,
        }
        assert schemas["weekly_kpi_report"]["days"]["minimum"] == 1


class TestMinimumInterval:
    """One a minute, a KPI report went out 1,440 times a day."""

    @pytest.mark.asyncio
    async def test_create_refuses_an_interval_under_an_hour(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user)

        under = await client.post(
            _url(carrier),
            headers=_auth(admin_token),
            json={**_CREATE, "interval_minutes": 59},
        )
        at = await client.post(
            _url(carrier),
            headers=_auth(admin_token),
            json={**_CREATE, "interval_minutes": 60},
        )

        assert under.status_code == 422
        assert "at least 60" in under.json()["detail"]
        assert at.status_code == 201, at.text

    @pytest.mark.asyncio
    async def test_update_refuses_an_interval_under_an_hour(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user)
        task = await _stored(db, carrier)

        response = await client.patch(
            _url(carrier, task.id),
            headers=_auth(admin_token),
            json={"interval_minutes": 1},
        )

        assert response.status_code == 422
        assert "at least 60" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_a_stored_short_interval_keeps_its_other_edits(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A row written before the floor still saves an edit that leaves its
        schedule alone, and the edit that raises the interval."""
        carrier = await _carrier(db, admin_user)
        task = await _stored(db, carrier, interval_minutes=1)

        rename = await client.patch(
            _url(carrier, task.id),
            headers=_auth(admin_token),
            json={"name": "Renamed", "delivery_channels": ["in_app"]},
        )
        raise_it = await client.patch(
            _url(carrier, task.id),
            headers=_auth(admin_token),
            json={"interval_minutes": 1440},
        )

        assert rename.status_code == 200, rename.text
        assert raise_it.status_code == 200, raise_it.text

    @pytest.mark.asyncio
    async def test_a_system_row_resumes_whatever_its_interval(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Resuming re-validates the schedule; the floor is for user-created
        rows, and the seeders own the system ones'."""
        carrier = await _carrier(db, admin_user)
        task = await _stored(
            db,
            carrier,
            task_type=ScheduledTaskType.compliance_scan,
            interval_minutes=30,
            is_system=True,
            status=ScheduledTaskStatus.paused,
        )

        response = await client.patch(
            _url(carrier, task.id),
            headers=_auth(admin_token),
            json={"status": "active"},
        )

        assert response.status_code == 200, response.text

    @pytest.mark.asyncio
    async def test_a_wall_clock_schedule_is_not_held_to_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, admin_user)

        response = await client.post(
            _url(carrier),
            headers=_auth(admin_token),
            json={
                "name": "Daily",
                "task_type": "weekly_kpi_report",
                "schedule_type": "daily",
                "run_at_time": "07:00",
            },
        )

        assert response.status_code == 201, response.text
