"""``/api/v1/users/me/schedules``: a user's own scheduled Molly runs."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

from fleetmule_core.models.scheduled_task import (
    RunStatus,
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskType,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token
from src.services.personal_schedule_service import (
    MAX_ACTIVE_SCHEDULES,
    PERSONAL_SCOPE,
)

BASE = "/api/v1/users/me/schedules"


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _daily(**over) -> dict:
    body = {
        "name": "Morning cards",
        "prompt": "Send me expiring medical cards for all my companies",
        "schedule_type": "daily",
        "run_at_time": "08:00",
        "timezone": "America/Chicago",
        "delivery_channels": ["in_app"],
    }
    body.update(over)
    return body


async def _other_user(db: AsyncSession, email="other@example.com") -> tuple[User, str]:
    user = User(
        email=email,
        first_name="Other",
        last_name="Person",
        role=SystemRoleEnum.manager,
        is_active=True,
    )
    await user.save(db)
    token = create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
    )
    return user, token


class TestCreate:
    async def test_create_daily_schedule_returns_schedule_with_next_run(
        self, client, test_user, test_token
    ):
        resp = await client.post(BASE + "/", json=_daily(), headers=_auth(test_token))
        assert resp.status_code == 201, resp.text
        data = resp.json()
        assert data["name"] == "Morning cards"
        assert data["prompt"].startswith("Send me expiring")
        assert data["schedule_type"] == "daily"
        assert data["status"] == "active"
        assert data["next_run_at"] is not None
        assert data["delivery_channels"] == ["in_app"]
        assert data["last_run_at"] is None and data["last_run_status"] is None
        assert data["timezone"] == "America/Chicago"

    async def test_created_row_is_personal_carrierless_and_owned(
        self, client, db, test_user, test_token
    ):
        resp = await client.post(BASE + "/", json=_daily(), headers=_auth(test_token))
        task = await ScheduledTask.find(db, resp.json()["id"])
        assert task.scope == PERSONAL_SCOPE
        assert task.client_id is None
        assert task.created_by == test_user.id
        assert task.task_type == ScheduledTaskType.cron_agent

    async def test_create_once_schedule(self, client, test_token):
        when = (datetime.now(UTC) + timedelta(minutes=20)).isoformat()
        resp = await client.post(
            BASE + "/",
            json={
                "name": "ENG-1160",
                "prompt": "Remind me to check ENG-1160",
                "schedule_type": "once",
                "run_once_at": when,
            },
            headers=_auth(test_token),
        )
        assert resp.status_code == 201, resp.text
        assert resp.json()["next_run_at"] is not None

    async def test_default_channel_is_in_app_when_telegram_not_linked(
        self, client, test_token
    ):
        body = _daily()
        del body["delivery_channels"]
        resp = await client.post(BASE + "/", json=body, headers=_auth(test_token))
        assert resp.json()["delivery_channels"] == ["in_app"]

    async def test_default_channel_is_telegram_when_linked(
        self, client, db, test_user, test_token
    ):
        test_user.telegram_chat_id = "4242"
        await test_user.save(db)
        body = _daily()
        del body["delivery_channels"]
        resp = await client.post(BASE + "/", json=body, headers=_auth(test_token))
        assert resp.json()["delivery_channels"] == ["telegram"]

    async def test_telegram_requested_but_not_linked_is_422(self, client, test_token):
        resp = await client.post(
            BASE + "/",
            json=_daily(delivery_channels=["telegram"]),
            headers=_auth(test_token),
        )
        assert resp.status_code == 422
        assert "Telegram" in resp.text

    async def test_unknown_channel_is_422(self, client, test_token):
        resp = await client.post(
            BASE + "/",
            json=_daily(delivery_channels=["email"]),
            headers=_auth(test_token),
        )
        assert resp.status_code == 422

    async def test_timezone_defaults_to_a_zone(self, client, test_token):
        body = _daily()
        del body["timezone"]
        resp = await client.post(BASE + "/", json=body, headers=_auth(test_token))
        assert resp.status_code == 201
        assert resp.json()["timezone"]

    async def test_interval_under_an_hour_is_422_with_a_clear_message(
        self, client, test_token
    ):
        resp = await client.post(
            BASE + "/",
            json={
                "name": "x",
                "prompt": "ping",
                "schedule_type": "interval",
                "interval_minutes": 30,
            },
            headers=_auth(test_token),
        )
        assert resp.status_code == 422
        assert "60 minutes" in resp.json()["detail"]

    async def test_interval_of_an_hour_is_accepted(self, client, test_token):
        resp = await client.post(
            BASE + "/",
            json={
                "name": "x",
                "prompt": "ping",
                "schedule_type": "interval",
                "interval_minutes": 60,
            },
            headers=_auth(test_token),
        )
        assert resp.status_code == 201

    async def test_prompt_over_2000_chars_is_422(self, client, test_token):
        resp = await client.post(
            BASE + "/", json=_daily(prompt="x" * 2001), headers=_auth(test_token)
        )
        assert resp.status_code == 422

    async def test_once_in_the_past_is_422(self, client, test_token):
        resp = await client.post(
            BASE + "/",
            json={
                "name": "x",
                "prompt": "Remind me to y",
                "schedule_type": "once",
                "run_once_at": (datetime.now(UTC) - timedelta(hours=1)).isoformat(),
            },
            headers=_auth(test_token),
        )
        assert resp.status_code == 422

    async def test_twenty_first_active_schedule_is_422(self, client, test_token):
        for i in range(MAX_ACTIVE_SCHEDULES):
            resp = await client.post(
                BASE + "/", json=_daily(name=f"s{i}"), headers=_auth(test_token)
            )
            assert resp.status_code == 201
        resp = await client.post(BASE + "/", json=_daily(), headers=_auth(test_token))
        assert resp.status_code == 422
        assert "20" in resp.json()["detail"]

    async def test_paused_schedules_do_not_count_toward_the_limit(
        self, client, test_token
    ):
        first = None
        for i in range(MAX_ACTIVE_SCHEDULES):
            resp = await client.post(
                BASE + "/", json=_daily(name=f"s{i}"), headers=_auth(test_token)
            )
            first = first or resp.json()["id"]
        pause = await client.patch(
            f"{BASE}/{first}", json={"status": "paused"}, headers=_auth(test_token)
        )
        assert pause.status_code == 200
        resp = await client.post(BASE + "/", json=_daily(), headers=_auth(test_token))
        assert resp.status_code == 201
        # ...and resuming the paused one now would be the 21st.
        resume = await client.patch(
            f"{BASE}/{first}", json={"status": "active"}, headers=_auth(test_token)
        )
        assert resume.status_code == 422

    async def test_unauthenticated_is_rejected(self, client):
        resp = await client.post(BASE + "/", json=_daily())
        assert resp.status_code in (401, 403)


class TestReadUpdateDelete:
    async def _create(self, client, token, **over) -> dict:
        resp = await client.post(BASE + "/", json=_daily(**over), headers=_auth(token))
        assert resp.status_code == 201, resp.text
        return resp.json()

    async def test_list_returns_only_my_schedules(self, client, db, test_token):
        mine = await self._create(client, test_token)
        _other, other_token = await _other_user(db)
        await self._create(client, other_token, name="theirs")
        resp = await client.get(BASE + "/", headers=_auth(test_token))
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        assert [i["id"] for i in data["items"]] == [mine["id"]]

    async def test_list_does_not_include_carrier_automations(
        self, client, db, test_user, test_token
    ):
        from fleetmule_core.models.carrier import Carrier

        carrier = Carrier(name="C", usdot_number="9911001")
        await carrier.save(db)
        await ScheduledTask(
            client_id=carrier.id,
            created_by=test_user.id,
            name="carrier job",
            task_type=ScheduledTaskType.cron_agent,
            delivery_channels=["in_app"],
        ).save(db)
        resp = await client.get(BASE + "/", headers=_auth(test_token))
        assert resp.json() == {"items": [], "total": 0}

    async def test_get_other_users_schedule_is_404(self, client, db, test_token):
        _other, other_token = await _other_user(db)
        theirs = await self._create(client, other_token)
        resp = await client.get(f"{BASE}/{theirs['id']}", headers=_auth(test_token))
        assert resp.status_code == 404

    async def test_other_user_cannot_patch_delete_trigger_or_read_runs(
        self, client, db, test_token
    ):
        _other, other_token = await _other_user(db)
        theirs = await self._create(client, other_token)
        url = f"{BASE}/{theirs['id']}"
        h = _auth(test_token)
        assert (
            await client.patch(url, json={"name": "x"}, headers=h)
        ).status_code == 404
        assert (await client.delete(url, headers=h)).status_code == 404
        assert (await client.post(url + "/trigger", headers=h)).status_code == 404
        assert (await client.get(url + "/runs", headers=h)).status_code == 404
        # ...and it is untouched.
        still = await client.get(url, headers=_auth(other_token))
        assert still.json()["name"] == "Morning cards"

    async def test_carrier_scheduled_task_is_not_reachable_here(
        self, client, db, test_user, test_token
    ):
        from fleetmule_core.models.carrier import Carrier

        carrier = Carrier(name="C2", usdot_number="9911002")
        await carrier.save(db)
        task = ScheduledTask(
            client_id=carrier.id,
            created_by=test_user.id,
            name="carrier job",
            task_type=ScheduledTaskType.cron_agent,
            delivery_channels=["in_app"],
        )
        await task.save(db)
        resp = await client.get(f"{BASE}/{task.id}", headers=_auth(test_token))
        assert resp.status_code == 404

    async def test_patch_prompt_and_name(self, client, test_token):
        s = await self._create(client, test_token)
        resp = await client.patch(
            f"{BASE}/{s['id']}",
            json={"name": "Renamed", "prompt": "New instruction"},
            headers=_auth(test_token),
        )
        assert resp.status_code == 200
        assert resp.json()["name"] == "Renamed"
        assert resp.json()["prompt"] == "New instruction"

    async def test_patch_schedule_recomputes_next_run_and_validates(
        self, client, test_token
    ):
        s = await self._create(client, test_token)
        ok = await client.patch(
            f"{BASE}/{s['id']}",
            json={"run_at_time": "21:30"},
            headers=_auth(test_token),
        )
        assert ok.status_code == 200
        assert ok.json()["run_at_time"] == "21:30"
        bad = await client.patch(
            f"{BASE}/{s['id']}",
            json={"schedule_type": "interval", "interval_minutes": 15},
            headers=_auth(test_token),
        )
        assert bad.status_code == 422

    async def test_pause_and_resume(self, client, test_token):
        s = await self._create(client, test_token)
        paused = await client.patch(
            f"{BASE}/{s['id']}", json={"status": "paused"}, headers=_auth(test_token)
        )
        assert paused.json()["status"] == "paused"
        resumed = await client.patch(
            f"{BASE}/{s['id']}", json={"status": "active"}, headers=_auth(test_token)
        )
        assert resumed.json()["status"] == "active"
        assert resumed.json()["next_run_at"] is not None

    async def test_status_other_than_active_or_paused_is_422(self, client, test_token):
        s = await self._create(client, test_token)
        resp = await client.patch(
            f"{BASE}/{s['id']}", json={"status": "disabled"}, headers=_auth(test_token)
        )
        assert resp.status_code == 422

    async def test_delete_returns_204_then_404(self, client, test_token):
        s = await self._create(client, test_token)
        assert (
            await client.delete(f"{BASE}/{s['id']}", headers=_auth(test_token))
        ).status_code == 204
        assert (
            await client.get(f"{BASE}/{s['id']}", headers=_auth(test_token))
        ).status_code == 404


class TestTriggerAndRuns:
    async def test_trigger_creates_a_queued_carrierless_run(
        self, client, db, test_token
    ):
        resp = await client.post(BASE + "/", json=_daily(), headers=_auth(test_token))
        sid = resp.json()["id"]
        runner = MagicMock()
        with patch.dict(
            "sys.modules",
            {"src.workers.tasks.agent_runner": MagicMock(execute_cron_agent=runner)},
        ):
            trig = await client.post(f"{BASE}/{sid}/trigger", headers=_auth(test_token))
        assert trig.status_code == 201, trig.text
        body = trig.json()
        assert body["status"] == "pending"
        assert body["client_id"] is None
        assert body["triggered_by"] == "manual"
        runner.delay.assert_called_once_with(sid, body["id"])

    async def test_runs_lists_newest_first_with_total(self, client, db, test_token):
        resp = await client.post(BASE + "/", json=_daily(), headers=_auth(test_token))
        sid = resp.json()["id"]
        for status in (RunStatus.success, RunStatus.failed):
            await ScheduledTaskRun(
                scheduled_task_id=sid, client_id=None, status=status
            ).save(db)
        runs = await client.get(f"{BASE}/{sid}/runs", headers=_auth(test_token))
        assert runs.status_code == 200
        data = runs.json()
        assert data["total"] == 2
        assert [r["status"] for r in data["items"]] == ["failed", "success"]
        # last_run_status on the schedule follows the newest run.
        got = await client.get(f"{BASE}/{sid}", headers=_auth(test_token))
        assert got.json()["last_run_status"] == "failed"


class TestCarrierRoutesDoNotSeePersonalSchedules:
    async def test_carrier_list_excludes_personal(
        self, client, db, test_user, test_token
    ):
        from fleetmule_core.models.carrier import Carrier

        from tests.conftest import give_carrier_access

        carrier = Carrier(name="C3", usdot_number="9911003")
        await carrier.save(db)
        await give_carrier_access(db, test_user, carrier)
        await client.post(BASE + "/", json=_daily(), headers=_auth(test_token))
        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            headers=_auth(test_token),
        )
        assert resp.status_code == 200
        names = [t["name"] for t in resp.json()["items"]]
        assert "Morning cards" not in names


class TestOwnerHardDelete:
    async def test_hard_deleting_the_owner_removes_their_personal_schedules(
        self, client, db, super_admin_user, super_admin_token
    ):
        owner, owner_token = await _other_user(db, "owner-gone@example.com")
        created = await client.post(
            BASE + "/", json=_daily(), headers=_auth(owner_token)
        )
        sid = created.json()["id"]
        owner_id = owner.id

        resp = await client.post(
            f"/api/v1/admin/users/{owner_id}/hard-delete",
            headers=_auth(super_admin_token),
        )
        assert resp.status_code == 200, resp.text
        assert await db.get(User, owner_id) is None
        assert await ScheduledTask.find(db, sid) is None
