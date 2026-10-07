"""Compliance reminders: the setup page, and the gates around it.

A reminder is a recurring outbound message, so the same rule the daily brief
follows applies — starting one is a decision a human makes, and the agent acts
as the signed-in user, so the only mechanism that can tell them apart is the
``agent:*`` tag the reminder router deliberately does not carry. Several tests
here exist for that one fact.

The rest is the seam a cross-repo release opens: core seeds these rows, this
app runs them, and core is tagged and pinned before the handler merges.
"""

from datetime import UTC, datetime, timedelta

import pytest
from fastapi import status

# The pin window: this repo lands before the fleetmule-core release carrying
# the compliance-reminder catalog. A module-scope import of it is not a skipped
# feature — pytest aborts the *entire run* on a collection error, so nobody
# could run any of the suite until the pin moves.
pytest.importorskip(
    "fleetmule_core.constants.compliance_reminders",
    reason="fleetmule-core pin predates the compliance-reminder catalog",
)

from fleetmule_core.constants.compliance_reminders import BY_ID, CATALOG
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.scheduled_task import (
    ScheduledTask,
    ScheduledTaskStatus,
    ScheduledTaskType,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from fleetmule_core.services.compliance_reminder_catalog import (
    ensure_compliance_reminders,
    existing_reminders,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

BASE = "/api/v1/carriers/{cid}/compliance-reminders"


async def _carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(
        name="Reminder Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


async def _row(db: AsyncSession, carrier_id: int, preset_id: str) -> ScheduledTask:
    return (await existing_reminders(db, carrier_id))[preset_id]


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class TestSeeding:
    @pytest.mark.asyncio
    async def test_every_preset_is_seeded_paused(self, db: AsyncSession):
        """Off, because nobody asked for it yet — and one row per preset, so
        switching one on is a status change rather than a create."""
        carrier = await _carrier(db, usdot="CR100001")

        await ensure_compliance_reminders(db, carrier.id)

        rows = await existing_reminders(db, carrier.id)
        assert set(rows) == {p.preset_id for p in CATALOG}
        for task in rows.values():
            assert task.status == ScheduledTaskStatus.paused
            assert task.is_system is True
            # A paused row is not due for anything; a stale instant would make
            # the automations page promise a run that cannot happen.
            assert task.next_run_at is None

    @pytest.mark.asyncio
    async def test_it_is_not_seeded_for_a_host_with_no_handler(self, db: AsyncSession):
        """The window a cross-repo release opens, closed at the seam.

        Core is tagged and pinned before the PR carrying the handler merges.
        Without this gate every carrier would hold six rows for something
        nothing can run, listed as working features.
        """
        from fleetmule_core.services.compliance_service import (
            ensure_system_automations,
        )

        carrier = await _carrier(db, usdot="CR100002")

        await ensure_system_automations(db, carrier.id, runnable_types=set())

        assert await existing_reminders(db, carrier.id) == {}

    @pytest.mark.asyncio
    async def test_this_app_declares_it_can_run_them(self, db: AsyncSession):
        """Through this app's wrapper, not the core function.

        The declaration is derived from the handler registry itself, so this
        fails the moment the handler is dropped — which is the case that would
        otherwise leave the rows seeded and unrunnable.
        """
        from src.services.system_automations import seed_system_automations

        carrier = await _carrier(db, usdot="CR100003")

        await seed_system_automations(db, carrier.id)

        assert set(await existing_reminders(db, carrier.id)) == {
            p.preset_id for p in CATALOG
        }

    @pytest.mark.asyncio
    async def test_a_reseed_never_undoes_a_carriers_choice(self, db: AsyncSession):
        """In either direction, and it must not reset an edited lead time."""
        from src.services.system_automations import seed_system_automations

        carrier = await _carrier(db, usdot="CR100004")
        await seed_system_automations(db, carrier.id)

        task = await _row(db, carrier.id, "ifta_quarterly")
        task.status = ScheduledTaskStatus.active
        task.config = {**task.config, "lead_days": 45}
        await task.save(db)

        await seed_system_automations(db, carrier.id)

        again = await _row(db, carrier.id, "ifta_quarterly")
        assert again.status == ScheduledTaskStatus.active
        assert again.config["lead_days"] == 45


class TestListing:
    @pytest.mark.asyncio
    async def test_it_lists_the_catalog_in_catalog_order(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """Ordered by the catalog rather than by the rows, so the page reads
        the same for every carrier."""
        carrier = await _carrier(db, usdot="CR100010")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_compliance_reminders(db, carrier.id)
        await db.commit()

        resp = await client.get(
            BASE.format(cid=carrier.id) + "/", headers=_auth(admin_token)
        )

        assert resp.status_code == 200
        body = resp.json()
        assert [r["preset_id"] for r in body] == [p.preset_id for p in CATALOG]
        ifta = next(r for r in body if r["preset_id"] == "ifta_quarterly")
        assert ifta["enabled"] is False
        assert ifta["lead_days"] is None
        # Both are shown, because "90 days (default)" and "90 days, chosen"
        # read differently on the page.
        assert ifta["default_lead_days"] == BY_ID["ifta_quarterly"].lead_days
        assert ifta["effective_lead_days"] == BY_ID["ifta_quarterly"].lead_days

    @pytest.mark.asyncio
    async def test_a_carrier_with_no_rows_lists_nothing(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """Not synthesised from the catalog: a card with no row behind it has
        nothing for the toggle to change, so showing it promises a control
        that 404s."""
        carrier = await _carrier(db, usdot="CR100011")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await db.commit()

        resp = await client.get(
            BASE.format(cid=carrier.id) + "/", headers=_auth(admin_token)
        )

        assert resp.status_code == 200
        assert resp.json() == []


class TestUpdating:
    @pytest.mark.asyncio
    async def test_switching_one_on_gives_it_a_next_run(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, usdot="CR100020")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_compliance_reminders(db, carrier.id)
        await db.commit()

        resp = await client.put(
            BASE.format(cid=carrier.id) + "/ifta_quarterly",
            json={"enabled": True},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200
        assert resp.json()["enabled"] is True
        task = await _row(db, carrier.id, "ifta_quarterly")
        assert task.status == ScheduledTaskStatus.active
        assert task.next_run_at is not None

    @pytest.mark.asyncio
    async def test_switching_one_off_clears_its_next_run(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """Both halves, because ``next_run_at`` is read by people as well as
        by the poller: a stale instant tells the automations page that a
        switched-off reminder is due next Tuesday."""
        carrier = await _carrier(db, usdot="CR100021")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_compliance_reminders(db, carrier.id)
        await db.commit()
        url = BASE.format(cid=carrier.id) + "/ifta_quarterly"

        await client.put(url, json={"enabled": True}, headers=_auth(admin_token))
        resp = await client.put(
            url, json={"enabled": False}, headers=_auth(admin_token)
        )

        assert resp.status_code == 200
        assert resp.json()["next_run_at"] is None
        task = await _row(db, carrier.id, "ifta_quarterly")
        assert task.status == ScheduledTaskStatus.paused
        assert task.next_run_at is None

    @pytest.mark.asyncio
    async def test_a_wider_lead_time_moves_the_next_send_earlier(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """The point of the field. Leaving ``next_run_at`` where it was would
        keep the old lead for the coming deadline, which reads as the field
        not working."""
        carrier = await _carrier(db, usdot="CR100022")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_compliance_reminders(db, carrier.id)
        await db.commit()
        url = BASE.format(cid=carrier.id) + "/ifta_quarterly"

        on = await client.put(url, json={"enabled": True}, headers=_auth(admin_token))
        default_next = on.json()["next_run_at"]

        resp = await client.put(url, json={"lead_days": 60}, headers=_auth(admin_token))

        assert resp.status_code == 200
        assert resp.json()["lead_days"] == 60
        assert resp.json()["effective_lead_days"] == 60
        assert resp.json()["next_run_at"] < default_next

    @pytest.mark.asyncio
    async def test_toggling_does_not_reset_a_chosen_lead_time(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """A partial update that sends only ``enabled`` must leave the lead
        time alone. The endpoint reads ``model_fields_set`` rather than
        testing for ``None``, because ``lead_days: null`` is a real value."""
        carrier = await _carrier(db, usdot="CR100023")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_compliance_reminders(db, carrier.id)
        await db.commit()
        url = BASE.format(cid=carrier.id) + "/ifta_quarterly"

        await client.put(url, json={"lead_days": 60}, headers=_auth(admin_token))
        resp = await client.put(url, json={"enabled": True}, headers=_auth(admin_token))

        assert resp.status_code == 200
        assert resp.json()["lead_days"] == 60

    @pytest.mark.asyncio
    async def test_an_explicit_null_lead_time_restores_the_default(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """The other side of the bullet above: sending ``null`` on purpose is
        how a carrier goes back to the shipped default, and it has to be
        distinguishable from not sending the field at all."""
        carrier = await _carrier(db, usdot="CR100024")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_compliance_reminders(db, carrier.id)
        await db.commit()
        url = BASE.format(cid=carrier.id) + "/ifta_quarterly"

        await client.put(url, json={"lead_days": 60}, headers=_auth(admin_token))
        resp = await client.put(
            url, json={"lead_days": None}, headers=_auth(admin_token)
        )

        assert resp.status_code == 200
        assert resp.json()["lead_days"] is None
        assert resp.json()["effective_lead_days"] == BY_ID["ifta_quarterly"].lead_days

    @pytest.mark.asyncio
    async def test_an_empty_body_is_refused(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """A no-op that answered 200 would be indistinguishable from a change
        that landed — which is what a model composing arguments hits first."""
        carrier = await _carrier(db, usdot="CR100025")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_compliance_reminders(db, carrier.id)
        await db.commit()

        resp = await client.put(
            BASE.format(cid=carrier.id) + "/ifta_quarterly",
            json={},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_a_null_enabled_is_refused(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """The other side of the ``lead_days: null`` case. There is no default
        state for a switch, so a null can only be a mistake — and ignoring it
        would answer 200 over unchanged state."""
        carrier = await _carrier(db, usdot="CR100029")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_compliance_reminders(db, carrier.id)
        await db.commit()

        resp = await client.put(
            BASE.format(cid=carrier.id) + "/ifta_quarterly",
            json={"enabled": None},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 422
        assert (
            await _row(db, carrier.id, "ifta_quarterly")
        ).status == ScheduledTaskStatus.paused

    @pytest.mark.asyncio
    async def test_a_refused_request_applies_none_of_its_other_fields(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """A request carrying a good field and a bad one changes nothing.

        The refusal is checked before either is written, so a caller cannot
        half-apply an update it was told was rejected — and a model that reads
        the 422 as "nothing happened" is right.
        """
        carrier = await _carrier(db, usdot="CR100031")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_compliance_reminders(db, carrier.id)
        await db.commit()

        resp = await client.put(
            BASE.format(cid=carrier.id) + "/ifta_quarterly",
            json={"enabled": None, "lead_days": 45},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 422
        task = await _row(db, carrier.id, "ifta_quarterly")
        assert (task.config or {}).get("lead_days") is None
        assert task.status == ScheduledTaskStatus.paused

    @pytest.mark.asyncio
    async def test_a_lead_time_past_the_ceiling_is_refused(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        from fleetmule_core.schemas.compliance_reminder import MAX_LEAD_DAYS

        carrier = await _carrier(db, usdot="CR100026")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_compliance_reminders(db, carrier.id)
        await db.commit()

        resp = await client.put(
            BASE.format(cid=carrier.id) + "/ifta_quarterly",
            json={"lead_days": MAX_LEAD_DAYS + 1},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_the_widest_allowed_lead_still_schedules_a_send(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """The arithmetic walks a fixed number of periods, and a lead longer
        than the walk covers used to answer ``None`` — which the scheduler
        stores as "no next run", retiring the reminder on the carrier who
        asked for the most warning."""
        from fleetmule_core.schemas.compliance_reminder import MAX_LEAD_DAYS

        carrier = await _carrier(db, usdot="CR100027")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_compliance_reminders(db, carrier.id)
        await db.commit()

        resp = await client.put(
            BASE.format(cid=carrier.id) + "/ifta_quarterly",
            json={"enabled": True, "lead_days": MAX_LEAD_DAYS},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200
        assert resp.json()["next_run_at"] is not None

    @pytest.mark.asyncio
    async def test_an_unknown_preset_is_a_404(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, usdot="CR100028")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_compliance_reminders(db, carrier.id)
        await db.commit()

        resp = await client.put(
            BASE.format(cid=carrier.id) + "/no_such_preset",
            json={"enabled": True},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 404


class TestPermissions:
    """Both directions of the gate, on both routes."""

    async def _viewer(
        self, db: AsyncSession, *, actor: User, carrier: Client, email: str
    ) -> User:
        user = User(email=email, first_name="Read", last_name="Only", is_active=True)
        await user.save(db)
        await UserClientMembership(
            user_id=user.id, client_id=carrier.id, access_scope="full"
        ).save(db)
        await assign_carrier_role(
            db, user=user, carrier_id=carrier.id, role_name="viewer", actor=actor
        )
        return user

    @pytest.mark.asyncio
    async def test_a_viewer_may_read_but_not_change(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """``viewer`` holds ``automations.view`` and not ``automations.manage``,
        which is exactly the split these two routes are gated on."""
        from src.core.security import create_access_token

        carrier = await _carrier(db, usdot="CR100030")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_compliance_reminders(db, carrier.id)
        viewer = await self._viewer(
            db, actor=admin_user, carrier=carrier, email="cr-viewer@example.com"
        )
        await db.commit()
        token = create_access_token(token_version=0, subject=str(viewer.id))

        read = await client.get(BASE.format(cid=carrier.id) + "/", headers=_auth(token))
        write = await client.put(
            BASE.format(cid=carrier.id) + "/ifta_quarterly",
            json={"enabled": True},
            headers=_auth(token),
        )

        assert read.status_code == 200
        assert write.status_code == 403
        assert (
            await _row(db, carrier.id, "ifta_quarterly")
        ).status == ScheduledTaskStatus.paused


class TestTheAgentSurface:
    """A reminder is a recurring outbound message. The agent acts as the
    signed-in user, so the tag is the only thing that can hold this line."""

    def test_neither_route_is_an_agent_tool(self):
        """Read off the generated manifest rather than the router, because the
        manifest is what ``fm-agents`` builds its tools from."""
        import json
        from pathlib import Path

        manifest = json.loads(Path("artifacts/agent_tool_manifest.json").read_text())
        tools = manifest["tools"] if isinstance(manifest, dict) else manifest
        assert tools, "manifest is empty — this test would pass over anything"
        ids = {t.get("operation_id") for t in tools}
        assert "list_compliance_reminders" not in ids
        assert "update_compliance_reminder" not in ids
        # The neighbouring tagged route is present, so this is a statement
        # about the tag and not about the manifest being unreadable.
        assert "trigger_scheduled_task" in ids

    @pytest.mark.asyncio
    async def test_the_agent_cannot_create_its_own_reminder(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """The tagged create route is reachable by the agent, so it refuses.
        A hand-built row would name no preset either, so nothing could
        schedule it and its handler would fail on every run."""
        carrier = await _carrier(db, usdot="CR100040")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await db.commit()

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/",
            json={
                "name": "My own reminder",
                "task_type": "compliance_reminder",
                "schedule_type": "interval",
                "interval_minutes": 60,
            },
            headers=_auth(admin_token),
        )

        assert resp.status_code == 422
        assert "compliance-reminders" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_a_reminder_cannot_be_triggered_manually(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """A trigger is not a schedule, but it is still an unsolicited
        outbound message — and it would send from a row left switched off,
        which has claimed no dedup key for the period."""
        carrier = await _carrier(db, usdot="CR100041")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_compliance_reminders(db, carrier.id)
        await db.commit()
        task = await _row(db, carrier.id, "ifta_quarterly")

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}/trigger",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 403
        assert "compliance-reminders" in resp.json()["detail"]


class TestTheGenericUpdateRoute:
    """The tagged route is the one the agent can reach, so it must refuse.

    Without this the untagged reminder router is decorative: the assistant
    would simply resume the row through the update endpoint it already has,
    which is exactly the hole the daily brief's refusal was written to close.
    """

    @pytest.mark.asyncio
    async def test_it_refuses_to_switch_a_reminder_on(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, usdot="CR100050")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_compliance_reminders(db, carrier.id)
        await db.commit()
        task = await _row(db, carrier.id, "ifta_quarterly")

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            json={"status": "active"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 403
        assert "compliance-reminders" in resp.json()["detail"]
        after = await _row(db, carrier.id, "ifta_quarterly")
        assert after.status == ScheduledTaskStatus.paused
        assert after.next_run_at is None

    @pytest.mark.asyncio
    async def test_it_refuses_to_switch_one_off_too(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """Both directions. One door, so the reminder route is the only place
        either half of the switch happens."""
        carrier = await _carrier(db, usdot="CR100051")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_compliance_reminders(db, carrier.id)
        await db.commit()
        await client.put(
            BASE.format(cid=carrier.id) + "/ifta_quarterly",
            json={"enabled": True},
            headers=_auth(admin_token),
        )
        task = await _row(db, carrier.id, "ifta_quarterly")

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/scheduled-tasks/{task.id}",
            json={"status": "paused"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 403
        assert (
            await _row(db, carrier.id, "ifta_quarterly")
        ).status == ScheduledTaskStatus.active

    @pytest.mark.asyncio
    async def test_the_reminder_route_can_still_switch_it_off(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """The other side of the refusal above, and the one that matters: a
        gate that leaves no way to turn the thing off is worse than no gate.
        Neither is this blocked by the mandatory-automation policy, which is
        about the sweeps the seeder forces back to active."""
        carrier = await _carrier(db, usdot="CR100052")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_compliance_reminders(db, carrier.id)
        await db.commit()
        url = BASE.format(cid=carrier.id) + "/ifta_quarterly"
        await client.put(url, json={"enabled": True}, headers=_auth(admin_token))

        resp = await client.put(
            url, json={"enabled": False}, headers=_auth(admin_token)
        )

        assert resp.status_code == 200
        assert resp.json()["enabled"] is False

    @pytest.mark.asyncio
    async def test_every_write_route_the_agent_can_reach_refuses_a_reminder(
        self, db: AsyncSession, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """The durable form of the two tests above.

        A fifth write route added to the tagged router later will not know
        about compliance reminders, and the failure is silent: the gate simply
        stops holding. Enumerating the routes from the router rather than from
        memory is what makes that show up here instead of in production.

        Each route is **called**, not read. A source-text match would pass for
        a route that merely names the type in a comment, which is the shape a
        future author is most likely to write while leaving the gate open.

        Stricter than the brief's equivalent: the brief permits
        ``run_at_time``/``timezone`` through update because it has nowhere else
        to set them, while a reminder's schedule comes from its preset and its
        lead time has its own route, so every write here must refuse.
        """
        carrier = await _carrier(db, usdot="CR100055")
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
        await ensure_compliance_reminders(db, carrier.id)
        await db.commit()
        task = await _row(db, carrier.id, "ifta_quarterly")

        from src.api.v1.endpoints import scheduled_tasks

        write_methods = {"POST", "PATCH", "PUT", "DELETE"}
        prefix = f"/api/v1/carriers/{carrier.id}/scheduled-tasks"
        checked: list[str] = []
        unguarded: list[str] = []

        for route in scheduled_tasks.router.routes:
            methods = set(getattr(route, "methods", set())) & write_methods
            if not methods:
                continue
            path = route.path.replace("{scheduled_task_id}", str(task.id))
            if "{" in path:
                continue
            url = f"{prefix}{'' if path == '/' else path}"
            for method in sorted(methods):
                response = await client.request(
                    method,
                    url,
                    headers=_auth(admin_token),
                    # Status-only on purpose. A body with a second field is
                    # refused by the generic ``is_system`` guard whatever the
                    # task type, so a sweep sending one passes without ever
                    # exercising the type refusal — and ``{"status": ...}``
                    # alone is precisely what that guard permits, so it is the
                    # payload the hole was open to.
                    json={"status": "active"},
                )
                result = f"{method} {route.path} -> {response.status_code}"
                checked.append(result)
                # POST / creates a task rather than addressing this one, so it
                # cannot 403 on a reminder — its refusal is a 422, covered
                # above. Everything that addresses a row must refuse.
                if "{scheduled_task_id}" not in route.path:
                    continue
                if response.status_code != status.HTTP_403_FORBIDDEN:
                    unguarded.append(result)

        assert checked, "no write routes were exercised — the sweep found nothing"
        assert not unguarded, (
            f"agent-reachable and does not refuse a reminder: {unguarded}"
        )
        after = await _row(db, carrier.id, "ifta_quarterly")
        assert after.status == ScheduledTaskStatus.paused


class TestTheScheduler:
    @pytest.mark.asyncio
    async def test_a_reminder_is_rescheduled_rather_than_retired(
        self, db: AsyncSession
    ):
        """The bug this guards is silent and terminal. These rows carry
        ``schedule_type=interval`` with no ``interval_minutes``, which the
        generic arithmetic reads as "the schedule is spent" — and the poller
        marks a spent task ``completed``, so the reminder would send once and
        never again.
        """
        from src.services.schedule_service import compute_next_run

        carrier = await _carrier(db, usdot="CR100060")
        await ensure_compliance_reminders(db, carrier.id)
        task = await _row(db, carrier.id, "ifta_quarterly")
        task.status = ScheduledTaskStatus.active
        await task.save(db)

        now = datetime.now(UTC)
        nxt = compute_next_run(task, now=now)

        assert nxt is not None
        # Strictly later, or the row is due again on the very next poll and
        # runs once a minute for the whole lead window.
        assert nxt > now

    @pytest.mark.asyncio
    async def test_a_paused_reminder_has_no_next_run(self, db: AsyncSession):
        from src.services.schedule_service import compute_next_run

        carrier = await _carrier(db, usdot="CR100061")
        await ensure_compliance_reminders(db, carrier.id)
        task = await _row(db, carrier.id, "ifta_quarterly")

        assert compute_next_run(task) is None

    @pytest.mark.asyncio
    async def test_it_never_returns_now_for_a_row_that_just_ran(self, db: AsyncSession):
        """Walked across a year of firings rather than checked once, because
        the failure is a boundary: a send computed as ``max(due - lead, now)``
        is still ``now`` the moment the run finishes."""
        from src.services.schedule_service import compute_next_run

        carrier = await _carrier(db, usdot="CR100062")
        await ensure_compliance_reminders(db, carrier.id)
        task = await _row(db, carrier.id, "oregon_monthly")
        task.status = ScheduledTaskStatus.active
        await task.save(db)

        now = datetime(2026, 1, 1, tzinfo=UTC)
        for _ in range(24):
            nxt = compute_next_run(task, now=now)
            assert nxt is not None and nxt > now
            # Stand where the run would have left us and ask again.
            now = nxt + timedelta(seconds=1)
