"""Agent actions over the API: the gate on a bot write, the decisions, the replay.

The policy middleware is exercised through the real app with the bot key, the
way the Tier-2 tools and every headless run reach it; a person's bearer token
on the same route is the exempt side. Approving is carried out by
``executors.run_action`` — what the Celery task runs — against the same app and
database, so the replay goes through the route as the approver would.

Skipped until the pinned ``fleetmule-core`` carries agent actions: importing
the missing module at file scope would be a collection error, which aborts the
whole run rather than this file.
"""

import pytest

pytest.importorskip(
    "fleetmule_core.services.agent_actions",
    reason="fleetmule-core pin predates agent actions",
)

from datetime import UTC, datetime, timedelta  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest.mock import AsyncMock  # noqa: E402

from fastapi.routing import APIRoute  # noqa: E402
from fleetmule_core.models.agent_action import (  # noqa: E402
    AgentAction,
    AgentActionStatus,
    DecisionMode,
)
from fleetmule_core.models.agent_policy import CarrierAgentPolicy  # noqa: E402
from fleetmule_core.models.audit_log import AuditLog  # noqa: E402
from fleetmule_core.models.carrier import Carrier as Client  # noqa: E402
from fleetmule_core.models.carrier_role import CarrierRole  # noqa: E402
from fleetmule_core.models.driver import Driver  # noqa: E402
from fleetmule_core.models.notification import (  # noqa: E402
    NotificationType,
    UserNotification,
)
from fleetmule_core.models.task import Task, TaskStatus  # noqa: E402
from fleetmule_core.models.user import User  # noqa: E402
from fleetmule_core.models.user_carrier_role import UserCarrierRole  # noqa: E402
from fleetmule_core.rbac.carrier_role_service import (  # noqa: E402
    has_carrier_permission,
)
from fleetmule_core.services import audit_service  # noqa: E402
from fleetmule_core.services.agent_actions import service  # noqa: E402
from fleetmule_core.services.agent_identity_service import (  # noqa: E402
    ensure_molly_membership,
)
from fleetmule_core.services.agent_policy.taxonomy import is_tier_b  # noqa: E402
from fleetmule_core.settings import get_settings as get_core_settings  # noqa: E402
from httpx import AsyncClient  # noqa: E402
from pydantic import SecretStr  # noqa: E402
from sqlalchemy import event  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402
from sqlmodel import select  # noqa: E402

from src.api.agent_action import declared_action  # noqa: E402
from src.api.v1.endpoints.agent_actions import MAX_RECORD_ID  # noqa: E402
from src.core.security import create_access_token  # noqa: E402
from src.events.types import AgentEventType  # noqa: E402
from src.middleware import agent_policy  # noqa: E402
from src.services.agent_actions import executors  # noqa: E402
from src.settings import get_settings as _orig_get_settings  # noqa: E402
from src.workers.tasks import agent_actions as agent_action_tasks  # noqa: E402
from tests.conftest import (
    requires_approval_surfaces_core,  # noqa: E402
    requires_session_revocation_core,  # noqa: E402
)

TEST_BOT_KEY = "agent-actions-test-bot-key-32-bytes-minimum"

_WRITES = frozenset({"POST", "PUT", "PATCH", "DELETE"})


# ──────────────────────────────────────────────
# Fixtures and helpers
# ──────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _bot_key(test_settings):
    """The shared bot key, on every settings object a request can reach.

    Same shape as ``test_bot_rest_auth``: the middleware and ``api/deps.py``
    both read ``get_settings()``, and an earlier test may have cleared and
    repopulated its cache with a different object.
    """
    from src.main import app

    original = test_settings.BOT_API_KEY
    test_settings.BOT_API_KEY = SecretStr(TEST_BOT_KEY)
    cached = _orig_get_settings()
    cached_original = cached.BOT_API_KEY
    if cached is not test_settings:
        cached.BOT_API_KEY = SecretStr(TEST_BOT_KEY)
    app.dependency_overrides[_orig_get_settings] = lambda: test_settings
    yield
    test_settings.BOT_API_KEY = original
    if cached is not test_settings:
        cached.BOT_API_KEY = cached_original
    app.dependency_overrides.pop(_orig_get_settings, None)


@pytest.fixture()
def govern(monkeypatch):
    """Switch the platform flag on for the carriers named."""

    def _govern(*carrier_ids: int) -> None:
        get_core_settings.cache_clear()
        monkeypatch.setenv("APP_AGENT_ACTIONS_ENABLED", "true")
        monkeypatch.setenv(
            "APP_AGENT_ACTIONS_CARRIER_ALLOWLIST", ",".join(map(str, carrier_ids))
        )
        get_core_settings.cache_clear()

    yield _govern
    get_core_settings.cache_clear()


@pytest.fixture()
def enqueued(monkeypatch) -> list[int]:
    """The action ids the approve endpoint queued a run for."""
    calls: list[int] = []
    monkeypatch.setattr(
        "src.api.v1.endpoints.agent_actions.enqueue_execution", calls.append
    )
    return calls


def _auth(user: User) -> dict[str, str]:
    token = create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
    )
    return {"Authorization": f"Bearer {token}"}


def _as_bot(user: User, **extra: str) -> dict[str, str]:
    return {
        "X-Bot-Api-Key": TEST_BOT_KEY,
        "X-Fleetmule-User-Id": str(user.id),
        "X-Fleetmule-Surface": "web_chat",
        **extra,
    }


def _tasks(carrier: Client, suffix: str = "/") -> str:
    return f"/api/v1/carriers/{carrier.id}/tasks{suffix}"


def _actions(carrier: Client, suffix: str = "") -> str:
    return f"/api/v1/carriers/{carrier.id}/agent-actions{suffix}"


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(
        name="Agent Actions Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _member(
    db: AsyncSession, carrier: Client, role_name: str, email: str
) -> User:
    """A user holding the seeded *role_name* on *carrier*, and nothing else."""
    user = User(email=email, first_name=role_name, last_name="Member", is_active=True)
    await user.save(db)
    role = (
        await db.exec(
            select(CarrierRole).where(
                CarrierRole.name == role_name, CarrierRole.carrier_id.is_(None)
            )
        )
    ).one()
    await UserCarrierRole(
        user_id=user.id, carrier_id=carrier.id, carrier_role_id=role.id
    ).save(db)
    return user


async def _policy(db: AsyncSession, carrier: Client, **columns) -> None:
    defaults = {"enabled": True, "shadow_mode": False}
    await CarrierAgentPolicy(carrier_id=carrier.id, **{**defaults, **columns}).save(db)


async def _task(db: AsyncSession, carrier: Client, creator: User) -> Task:
    task = Task(client_id=carrier.id, title="Chase the MVR", created_by=creator.id)
    await task.save(db)
    return task


async def _rows(db: AsyncSession, carrier: Client) -> list[AgentAction]:
    return list(
        (
            await db.exec(
                select(AgentAction)
                .where(AgentAction.client_id == carrier.id)
                .order_by(AgentAction.id)
            )
        ).all()
    )


async def _audit(db: AsyncSession, action: str) -> list[AuditLog]:
    return list(
        (await db.exec(select(AuditLog).where(AuditLog.action == action))).all()
    )


async def _propose_task(
    client: AsyncClient, carrier: Client, asker: User, title: str = "Chase the MVR"
) -> int:
    """A chat asking to create a task, held for approval. Returns the action id."""
    response = await client.post(
        _tasks(carrier), headers=_as_bot(asker), json={"title": title}
    )
    assert response.status_code == 409, response.text
    return response.json()["detail"]["action_id"]


async def _setup(db: AsyncSession, govern, usdot: str, **policy) -> tuple[Client, User]:
    """A governed carrier, its owner, and a policy asking before task work."""
    carrier = await _carrier(db, usdot)
    owner = await _member(db, carrier, "carrier_owner", f"owner-{usdot}@aa.test")
    govern(carrier.id)
    await _policy(
        db,
        carrier,
        **(policy or {"autonomy": {"task_management": "act_with_approval"}}),
    )
    return carrier, owner


# ──────────────────────────────────────────────
# The gate
# ──────────────────────────────────────────────


class TestTheGate:
    @pytest.mark.asyncio
    async def test_a_bot_tier_b_write_is_held_and_recorded(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        carrier, owner = await _setup(db, govern, "AA100001")
        task = await _task(db, carrier, owner)

        response = await client.delete(
            _tasks(carrier, f"/{task.id}"), headers=_as_bot(owner)
        )

        assert response.status_code == 409
        detail = response.json()["detail"]
        assert detail["code"] == "AGENT_APPROVAL_REQUIRED"
        [row] = await _rows(db, carrier)
        assert detail["action_id"] == row.id
        assert row.status is AgentActionStatus.proposed
        assert row.action_type.value == "delete_record"
        assert row.mode is DecisionMode.interactive
        assert row.permission_key == "tasks.edit"
        assert (row.entity_type, row.entity_id) == ("task", task.id)
        assert await Task.find(db, task.id) is not None

    @pytest.mark.asyncio
    async def test_a_write_the_asker_may_not_make_is_left_to_rbac(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        """Held instead, an approver's permission would do what RBAC refused them."""
        carrier, _owner = await _setup(db, govern, "AA100010")
        viewer = await _member(db, carrier, "viewer", "viewer-aa100010@aa.test")

        response = await client.post(
            _tasks(carrier), headers=_as_bot(viewer), json={"title": "Not theirs"}
        )

        assert response.status_code == 403
        assert await _rows(db, carrier) == []

    @pytest.mark.asyncio
    async def test_a_forged_bot_key_mints_no_action(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        """The key comparison is all that stands between an unauthenticated
        request and a proposal attributed to whichever user id it names."""
        carrier, owner = await _setup(db, govern, "AA100090")
        task = await _task(db, carrier, owner)

        response = await client.delete(
            _tasks(carrier, f"/{task.id}"),
            headers=_as_bot(owner, **{"X-Bot-Api-Key": TEST_BOT_KEY + "-wrong"}),
        )

        assert response.status_code == 403
        assert await _rows(db, carrier) == []
        assert await Task.find(db, task.id) is not None

    @pytest.mark.asyncio
    async def test_a_paused_carrier_refuses_a_bot_write_at_the_door(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        """The kill switch end to end, over real HTTP with the bot key.

        Every other test of the pause patches ``paused_policy``, calls
        fm-core's ``decide()`` directly, or reads only the flags the GET
        reports, so none of them pins that a request arriving at the API while
        a carrier is stopped is actually refused — which is the only form of
        the claim anybody cares about.
        """
        carrier, owner = await _setup(db, govern, "AA100200")
        policy = (
            await db.exec(
                select(CarrierAgentPolicy).where(
                    CarrierAgentPolicy.carrier_id == carrier.id
                )
            )
        ).one()
        policy.paused_at = datetime.now(UTC)
        policy.pause_reason = "Audit week"
        await policy.save(db)

        response = await client.post(
            _tasks(carrier), headers=_as_bot(owner), json={"title": "While stopped"}
        )

        assert response.status_code == 403, response.text
        detail = response.json()["detail"]
        # The code and status are what a `deny` override answers too, so the
        # reason is the only part that pins *the pause* as what refused.
        assert (detail["code"], detail["reason"]) == (
            "AGENT_POLICY_DENIED",
            "policy_paused",
        )
        assert "Audit week" in detail["message"], "the operator's reason reaches them"
        # A refusal records nothing: there is no proposal to approve later.
        assert await _rows(db, carrier) == []
        assert (
            await db.exec(select(Task).where(Task.client_id == carrier.id))
        ).all() == []

    @pytest.mark.asyncio
    async def test_a_repeat_of_a_held_write_gets_the_held_row_once_allowed(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        """Run beside the proposal instead, the write would happen twice once
        somebody approved it. A different write is not held back by it."""
        carrier, owner = await _setup(db, govern, "AA100011")
        action_id = await _propose_task(client, carrier, owner)
        policy = (
            await db.exec(
                select(CarrierAgentPolicy).where(
                    CarrierAgentPolicy.carrier_id == carrier.id
                )
            )
        ).one()
        policy.autonomy = {"task_management": "autonomous"}
        await policy.save(db)

        again = await client.post(
            _tasks(carrier), headers=_as_bot(owner), json={"title": "Chase the MVR"}
        )
        other = await client.post(
            _tasks(carrier), headers=_as_bot(owner), json={"title": "Chase the PSP"}
        )

        assert again.status_code == 409
        assert again.json()["detail"]["action_id"] == action_id
        assert other.is_success, other.text
        titles = (
            await db.exec(select(Task.title).where(Task.client_id == carrier.id))
        ).all()
        assert titles == ["Chase the PSP"]

    @pytest.mark.asyncio
    async def test_the_same_write_with_a_person_s_token_is_untouched(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        carrier, owner = await _setup(db, govern, "AA100002")
        task = await _task(db, carrier, owner)

        response = await client.delete(
            _tasks(carrier, f"/{task.id}"), headers=_auth(owner)
        )

        assert response.status_code == 204
        assert await _rows(db, carrier) == []

    @pytest.mark.asyncio
    async def test_with_the_platform_flag_off_a_bot_write_goes_through(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Every carrier, the day this deploys."""
        carrier = await _carrier(db, "AA100003")
        owner = await _member(db, carrier, "carrier_owner", "owner-aa100003@aa.test")
        await _policy(db, carrier)
        task = await _task(db, carrier, owner)

        response = await client.delete(
            _tasks(carrier, f"/{task.id}"), headers=_as_bot(owner)
        )

        assert response.status_code == 204
        assert await _rows(db, carrier) == []

    @pytest.mark.asyncio
    async def test_a_carrier_off_the_allowlist_goes_through(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        carrier = await _carrier(db, "AA100004")
        owner = await _member(db, carrier, "carrier_owner", "owner-aa100004@aa.test")
        govern(carrier.id + 1000)
        await _policy(db, carrier)
        task = await _task(db, carrier, owner)

        response = await client.delete(
            _tasks(carrier, f"/{task.id}"), headers=_as_bot(owner)
        )

        assert response.status_code == 204
        assert await _rows(db, carrier) == []

    @pytest.mark.asyncio
    async def test_a_denied_action_is_refused_and_nothing_is_recorded(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        carrier, owner = await _setup(
            db, govern, "AA100005", action_overrides={"delete_record": "deny"}
        )
        task = await _task(db, carrier, owner)

        response = await client.delete(
            _tasks(carrier, f"/{task.id}"), headers=_as_bot(owner)
        )

        assert response.status_code == 403
        assert response.json()["detail"]["code"] == "AGENT_POLICY_DENIED"
        assert await Task.find(db, task.id) is not None
        assert await _rows(db, carrier) == []

    @pytest.mark.asyncio
    async def test_a_route_that_changes_nothing_is_not_governed(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        carrier, owner = await _setup(db, govern, "AA100006")

        # Signing a URL files nothing. The empty body is refused by validation,
        # which runs after the gate — a governed route would have answered 409.
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/presign",
            json={},
            headers=_as_bot(owner),
        )

        assert response.status_code != 409
        assert await _rows(db, carrier) == []

    @pytest.mark.asyncio
    async def test_asking_twice_returns_the_proposal_already_waiting(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        carrier, owner = await _setup(db, govern, "AA100007")

        first = await _propose_task(client, carrier, owner)
        second = await _propose_task(client, carrier, owner)

        assert second == first
        assert len(await _rows(db, carrier)) == 1

    @pytest.mark.asyncio
    async def test_an_unattended_run_proposes_for_days_on_behalf_of_its_author(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        carrier, _owner = await _setup(db, govern, "AA100008")
        author = await _member(db, carrier, "recruiter", "author-aa100008@aa.test")
        # Acting as Molly: she is the only identity whose requester header is
        # honoured (see TestWhoAnUnattendedRunAsksFor for everyone else).
        molly = await ensure_molly_membership(db, carrier.id)

        response = await client.post(
            _tasks(carrier),
            headers=_as_bot(
                molly,
                **{
                    "X-Fleetmule-Agent-Source": "cron_agent",
                    "X-Fleetmule-Requested-By": str(author.id),
                },
            ),
            json={"title": "Weekly chase"},
        )

        assert response.status_code == 409
        [row] = await _rows(db, carrier)
        assert row.mode is DecisionMode.queued
        assert row.source_kind.value == "cron_agent"
        assert (row.requested_by_user_id, row.acting_user_id) == (author.id, molly.id)
        assert row.expires_at.replace(tzinfo=UTC) - datetime.now(UTC) > timedelta(
            days=1
        )

    @pytest.mark.asyncio
    async def test_an_allowed_write_runs_and_is_recorded_as_mollys(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        carrier, owner = await _setup(
            db, govern, "AA100009", autonomy={"task_management": "autonomous"}
        )

        response = await client.post(
            _tasks(carrier), headers=_as_bot(owner), json={"title": "Chase the PSP"}
        )

        assert response.status_code == 201
        [row] = await _rows(db, carrier)
        assert row.status is AgentActionStatus.executed
        assert row.result["resource_id"] == response.json()["id"]
        [entry] = await _audit(db, "agent_action.create_task")
        assert entry.actor_user_id is None
        assert entry.actor_name == audit_service.AGENT_ACTOR_NAME


class TestWhoAnUnattendedRunAsksFor:
    """Molly has thin permissions, so an unattended run is held on behalf of the
    person who owns the automation. The header naming them is the client's own,
    so it counts only from Molly and only for a member of the carrier."""

    async def _molly_carrier(self, db, govern, usdot: str):
        carrier, owner = await _setup(db, govern, usdot)
        molly = await ensure_molly_membership(db, carrier.id)
        candidate = Driver(client_id=carrier.id, first_name="Jane", last_name="Doe")
        await candidate.save(db)
        return carrier, owner, molly, candidate

    def _run_mvr(self, carrier: Client, candidate: Driver) -> str:
        return f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-mvr"

    def _cron(self, requester: User | None) -> dict[str, str]:
        headers = {"X-Fleetmule-Agent-Source": "cron_agent"}
        if requester is not None:
            headers["X-Fleetmule-Requested-By"] = str(requester.id)
        return headers

    @pytest.mark.asyncio
    async def test_molly_cannot_order_an_mvr_herself(self, db: AsyncSession, govern):
        """The premise: checked as herself, this would be a 403, not a proposal."""
        carrier, _owner, molly, _candidate = await self._molly_carrier(
            db, govern, "AA400001"
        )

        assert not await has_carrier_permission(db, molly, carrier.id, "hiring.manage")

    @pytest.mark.asyncio
    async def test_molly_acting_for_a_member_proposes_instead_of_a_403(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        carrier, _owner, molly, candidate = await self._molly_carrier(
            db, govern, "AA400002"
        )
        author = await _member(db, carrier, "carrier_admin", "admin-aa400002@aa.test")

        response = await client.post(
            self._run_mvr(carrier, candidate),
            headers=_as_bot(molly, **self._cron(author)),
        )

        assert response.status_code == 409, response.text
        assert response.json()["detail"]["code"] == "AGENT_APPROVAL_REQUIRED"
        [row] = await _rows(db, carrier)
        assert row.status is AgentActionStatus.proposed
        assert row.action_type.value == "order_mvr"
        assert row.source_kind.value == "cron_agent"
        assert (row.requested_by_user_id, row.acting_user_id) == (author.id, molly.id)
        await db.refresh(candidate)
        assert candidate.mvr_ordered_at is None

    @pytest.mark.asyncio
    async def test_a_requester_without_the_permission_is_left_to_rbac(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        carrier, _owner, molly, candidate = await self._molly_carrier(
            db, govern, "AA400003"
        )
        viewer = await _member(db, carrier, "viewer", "viewer-aa400003@aa.test")

        response = await client.post(
            self._run_mvr(carrier, candidate),
            headers=_as_bot(molly, **self._cron(viewer)),
        )

        assert response.status_code == 403
        assert await _rows(db, carrier) == []

    @pytest.mark.asyncio
    async def test_a_requester_who_is_not_a_member_is_ignored(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        """Naming the owner of *another* carrier lends no permission here."""
        carrier, _owner, molly, candidate = await self._molly_carrier(
            db, govern, "AA400004"
        )
        elsewhere = await _carrier(db, "AA400005")
        stranger = await _member(db, elsewhere, "carrier_owner", "o-aa400005@aa.test")

        response = await client.post(
            self._run_mvr(carrier, candidate),
            headers=_as_bot(molly, **self._cron(stranger)),
        )

        assert response.status_code == 403  # Molly's own permissions decide
        assert await _rows(db, carrier) == []

    @pytest.mark.asyncio
    async def test_an_inactive_requester_is_ignored(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        carrier, owner, molly, candidate = await self._molly_carrier(
            db, govern, "AA400006"
        )
        owner.is_active = False
        await owner.save(db)

        response = await client.post(
            self._run_mvr(carrier, candidate),
            headers=_as_bot(molly, **self._cron(owner)),
        )

        assert response.status_code == 403
        assert await _rows(db, carrier) == []

    @pytest.mark.asyncio
    async def test_the_service_user_cannot_be_named_as_a_requester(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        carrier, _owner, molly, candidate = await self._molly_carrier(
            db, govern, "AA400009"
        )

        response = await client.post(
            self._run_mvr(carrier, candidate),
            headers=_as_bot(molly, **self._cron(molly)),
        )

        assert response.status_code == 403
        assert await _rows(db, carrier) == []

    @pytest.mark.asyncio
    async def test_a_forged_header_from_a_person_buys_no_permission(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        """A viewer on the bot key names the owner: the owner's rights are not
        lent, so the request is judged exactly as the viewer's own."""
        carrier, owner, _molly, candidate = await self._molly_carrier(
            db, govern, "AA400007"
        )
        recruiter = await _member(db, carrier, "viewer", "view-aa400007@aa.test")
        assert not await has_carrier_permission(
            db, recruiter, carrier.id, "hiring.manage"
        )

        forged = await client.post(
            self._run_mvr(carrier, candidate),
            headers=_as_bot(recruiter, **self._cron(owner)),
        )
        own = await client.post(
            self._run_mvr(carrier, candidate), headers=_as_bot(recruiter)
        )

        assert (forged.status_code, own.status_code) == (403, 403)
        assert await _rows(db, carrier) == []

    @pytest.mark.asyncio
    async def test_a_forged_header_does_not_attribute_a_proposal_to_someone_else(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        carrier, owner, _molly, _candidate = await self._molly_carrier(
            db, govern, "AA400008"
        )
        recruiter = await _member(db, carrier, "recruiter", "rec-aa400008@aa.test")

        response = await client.post(
            _tasks(carrier),
            headers=_as_bot(recruiter, **self._cron(owner)),
            json={"title": "Chase"},
        )

        assert response.status_code == 409
        [row] = await _rows(db, carrier)
        assert row.requested_by_user_id == recruiter.id

    @pytest.mark.asyncio
    async def test_approving_runs_it_as_the_approver(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        carrier, owner, molly, candidate = await self._molly_carrier(
            db, govern, "AA400010"
        )
        author = await _member(db, carrier, "carrier_admin", "admin-aa400010@aa.test")
        held = await client.post(
            self._run_mvr(carrier, candidate),
            headers=_as_bot(molly, **self._cron(author)),
        )
        action_id = held.json()["detail"]["action_id"]
        recruiter = await _member(db, carrier, "recruiter", "rec-aa400010@aa.test")

        refused = await client.post(
            _actions(carrier, f"/{action_id}/approve"), headers=_auth(recruiter)
        )
        approved = await client.post(
            _actions(carrier, f"/{action_id}/approve"), headers=_auth(owner)
        )

        assert refused.status_code == 403
        assert approved.status_code == 200
        action = await executors.run_action(db, action_id)
        assert action.decided_by_user_id == owner.id
        # The replay reached the route under the owner's token, not Molly's.
        assert action.result["status_code"] != 403

    @pytest.mark.asyncio
    async def test_rejecting_a_headless_proposal_orders_nothing(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        carrier, owner, molly, candidate = await self._molly_carrier(
            db, govern, "AA400011"
        )
        held = await client.post(
            self._run_mvr(carrier, candidate),
            headers=_as_bot(molly, **self._cron(owner)),
        )
        action_id = held.json()["detail"]["action_id"]

        rejected = await client.post(
            _actions(carrier, f"/{action_id}/reject"), headers=_auth(owner)
        )

        assert rejected.json()["status"] == "rejected"
        assert await executors.run_action(db, action_id) is None
        await db.refresh(candidate)
        assert candidate.mvr_ordered_at is None


class TestDescribingTheRequest:
    def _route(self, operation_id: str) -> APIRoute:
        from src.main import app

        return next(
            r
            for r in app.routes
            if isinstance(r, APIRoute) and r.operation_id == operation_id
        )

    def test_the_record_is_the_innermost_id_in_the_path(self):
        params = {"client_id": "1", "incident_id": "4", "claim_id": "9"}

        assert agent_policy._entity(params) == ("claim", 9)

    def test_a_path_with_only_the_carrier_names_no_record(self):
        assert agent_policy._entity({"client_id": "1"}) == (None, None)

    def test_the_permission_is_the_one_the_route_enforces(self):
        assert agent_policy._permission_key(self._route("delete_task")) == "tasks.edit"

    def test_the_summary_is_the_route_s_own_description(self):
        summary = agent_policy._summary(self._route("run_mvr"), "candidate", 5)

        assert summary == (
            "Initiate an MVR check using the carrier's configured default "
            "provider (candidate 5)"
        )


# ──────────────────────────────────────────────
# Deciding
# ──────────────────────────────────────────────


class TestDeciding:
    @pytest.mark.asyncio
    async def test_approving_queues_the_run(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        carrier, owner = await _setup(db, govern, "AA200001")
        action_id = await _propose_task(client, carrier, owner)

        response = await client.post(
            _actions(carrier, f"/{action_id}/approve"),
            headers=_auth(owner),
            json={"note": "go ahead"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "approved"
        assert body["decided_by_user_id"] == owner.id
        assert body["decision_note"] == "go ahead"
        assert body["can_decide"] is False
        assert enqueued == [action_id]

    @pytest.mark.asyncio
    async def test_approving_twice_returns_the_first_decision(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        carrier, owner = await _setup(db, govern, "AA200002")
        action_id = await _propose_task(client, carrier, owner)
        url = _actions(carrier, f"/{action_id}/approve")

        first = await client.post(url, headers=_auth(owner))
        second = await client.post(url, headers=_auth(owner))

        assert second.status_code == 200
        assert second.json()["decided_at"] == first.json()["decided_at"]
        approvals = [
            e
            for e in await _audit(db, "agent_action.approved")
            if e.target_id == str(action_id)
        ]
        assert len(approvals) == 1

    @pytest.mark.asyncio
    async def test_a_viewer_cannot_approve(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        carrier, owner = await _setup(db, govern, "AA200003")
        viewer = await _member(db, carrier, "viewer", "viewer-aa200003@aa.test")
        action_id = await _propose_task(client, carrier, owner)

        response = await client.post(
            _actions(carrier, f"/{action_id}/approve"), headers=_auth(viewer)
        )

        assert response.status_code == 403
        assert (
            await service.get_action(db, carrier_id=carrier.id, action_id=action_id)
        ).status is AgentActionStatus.proposed
        assert enqueued == []

    @pytest.mark.asyncio
    async def test_the_asker_confirms_their_own_chat_proposal(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        """No ``agent.approve`` needed for what they asked for in this chat."""
        carrier, _owner = await _setup(db, govern, "AA200004")
        recruiter = await _member(db, carrier, "recruiter", "rec-aa200004@aa.test")
        action_id = await _propose_task(client, carrier, recruiter)

        response = await client.post(
            _actions(carrier, f"/{action_id}/approve"), headers=_auth(recruiter)
        )

        assert response.status_code == 200
        assert enqueued == [action_id]

    @pytest.mark.asyncio
    async def test_someone_else_s_chat_proposal_needs_agent_approve(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        carrier, owner = await _setup(db, govern, "AA200005")
        recruiter = await _member(db, carrier, "recruiter", "rec-aa200005@aa.test")
        action_id = await _propose_task(client, carrier, owner)

        response = await client.post(
            _actions(carrier, f"/{action_id}/approve"), headers=_auth(recruiter)
        )

        assert response.status_code == 403
        assert enqueued == []

    @pytest.mark.asyncio
    async def test_a_lapsed_proposal_answers_410_and_runs_nothing(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        carrier, owner = await _setup(db, govern, "AA200006")
        action_id = await _propose_task(client, carrier, owner)
        row = await service.get_action(db, carrier_id=carrier.id, action_id=action_id)
        row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
        db.add(row)
        await db.commit()

        response = await client.post(
            _actions(carrier, f"/{action_id}/approve"), headers=_auth(owner)
        )

        assert response.status_code == 410
        await db.refresh(row)
        assert row.status is AgentActionStatus.expired
        assert enqueued == []

    @pytest.mark.asyncio
    async def test_rejecting_discards_the_request_and_runs_nothing(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        carrier, owner = await _setup(db, govern, "AA200007")
        action_id = await _propose_task(client, carrier, owner)

        response = await client.post(
            _actions(carrier, f"/{action_id}/reject"),
            headers=_auth(owner),
            json={"note": "not this week"},
        )

        assert response.status_code == 200
        assert response.json()["status"] == "rejected"
        assert (
            await service.load_request_body(
                db,
                await service.get_action(
                    db, carrier_id=carrier.id, action_id=action_id
                ),
            )
            is None
        )
        assert await executors.run_action(db, action_id) is None
        assert enqueued == []

    @pytest.mark.asyncio
    async def test_another_carrier_s_action_is_not_found(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        carrier, owner = await _setup(db, govern, "AA200008")
        other = await _carrier(db, "AA200009")
        await _member(db, other, "carrier_owner", owner.email.replace("owner", "o2"))
        action_id = await _propose_task(client, carrier, owner)
        outsider_owner = (
            await db.exec(
                select(User).where(User.email == owner.email.replace("owner", "o2"))
            )
        ).one()

        response = await client.post(
            _actions(other, f"/{action_id}/approve"), headers=_auth(outsider_owner)
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_the_count_is_what_the_caller_could_decide(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        carrier, owner = await _setup(db, govern, "AA200010")
        recruiter = await _member(db, carrier, "recruiter", "rec-aa200010@aa.test")
        viewer = await _member(db, carrier, "viewer", "viewer-aa200010@aa.test")
        await _propose_task(client, carrier, owner, title="Owner asked")
        await _propose_task(client, carrier, recruiter, title="Recruiter asked")

        counts = {
            user.email: (
                await client.get(
                    "/api/v1/users/me/agent-approvals/count", headers=_auth(user)
                )
            ).json()["count"]
            for user in (owner, recruiter, viewer)
        }

        assert counts == {owner.email: 2, recruiter.email: 1, viewer.email: 0}

    @pytest.mark.asyncio
    async def test_the_listing_leaves_the_request_to_the_detail(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        carrier, owner = await _setup(db, govern, "AA200011")
        action_id = await _propose_task(client, carrier, owner)

        listing = await client.get(
            _actions(carrier), headers=_auth(owner), params={"status": "proposed"}
        )
        detail = await client.get(
            _actions(carrier, f"/{action_id}"), headers=_auth(owner)
        )

        [item] = listing.json()["items"]
        assert item["id"] == action_id
        assert item["can_decide"] is True
        assert "payload" not in item
        assert detail.json()["payload"]["path"] == _tasks(carrier)

    @pytest.mark.asyncio
    async def test_a_proposal_past_its_deadline_offers_no_decision(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        """From the deadline itself, before the sweep records the lapse.

        The row still says ``proposed`` then, and approving it answers 410.
        """
        carrier, owner = await _setup(db, govern, "AA209001")
        action_id = await _propose_task(client, carrier, owner)
        row = await service.get_action(db, carrier_id=carrier.id, action_id=action_id)
        row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
        db.add(row)
        await db.commit()

        listing = await client.get(_actions(carrier), headers=_auth(owner))
        detail = await client.get(
            _actions(carrier, f"/{action_id}"), headers=_auth(owner)
        )

        [item] = [item for item in listing.json()["items"] if item["id"] == action_id]
        assert item["can_decide"] is False
        assert detail.json()["can_decide"] is False

    @pytest.mark.asyncio
    async def test_a_page_costs_the_same_queries_whatever_its_length(
        self, client: AsyncClient, db: AsyncSession, engine, govern
    ):
        """Every row asks who may decide it, and after the first row the answer
        comes from the request's permission cache, so rows add no round trips."""
        carrier, owner = await _setup(db, govern, "AA200013")

        async def listed() -> tuple[int, int]:
            statements: list[str] = []

            def record(conn, cursor, statement, *args) -> None:
                # Transaction control is not a round trip this test is about:
                # the ``db`` fixture's SAVEPOINTs come and go with session
                # commits, so counting them would make the number depend on
                # where the session happened to be in its transaction.
                if statement.split(None, 1)[0].upper() in {
                    "BEGIN",
                    "SAVEPOINT",
                    "RELEASE",
                    "ROLLBACK",
                }:
                    return
                statements.append(statement)

            event.listen(engine.sync_engine, "before_cursor_execute", record)
            try:
                response = await client.get(
                    _actions(carrier),
                    headers=_auth(owner),
                    params={"status": "proposed"},
                )
            finally:
                event.remove(engine.sync_engine, "before_cursor_execute", record)
            return len(response.json()["items"]), len(statements)

        await _propose_task(client, carrier, owner, title="Only one")
        await listed()
        one = await listed()
        for n in range(5):
            await _propose_task(client, carrier, owner, title=f"Another {n}")
        six = await listed()

        assert (one[0], six[0]) == (1, 6)
        assert six[1] == one[1]

    @pytest.mark.asyncio
    async def test_feedback_is_kept(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        carrier, owner = await _setup(db, govern, "AA200012")
        action_id = await _propose_task(client, carrier, owner)

        response = await client.post(
            _actions(carrier, f"/{action_id}/feedback"),
            headers=_auth(owner),
            json={"feedback": "down", "note": "Wrong task"},
        )

        assert response.status_code == 200
        assert (response.json()["feedback"], response.json()["feedback_note"]) == (
            "down",
            "Wrong task",
        )


# ──────────────────────────────────────────────
# Carrying it out
# ──────────────────────────────────────────────


class TestCarryingItOut:
    async def _approved(self, client, db, govern, usdot: str, title: str):
        carrier, owner = await _setup(db, govern, usdot)
        recruiter = await _member(db, carrier, "recruiter", f"rec-{usdot}@aa.test")
        action_id = await _propose_task(client, carrier, recruiter, title=title)
        response = await client.post(
            _actions(carrier, f"/{action_id}/approve"), headers=_auth(owner)
        )
        assert response.status_code == 200
        return carrier, owner, recruiter, action_id

    @pytest.mark.asyncio
    async def test_an_approval_runs_as_the_approver_and_is_recorded_as_mollys(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        carrier, owner, recruiter, action_id = await self._approved(
            client, db, govern, "AA300001", "Chase the MVR for Jane"
        )

        action = await executors.run_action(db, action_id)

        assert action.status is AgentActionStatus.executed
        assert action.result["status_code"] == 201
        task = await Task.find(db, action.result["resource_id"])
        assert task.title == "Chase the MVR for Jane"
        assert task.created_by == owner.id
        [entry] = await _audit(db, "agent_action.create_task")
        assert entry.actor_name == audit_service.AGENT_ACTOR_NAME
        assert entry.metadata_["agent_action_id"] == action_id
        assert entry.metadata_["requested_by_user_id"] == recruiter.id

    @requires_session_revocation_core
    @pytest.mark.asyncio
    async def test_the_replay_runs_after_the_approver_signed_out(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        """ENG-1020: the replay's token is minted at the approver's current
        version, so a logout between approving and running costs nothing."""
        carrier, owner, _recruiter, action_id = await self._approved(
            client, db, govern, "AA300051", "Runs after a logout"
        )
        assert (
            await client.post("/api/v1/auth/logout", headers=_auth(owner))
        ).status_code == 204

        action = await executors.run_action(db, action_id)

        assert action.status is AgentActionStatus.executed
        assert action.result["status_code"] == 201

    @pytest.mark.asyncio
    async def test_the_person_who_asked_cannot_undo_what_ran(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        """Asking lets them confirm their own chat proposal; it never lets them reverse it."""
        carrier, _owner, recruiter, action_id = await self._approved(
            client, db, govern, "AA300101", "Asked for, not undone"
        )
        await executors.run_action(db, action_id)

        detail = await client.get(
            _actions(carrier, f"/{action_id}"), headers=_auth(recruiter)
        )
        undo = await client.post(
            _actions(carrier, f"/{action_id}/undo"), headers=_auth(recruiter)
        )

        assert detail.json()["can_undo"] is False
        assert detail.json()["can_give_feedback"] is False
        assert undo.status_code == 403

    @pytest.mark.asyncio
    async def test_a_viewer_can_neither_undo_it_nor_rate_it(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        carrier, _owner, _recruiter, action_id = await self._approved(
            client, db, govern, "AA300102", "Only watched"
        )
        await executors.run_action(db, action_id)
        viewer = await _member(db, carrier, "viewer", "viewer-aa300102@aa.test")

        undo = await client.post(
            _actions(carrier, f"/{action_id}/undo"), headers=_auth(viewer)
        )
        feedback = await client.post(
            _actions(carrier, f"/{action_id}/feedback"),
            headers=_auth(viewer),
            json={"feedback": "down"},
        )

        assert (undo.status_code, feedback.status_code) == (403, 403)
        carrier_id = carrier.id
        db.expire_all()  # read what the requests left, not this session's copy
        action = await service.get_action(
            db, carrier_id=carrier_id, action_id=action_id
        )
        assert action.status is AgentActionStatus.executed
        assert action.feedback is None

    @pytest.mark.asyncio
    async def test_an_approver_may_rate_what_cannot_be_undone(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        """Feedback follows the undo rule without needing a reversal to exist."""
        carrier, owner, _recruiter, action_id = await self._approved(
            client, db, govern, "AA300103", "Rated, then rejected"
        )
        reject = await client.post(
            _actions(carrier, f"/{action_id}/reject"), headers=_auth(owner)
        )

        detail = await client.get(
            _actions(carrier, f"/{action_id}"), headers=_auth(owner)
        )

        assert reject.status_code == 200
        assert detail.json()["can_undo"] is False
        assert detail.json()["can_give_feedback"] is True

    @pytest.mark.asyncio
    async def test_a_redelivered_run_does_nothing(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        carrier, _owner, _recruiter, action_id = await self._approved(
            client, db, govern, "AA300002", "Only once"
        )

        await executors.run_action(db, action_id)
        again = await executors.run_action(db, action_id)

        assert again is None
        tasks = (
            await db.exec(
                select(Task).where(
                    Task.client_id == carrier.id, Task.title == "Only once"
                )
            )
        ).all()
        assert len(tasks) == 1

    @pytest.mark.asyncio
    async def test_an_approver_no_longer_active_fails_the_run(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        _carrier_row, owner, _recruiter, action_id = await self._approved(
            client, db, govern, "AA300003", "Nobody to run as"
        )
        owner.is_active = False
        await owner.save(db)

        action = await executors.run_action(db, action_id)

        assert action.status is AgentActionStatus.failed
        assert "no active user" in action.error

    @pytest.mark.asyncio
    async def test_undo_takes_back_the_task_it_created(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        carrier, owner, _recruiter, action_id = await self._approved(
            client, db, govern, "AA300004", "Take me back"
        )
        action = await executors.run_action(db, action_id)

        response = await client.post(
            _actions(carrier, f"/{action_id}/undo"), headers=_auth(owner)
        )

        assert response.status_code == 200
        assert response.json()["status"] == "undone"
        task = await Task.find(db, action.result["resource_id"])
        await db.refresh(task)
        assert task.status is TaskStatus.removed

    @pytest.mark.asyncio
    async def test_an_action_with_no_reversal_is_refused_not_pretended(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        carrier, owner = await _setup(db, govern, "AA300005")
        task = await _task(db, carrier, owner)
        held = await client.delete(
            _tasks(carrier, f"/{task.id}"), headers=_as_bot(owner)
        )
        action_id = held.json()["detail"]["action_id"]
        await client.post(
            _actions(carrier, f"/{action_id}/approve"), headers=_auth(owner)
        )
        action = await executors.run_action(db, action_id)
        assert action.status is AgentActionStatus.executed

        response = await client.post(
            _actions(carrier, f"/{action_id}/undo"), headers=_auth(owner)
        )

        assert response.status_code == 409

    @pytest.mark.asyncio
    async def test_ordering_an_mvr_waits_and_rejecting_orders_nothing(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued
    ):
        carrier, owner = await _setup(db, govern, "AA300006")
        candidate = Driver(client_id=carrier.id, first_name="Jane", last_name="Doe")
        await candidate.save(db)

        held = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-mvr",
            headers=_as_bot(owner),
        )

        assert held.status_code == 409
        detail = held.json()["detail"]
        assert detail["code"] == "AGENT_APPROVAL_REQUIRED"
        assert detail["risk_tier"] == "b"
        assert "awaiting approval" in detail["message"]
        rejected = await client.post(
            _actions(carrier, f"/{detail['action_id']}/reject"), headers=_auth(owner)
        )
        assert rejected.json()["status"] == "rejected"
        assert await executors.run_action(db, detail["action_id"]) is None
        await db.refresh(candidate)
        assert candidate.mvr_ordered_at is None


# ──────────────────────────────────────────────
# The house rule
# ──────────────────────────────────────────────


def _routes(fragment: str) -> list[APIRoute]:
    from src.main import app

    return [
        route
        for route in app.routes
        if isinstance(route, APIRoute) and fragment in route.path
    ]


def _agent_tags(route: APIRoute) -> list[str]:
    return [t for t in (route.tags or []) if str(t).startswith("agent:")]


class TestTheHouseRule:
    """Read off the router: the tag is the whole difference, see the module."""

    @pytest.mark.parametrize(
        "fragment", ["/agent-actions", "/autopilot", "/agent-policy"]
    )
    def test_the_controls_over_molly_are_untagged(self, fragment: str):
        writes = [r for r in _routes(fragment) if r.methods & _WRITES]
        assert writes, f"no {fragment} write routes found; this proves nothing"

        tagged = {r.operation_id: _agent_tags(r) for r in writes if _agent_tags(r)}

        assert tagged == {}

    def test_the_agent_action_reads_are_tagged_so_molly_can_say_what_waits(self):
        reads = [r for r in _routes("/agent-actions") if r.methods == {"GET"}]

        assert {r.operation_id for r in reads} == {
            "list_agent_actions",
            "get_agent_action",
        }
        assert all(_agent_tags(r) == ["agent:tasks"] for r in reads)

    def test_the_approvals_count_is_untagged(self):
        [route] = _routes("/agent-approvals/count")

        assert _agent_tags(route) == []

    def test_scheduled_task_writes_stay_tagged_but_are_always_held(self):
        """The one control route an agent keeps: gated by tier, not by tag."""
        writes = [
            r
            for r in _routes("/scheduled-tasks")
            if r.methods & _WRITES and _agent_tags(r)
        ]
        assert writes

        assert all(
            declared_action(r.openapi_extra) == "create_automation" for r in writes
        )
        assert is_tier_b("create_automation")


# ──────────────────────────────────────────────
# Approval surfaces
# ──────────────────────────────────────────────


@requires_approval_surfaces_core
class TestTheApprovalSurfaces:
    @pytest.mark.asyncio
    async def test_the_inbox_lists_what_the_count_counts_with_its_carrier(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        carrier, owner = await _setup(db, govern, "AA400001")
        viewer = await _member(db, carrier, "viewer", "viewer-aa400001@aa.test")
        first = await _propose_task(client, carrier, owner, title="First")
        second = await _propose_task(client, carrier, owner, title="Second")

        async def inbox(user: User, **params: int) -> dict:
            response = await client.get(
                "/api/v1/users/me/agent-approvals", headers=_auth(user), params=params
            )
            assert response.status_code == 200, response.text
            return response.json()

        owners = await inbox(owner)
        count = await client.get(
            "/api/v1/users/me/agent-approvals/count", headers=_auth(owner)
        )
        page = await inbox(owner, limit=1)

        assert [item["id"] for item in owners["items"]] == [second, first]
        assert {item["carrier_name"] for item in owners["items"]} == {carrier.name}
        assert all(item["can_decide"] for item in owners["items"])
        assert count.json()["count"] == len(owners["items"])
        assert (await inbox(viewer))["items"] == []
        assert ([item["id"] for item in page["items"]], page["has_more"]) == (
            [second],
            True,
        )

    @pytest.mark.asyncio
    async def test_a_held_write_announces_its_proposal(
        self, client: AsyncClient, db: AsyncSession, govern, monkeypatch
    ):
        published = AsyncMock()
        monkeypatch.setattr(agent_policy, "publish_from_app", published)
        carrier, owner = await _setup(db, govern, "AA400002")

        action_id = await _propose_task(client, carrier, owner)

        published.assert_awaited_once()
        assert published.await_args.args[1] is AgentEventType.ACTION_PROPOSED
        assert published.await_args.kwargs == {
            "carrier_id": carrier.id,
            "action_id": action_id,
            "status": "proposed",
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("usdot", "body", "response_status", "outcome"),
        [
            pytest.param(
                "AA400003", {"title": "Just do it"}, 201, "executed", id="ran"
            ),
            pytest.param("AA400006", {}, 422, "failed", id="refused-by-the-route"),
        ],
    )
    async def test_a_write_the_policy_lets_through_announces_its_outcome(
        self,
        client: AsyncClient,
        db: AsyncSession,
        govern,
        monkeypatch,
        usdot: str,
        body: dict,
        response_status: int,
        outcome: str,
    ):
        """Once the outcome has committed, and not as a proposal: nothing waits."""
        order: list[str] = []
        published = AsyncMock(side_effect=lambda *_, **__: order.append("published"))
        monkeypatch.setattr(agent_policy, "publish_from_app", published)
        event.listen(db.sync_session, "after_commit", lambda _: order.append("commit"))
        carrier, owner = await _setup(
            db, govern, usdot, autonomy={"task_management": "autonomous"}
        )

        response = await client.post(_tasks(carrier), headers=_as_bot(owner), json=body)

        assert response.status_code == response_status, response.text
        [row] = await _rows(db, carrier)
        assert row.status.value == outcome
        published.assert_awaited_once()
        assert published.await_args.args[1] is AgentEventType.ACTION_EXECUTED
        assert published.await_args.kwargs == {
            "carrier_id": carrier.id,
            "action_id": row.id,
            "status": outcome,
        }
        assert order[-2:] == ["commit", "published"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("usdot", "allowlisted", "headers"),
        [
            pytest.param("AA400007", True, _auth, id="a-person-s-token"),
            pytest.param("AA400008", None, _as_bot, id="platform-flag-off"),
            pytest.param("AA400009", False, _as_bot, id="carrier-off-the-allowlist"),
        ],
    )
    async def test_a_write_nobody_governs_announces_nothing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        govern,
        monkeypatch,
        usdot: str,
        allowlisted: bool | None,
        headers,
    ):
        """The write the policy would let through, reaching the route unrecorded."""
        published = AsyncMock()
        monkeypatch.setattr(agent_policy, "publish_from_app", published)
        carrier = await _carrier(db, usdot)
        owner = await _member(db, carrier, "carrier_owner", f"owner-{usdot}@aa.test")
        await _policy(db, carrier, autonomy={"task_management": "autonomous"})
        if allowlisted is not None:
            govern(carrier.id if allowlisted else carrier.id + 1000)

        response = await client.post(
            _tasks(carrier), headers=headers(owner), json={"title": "Just do it"}
        )

        assert response.status_code == 201, response.text
        assert await _rows(db, carrier) == []
        published.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_publish_that_fails_leaves_the_allowed_write_as_it_was(
        self, client: AsyncClient, db: AsyncSession, govern, monkeypatch
    ):
        from src.main import app

        redis = SimpleNamespace(publish=AsyncMock(side_effect=ConnectionError("down")))
        monkeypatch.setattr(app.state, "unifiedchat_redis", redis, raising=False)
        carrier, owner = await _setup(
            db, govern, "AA400010", autonomy={"task_management": "autonomous"}
        )

        response = await client.post(
            _tasks(carrier), headers=_as_bot(owner), json={"title": "Just do it"}
        )

        assert response.status_code == 201, response.text
        [row] = await _rows(db, carrier)
        assert row.status is AgentActionStatus.executed
        redis.publish.assert_awaited_once()
        assert redis.publish.await_args.args[0] == AgentEventType.ACTION_EXECUTED.value

    @pytest.mark.asyncio
    async def test_deciding_announces_the_decision(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued, monkeypatch
    ):
        published = AsyncMock()
        monkeypatch.setattr(
            "src.api.v1.endpoints.agent_actions.publish_from_app", published
        )
        carrier, owner = await _setup(db, govern, "AA400004")
        approved = await _propose_task(client, carrier, owner, title="Yes")
        rejected = await _propose_task(client, carrier, owner, title="No")

        for action_id, verb in ((approved, "approve"), (rejected, "reject")):
            response = await client.post(
                _actions(carrier, f"/{action_id}/{verb}"), headers=_auth(owner)
            )
            assert response.status_code == 200, response.text

        assert [(c.args[1], c.kwargs) for c in published.await_args_list] == [
            (
                AgentEventType.ACTION_DECIDED,
                {"carrier_id": carrier.id, "action_id": approved, "status": "approved"},
            ),
            (
                AgentEventType.ACTION_DECIDED,
                {"carrier_id": carrier.id, "action_id": rejected, "status": "rejected"},
            ),
        ]

    @pytest.mark.asyncio
    async def test_a_run_tells_the_person_it_was_for_how_it_went(
        self, client: AsyncClient, db: AsyncSession, govern, enqueued, monkeypatch
    ):
        published = AsyncMock()
        monkeypatch.setattr(agent_action_tasks, "_publish", published)
        carrier, owner = await _setup(db, govern, "AA400005")
        recruiter = await _member(db, carrier, "recruiter", "rec-aa400005@aa.test")
        action_id = await _propose_task(client, carrier, recruiter)
        approval = await client.post(
            _actions(carrier, f"/{action_id}/approve"), headers=_auth(owner)
        )
        assert approval.status_code == 200, approval.text

        action = await executors.run_action(db, action_id)
        await agent_action_tasks._report_outcomes(db, [action])

        told = (
            await db.exec(
                select(UserNotification).where(
                    UserNotification.entity_type == "agent_action",
                    UserNotification.entity_id == action_id,
                )
            )
        ).all()
        assert [(n.user_id, n.type) for n in told] == [
            (recruiter.id, NotificationType.agent_action_executed)
        ]
        published.assert_awaited_once_with(
            AgentEventType.ACTION_EXECUTED, [(carrier.id, action_id, "executed")]
        )

    def test_only_a_run_somebody_approved_has_someone_to_tell(self):
        recipient = agent_action_tasks._outcome_recipient

        assert (
            recipient(SimpleNamespace(decided_by_user_id=None, requested_by_user_id=3))
            is None
        )
        assert (
            recipient(SimpleNamespace(decided_by_user_id=5, requested_by_user_id=3))
            == 3
        )
        assert (
            recipient(SimpleNamespace(decided_by_user_id=5, requested_by_user_id=None))
            == 5
        )


class TestImpossibleRecordsAreRefused:
    """PostgreSQL's INTEGER columns hold nothing past ``2**31 - 1`` and its text
    no NUL, and binding either fails the request as a 500 rather than matching
    nothing; the caller is told the value is wrong instead."""

    @pytest.mark.parametrize(
        ("entity_type", "entity_id"),
        [
            ("driver", 0),
            ("driver", MAX_RECORD_ID + 1),
            ("Driver", 3),
            ("\x00driver", 3),
        ],
        ids=["id-zero", "id-past-integer", "type-not-snake-case", "type-with-nul"],
    )
    @pytest.mark.asyncio
    async def test_the_listing_refuses_a_record_no_row_can_name(
        self, client: AsyncClient, db: AsyncSession, govern, entity_type, entity_id
    ):
        carrier, owner = await _setup(db, govern, "AA209100")

        response = await client.get(
            _actions(carrier),
            headers=_auth(owner),
            params={"entity_type": entity_type, "entity_id": entity_id},
        )

        assert response.status_code == 422, response.text

    @pytest.mark.parametrize(
        ("method", "suffix", "body"),
        [
            ("GET", "", None),
            ("POST", "/approve", None),
            ("POST", "/reject", None),
            ("POST", "/undo", None),
            ("POST", "/feedback", {"feedback": "up"}),
        ],
        ids=["detail", "approve", "reject", "undo", "feedback"],
    )
    @pytest.mark.parametrize(
        "action_id", [0, MAX_RECORD_ID + 1], ids=["zero", "past-integer"]
    )
    @pytest.mark.asyncio
    async def test_every_action_route_refuses_an_id_no_row_can_have(
        self,
        client: AsyncClient,
        db: AsyncSession,
        govern,
        method: str,
        suffix: str,
        body: dict | None,
        action_id: int,
    ):
        carrier, owner = await _setup(db, govern, "AA209101")

        response = await client.request(
            method,
            _actions(carrier, f"/{action_id}{suffix}"),
            headers=_auth(owner),
            json=body,
        )

        assert response.status_code == 422, response.text

    @pytest.mark.asyncio
    async def test_the_last_id_and_a_snake_case_type_are_looked_up(
        self, client: AsyncClient, db: AsyncSession, govern
    ):
        """The other side of both bounds: nothing matches, and nothing is refused."""
        carrier, owner = await _setup(db, govern, "AA209102")

        listed = await client.get(
            _actions(carrier),
            headers=_auth(owner),
            params={"entity_type": "work_order", "entity_id": MAX_RECORD_ID},
        )
        detail = await client.get(
            _actions(carrier, f"/{MAX_RECORD_ID}"), headers=_auth(owner)
        )

        assert listed.status_code == 200, listed.text
        assert listed.json()["items"] == []
        assert detail.status_code == 404, detail.text
