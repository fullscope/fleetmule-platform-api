"""The activity feed's API layer, run whether or not the pinned core carries the feed.

``fleetmule_core.services.agent_activity_service`` ships in a core release
after the approval surfaces. Until the pin carries it, ``api.py`` leaves the
router unmounted and ``tests/integration/test_agent_activity.py`` skips — so
what this repo adds on top of the feed would otherwise run nowhere: the record,
paging and ``since`` checks, the affordances each item offers, and what each
reader is told is left out. Here the service module is the real one where the
installed core has it, and a stand-in with the same shapes where it does not;
the router is
mounted on a bare app with authentication and the permission check stubbed.
What the feed itself returns is the integration suite's, against the real
service.

asyncio_mode = "auto" — bare ``async def test_*`` needs no decorator.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import itertools
import sys
import types
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

_SERVICE = "fleetmule_core.services.agent_activity_service"
_ENDPOINT = "src.api.v1.endpoints.agent_activity"
_URL = "/carriers/42/agent-activity"
_AT = datetime(2026, 9, 10, 12, 0, tzinfo=UTC)


class _Kind(StrEnum):
    agent_action = "agent_action"
    autopilot_event = "autopilot_event"
    task = "task"
    automation_run = "automation_run"


class _State(StrEnum):
    done = "done"
    waiting = "waiting"
    in_progress = "in_progress"
    failed = "failed"
    shadow = "shadow"
    stopped = "stopped"


@dataclass(frozen=True)
class _Entry:
    kind: _Kind
    id: int
    at: datetime
    state: _State
    status: str
    summary: str
    entity_type: str | None
    entity_id: int | None
    action: object | None = None


@dataclass(frozen=True)
class _Page:
    entries: list
    has_more: bool


@dataclass(frozen=True)
class _Visibility:
    tasks: bool
    tasks_of: int | None
    triage: bool
    runs: bool


#: Every permission the feed asks its reader about.
_EVERY_KEY = frozenset(
    {"tasks.view", "tasks.delete", "autopilot.view", "automations.view"}
)


@pytest.fixture
def service(monkeypatch):
    """The feed service module: core's own where installed, a stand-in otherwise."""
    try:
        module = importlib.import_module(_SERVICE)
    except ModuleNotFoundError:
        import fleetmule_core.services as services

        module = types.ModuleType(_SERVICE)
        module.__spec__ = importlib.machinery.ModuleSpec(_SERVICE, loader=None)
        module.ActivityKind = _Kind
        module.ActivityState = _State
        module.ActivityEntry = _Entry
        module.ActivityPage = _Page
        module.Visibility = _Visibility
        module.list_activity = AsyncMock()
        module.count_activity = AsyncMock()
        monkeypatch.setitem(sys.modules, _SERVICE, module)
        monkeypatch.setattr(services, "agent_activity_service", module, raising=False)
    # Imported afresh against whichever module is in place, and put back after.
    monkeypatch.delitem(sys.modules, _ENDPOINT, raising=False)
    return module


@pytest.fixture
def api(service):
    from fleetmule_core.db.session import get_db

    from src.api.deps import get_client, get_current_active_user

    endpoint = importlib.import_module(_ENDPOINT)
    app = FastAPI()
    app.include_router(
        endpoint.read_router, prefix="/carriers/{client_id}/agent-activity"
    )

    user = MagicMock(id=5)
    carrier = MagicMock(id=42)
    db = AsyncMock()

    async def _user():
        return user

    async def _carrier():
        return carrier

    async def _db():
        yield db

    app.dependency_overrides[get_current_active_user] = _user
    app.dependency_overrides[get_client] = _carrier
    app.dependency_overrides[get_db] = _db

    async def _find(_db, _id):
        return carrier

    async def _allowed(*_args, **_kwargs):
        return True

    with (
        patch("fleetmule_core.models.carrier.Carrier.find", new=_find),
        patch("src.deps.rbac.has_carrier_permission", new=_allowed),
        patch.object(endpoint, "has_carrier_permission", new=_allowed),
    ):
        yield SimpleNamespace(
            http=TestClient(app),
            endpoint=endpoint,
            service=service,
            db=db,
            user=user,
        )


def _entry(service, kind: str, id_: int, state: str, **fields):
    return service.ActivityEntry(
        kind=service.ActivityKind(kind),
        id=id_,
        at=_AT,
        state=service.ActivityState(state),
        status=fields.pop("status", state),
        summary=fields.pop("summary", "Chase the MVR"),
        entity_type=fields.pop("entity_type", None),
        entity_id=fields.pop("entity_id", None),
        action=fields.pop("action", None),
    )


class TestTheFeedRoute:
    def test_the_tool_summary_says_how_to_page_and_what_was_left_out(
        self, api, monkeypatch
    ):
        """The manifest keeps only the docstring's first paragraph, capped, so
        the paging hint, and where the reader is told what they are not shown,
        have to sit inside it to reach an agent at all."""
        import inspect
        from pathlib import Path

        script = (
            Path(__file__).resolve().parents[2]
            / "scripts"
            / "generate_agent_tool_manifest.py"
        )
        spec = importlib.util.spec_from_file_location("_manifest_gen_feed", script)
        assert spec and spec.loader
        generator = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, "_manifest_gen_feed", generator)
        spec.loader.exec_module(generator)

        summary = generator.manifest_summary(
            {"description": inspect.cleandoc(api.endpoint.list_agent_activity.__doc__)}
        )

        assert "``has_more`` marks another page." in summary, summary
        assert "which ``hidden`` names." in summary, summary

    def test_half_of_a_record_is_refused_before_the_feed_is_asked(
        self, api, monkeypatch
    ):
        listed = AsyncMock()
        monkeypatch.setattr(api.service, "list_activity", listed)

        response = api.http.get(_URL, params={"entity_type": "driver"})

        assert response.status_code == 422
        listed.assert_not_awaited()

    @pytest.mark.parametrize("entity_id", [0, 2**31], ids=["zero", "past-integer"])
    def test_an_id_no_record_can_have_is_refused_before_the_feed_is_asked(
        self, api, monkeypatch, entity_id
    ):
        """PostgreSQL's INTEGER columns hold nothing past ``2**31 - 1``; a larger
        id would fail the query as a 500 where the caller needs a 422."""
        listed = AsyncMock()
        monkeypatch.setattr(api.service, "list_activity", listed)

        response = api.http.get(
            _URL, params={"entity_type": "driver", "entity_id": entity_id}
        )

        assert response.status_code == 422
        listed.assert_not_awaited()

    @pytest.mark.parametrize(
        "entity_type", ["Driver", "\x00driver"], ids=["not-snake-case", "with-nul"]
    )
    def test_a_type_no_record_has_is_refused_before_the_feed_is_asked(
        self, api, monkeypatch, entity_type
    ):
        """Every record type is a snake_case name, and PostgreSQL's text holds no
        NUL: binding one would fail the query as a 500."""
        listed = AsyncMock()
        monkeypatch.setattr(api.service, "list_activity", listed)

        response = api.http.get(
            _URL, params={"entity_type": entity_type, "entity_id": 3}
        )

        assert response.status_code == 422
        listed.assert_not_awaited()

    @pytest.mark.parametrize("suffix", ["", "/summary"], ids=["feed", "summary"])
    def test_a_since_with_no_instant_in_utc_is_refused_before_the_feed_is_asked(
        self, api, monkeypatch, suffix
    ):
        """Valid as written, and before year 1 once in UTC, where PostgreSQL's
        driver would fail the query as a 500."""
        listed, counted = AsyncMock(), AsyncMock()
        monkeypatch.setattr(api.service, "list_activity", listed)
        monkeypatch.setattr(api.service, "count_activity", counted)

        response = api.http.get(
            f"{_URL}{suffix}", params={"since": "0001-01-01T00:00:00+05:00"}
        )

        assert response.status_code == 422, response.text
        listed.assert_not_awaited()
        counted.assert_not_awaited()

    @pytest.mark.parametrize(
        ("params", "expected"),
        [
            ({"limit": 100, "offset": 5000}, 200),
            ({"limit": 101}, 422),
            ({"limit": 0}, 422),
            ({"offset": 5001}, 422),
        ],
        ids=["deepest-page", "limit-too-high", "limit-zero", "offset-too-deep"],
    )
    def test_paging_is_bounded(self, api, monkeypatch, params, expected):
        monkeypatch.setattr(
            api.service,
            "list_activity",
            AsyncMock(
                return_value=api.service.ActivityPage(entries=[], has_more=False)
            ),
        )

        assert api.http.get(_URL, params=params).status_code == expected

    def test_the_filters_reach_the_feed(self, api, monkeypatch):
        listed = AsyncMock(
            return_value=api.service.ActivityPage(entries=[], has_more=True)
        )
        monkeypatch.setattr(api.service, "list_activity", listed)

        response = api.http.get(
            _URL,
            params={
                "since": "2026-09-09T05:00:00+05:00",
                "entity_type": "candidate",
                "entity_id": 31,
                "limit": 10,
                "offset": 20,
            },
        )

        assert response.status_code == 200, response.text
        assert response.json() == {
            "items": [],
            "limit": 10,
            "offset": 20,
            "has_more": True,
            "hidden": [],
        }
        listed.assert_awaited_once_with(
            api.db,
            42,
            visibility=api.service.Visibility(
                tasks=True, tasks_of=None, triage=True, runs=True
            ),
            since=datetime(2026, 9, 9, tzinfo=UTC),
            entity_type="candidate",
            entity_id=31,
            limit=10,
            offset=20,
        )
        # The same instant either way; what arrives is the one in UTC.
        assert listed.await_args.kwargs["since"].tzinfo is UTC

    def test_each_item_offers_what_its_reader_may_do(self, api, monkeypatch):
        """Whatever each action's own rules allow, and ``null`` on anything else."""
        waiting = SimpleNamespace(id=7, feedback=None)
        done = SimpleNamespace(id=9, feedback=SimpleNamespace(value="up"))
        entries = [
            _entry(
                api.service,
                "agent_action",
                7,
                "waiting",
                action=waiting,
                entity_type="driver",
                entity_id=12,
            ),
            _entry(api.service, "agent_action", 9, "done", action=done),
            _entry(
                api.service, "task", 3, "done", status="todo", entity_type="candidate"
            ),
        ]
        monkeypatch.setattr(
            api.service,
            "list_activity",
            AsyncMock(
                return_value=api.service.ActivityPage(entries=entries, has_more=False)
            ),
        )
        affordances = {
            7: {"can_decide": True, "can_undo": False, "can_give_feedback": False},
            9: {"can_decide": False, "can_undo": True, "can_give_feedback": True},
        }
        asked = AsyncMock(side_effect=lambda _db, action, _user: affordances[action.id])
        monkeypatch.setattr(api.endpoint, "action_affordances", asked)

        response = api.http.get(_URL)

        assert response.status_code == 200, response.text
        items = {(item["kind"], item["id"]): item for item in response.json()["items"]}
        offered = {
            key: (
                item["action_id"],
                item["can_decide"],
                item["can_undo"],
                item["can_give_feedback"],
                item["feedback"],
                item["entity"],
            )
            for key, item in items.items()
        }
        assert offered == {
            ("agent_action", 7): (
                7,
                True,
                False,
                False,
                None,
                {"type": "driver", "id": 12},
            ),
            ("agent_action", 9): (9, False, True, True, "up", None),
            # Half an entity is no entity, and a task says nothing either way.
            ("task", 3): (None, None, None, None, None, None),
        }
        assert {call.args[1].id for call in asked.await_args_list} == {7, 9}

    @pytest.mark.parametrize(
        ("granted", "shown", "hidden"),
        [
            (_EVERY_KEY, (True, None, True, True), []),
            (_EVERY_KEY - {"tasks.delete"}, (True, 5, True, True), ["others_tasks"]),
            (_EVERY_KEY - {"tasks.view"}, (False, None, True, True), ["tasks"]),
            (
                _EVERY_KEY - {"autopilot.view"},
                (True, None, False, True),
                ["inbox_triage"],
            ),
            (
                _EVERY_KEY - {"automations.view"},
                (True, None, True, False),
                ["automation_runs"],
            ),
            (
                frozenset(),
                (False, 5, False, False),
                ["tasks", "inbox_triage", "automation_runs"],
            ),
        ],
        ids=["everything", "own-tasks", "no-tasks", "no-triage", "no-runs", "none"],
    )
    def test_nobody_is_shown_what_their_own_routes_hide(
        self, api, monkeypatch, granted, shown, hidden
    ):
        """Without ``tasks.view`` no tasks, and without ``tasks.delete`` only the
        reader's own; without ``autopilot.view`` no triage; without
        ``automations.view`` no runs — asked of the reader on this carrier, for
        the feed and for its count alike, and named in both as ``hidden``."""
        tasks, tasks_of, triage, runs = shown
        asked: list[tuple[int, str]] = []

        async def _has(_db, _user, carrier_id, key):
            asked.append((carrier_id, key))
            return key in granted

        monkeypatch.setattr(api.endpoint, "has_carrier_permission", _has)
        listed = AsyncMock(
            return_value=api.service.ActivityPage(entries=[], has_more=False)
        )
        counted = AsyncMock(return_value=dict.fromkeys(api.service.ActivityState, 0))
        monkeypatch.setattr(api.service, "list_activity", listed)
        monkeypatch.setattr(api.service, "count_activity", counted)

        page = api.http.get(_URL)
        assert page.status_code == 200, page.text
        summary = api.http.get(f"{_URL}/summary", params={"since": "2026-09-09T00:00Z"})
        assert summary.status_code == 200, summary.text
        assert page.json()["hidden"] == summary.json()["hidden"] == hidden

        expected = api.service.Visibility(
            tasks=tasks, tasks_of=tasks_of, triage=triage, runs=runs
        )
        assert listed.await_args.kwargs["visibility"] == expected
        assert counted.await_args.kwargs["visibility"] == expected
        assert set(asked) == {(42, key) for key in _EVERY_KEY}


class TestTheSummaryRoute:
    def test_since_is_required(self, api):
        assert api.http.get(f"{_URL}/summary").status_code == 422

    def test_a_bare_since_is_read_as_utc_and_every_state_is_counted(
        self, api, monkeypatch
    ):
        counts = {state: index for index, state in enumerate(api.service.ActivityState)}
        counted = AsyncMock(return_value=counts)
        monkeypatch.setattr(api.service, "count_activity", counted)

        response = api.http.get(
            f"{_URL}/summary", params={"since": "2026-09-09T00:00:00"}
        )

        assert response.status_code == 200, response.text
        since = datetime(2026, 9, 9, tzinfo=UTC)
        counted.assert_awaited_once_with(
            api.db,
            42,
            visibility=api.service.Visibility(
                tasks=True, tasks_of=None, triage=True, runs=True
            ),
            since=since,
        )
        body = response.json()
        assert datetime.fromisoformat(body.pop("since")) == since
        assert body.pop("hidden") == []
        assert body == {state.value: count for state, count in counts.items()}


@pytest.mark.skipif(
    not hasattr(
        importlib.import_module(_SERVICE) if importlib.util.find_spec(_SERVICE) else (),
        "reader_visibility",
    ),
    reason="the installed fleetmule-core predates reader_visibility",
)
@pytest.mark.parametrize(
    "held",
    [
        frozenset(keys)
        for size in range(len(_EVERY_KEY) + 1)
        for keys in itertools.combinations(sorted(_EVERY_KEY), size)
    ],
)
async def test_the_router_s_own_rule_is_core_s(monkeypatch, held) -> None:
    """Where core has ``reader_visibility`` the router calls it, and the copy it
    keeps for a core without one says the same thing, for every set of
    permissions a reader can hold.

    Skipped on a core that has no such function, which is the window the copy
    exists for; renamed there, this skips and the router keeps answering from
    the copy.
    """
    from fleetmule_core.services.agent_activity_service import reader_visibility

    from src.api.v1.endpoints import agent_activity as endpoint

    # The branch that runs in production, before the fallback is forced below.
    assert endpoint._reader_visibility is reader_visibility

    async def may(key: str) -> bool:
        return key in held

    async def has_permission(_db, _user, _carrier_id, key) -> bool:
        return key in held

    monkeypatch.setattr(endpoint, "has_carrier_permission", has_permission)
    monkeypatch.setattr(endpoint, "_reader_visibility", None)
    reader = SimpleNamespace(id=42)

    assert await endpoint._visibility(None, reader, 7) == await reader_visibility(
        42, may
    )
