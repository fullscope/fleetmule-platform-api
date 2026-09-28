"""What every unattended Molly run needs, whoever started it.

Two callers: ``agent_runner`` on a schedule and ``event_agent_runner`` on a
domain event. They differ on *when* a run happens and on nothing else that
matters, so the answers to "may this run", "whose access does it use" and
"is this output worth recording" live here and are tested here.

The output guard is the one that goes missing. A headless run has nobody to
answer a question, so an output ending in "Would you like me to?" is not a
short report — it is no report, and on the scheduled path it is delivered to a
customer's Telegram as though it were one. The event path shipped without it
until this module took it over.

asyncio_mode = "auto" — bare ``async def test_*`` needs no decorator.
"""

from __future__ import annotations

import contextlib
import itertools
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.scheduled_task import (
    ScheduledTask,
    ScheduledTaskStatus,
    ScheduledTaskType,
)
from fleetmule_core.models.user import User, UserRole
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.workers.headless_run import (
    HeadlessOutputError,
    HeadlessPreflightError,
    _looks_interactive,
    build_headless_deps,
    preflight_headless_run,
    resolve_system_run_identity,
    run_headless_orchestrator,
)
from tests.conftest import requires_event_agents

_seq = itertools.count(55_000_001)

#: Long enough to clear ``_MIN_REPORT_LENGTH`` and free of anything the guard
#: reads as a question.
GOOD_REPORT = (
    "Two drivers are missing a current medical card. Both were notified today "
    "and a renewal task is open for each."
)


async def _carrier(db: AsyncSession) -> Carrier:
    carrier = Carrier(
        name="Headless LLC",
        usdot_number=str(next(_seq)),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _user(db: AsyncSession, *, active: bool = True) -> User:
    user = User(
        email=f"h{next(_seq)}@example.com",
        hashed_password="x",
        first_name="Hal",
        last_name="Headless",
        role=UserRole.manager,
        is_active=active,
    )
    await user.save(db)
    return user


async def _member(db: AsyncSession, carrier: Carrier, user: User, role="carrier_owner"):
    row = (
        await db.exec(select(CarrierRole).where(col(CarrierRole.name) == role))
    ).first()
    if row is None:
        row = CarrierRole(name=role, description=role)
        await row.save(db)
    await UserCarrierRole(
        user_id=user.id, carrier_id=carrier.id, carrier_role_id=row.id
    ).save(db)


async def _task(
    db: AsyncSession, carrier: Carrier, *, created_by=None
) -> ScheduledTask:
    task = ScheduledTask(
        client_id=carrier.id,
        name="t",
        task_type=ScheduledTaskType.event_agent,
        status=ScheduledTaskStatus.active,
        created_by=created_by,
        config={},
    )
    await task.save(db)
    return task


class TestTheOutputGuard:
    """A finished report, or a failure — never a question recorded as an answer."""

    def test_an_empty_output_is_not_a_report(self):
        assert _looks_interactive("") is True

    def test_a_question_is_not_a_report(self):
        assert _looks_interactive(GOOD_REPORT[:-1] + "?") is True

    def test_soliciting_a_reply_is_not_a_report(self):
        assert _looks_interactive(GOOD_REPORT + " Let me know if you want more.")

    def test_a_delegation_sentinel_is_not_a_report(self):
        assert _looks_interactive("[SUB_AGENT_UNAVAILABLE] " + GOOD_REPORT) is True

    def test_a_real_report_passes(self):
        assert _looks_interactive(GOOD_REPORT) is False


@contextlib.contextmanager
def _fake_agents(outputs, *, tokens=(3, 5)):
    """Stand in for the agent layer so a run returns *outputs*, turn by turn.

    Yields the list of calls made, so a test can assert how many turns were
    spent and what the second one was asked.
    """
    calls: list[dict] = []

    class _Result:
        def __init__(self, output):
            self.output = output

        def all_messages(self):
            return []

        def usage(self):
            usage = MagicMock()
            usage.input_tokens, usage.output_tokens = tokens
            return usage

    async def _run(prompt, **kwargs):
        calls.append({"prompt": prompt, **kwargs})
        return _Result(outputs[len(calls) - 1])

    agent = MagicMock()
    agent.run = _run

    with (
        patch.multiple(
            "fleetmule_agents.orchestrator",
            build_orchestrator=MagicMock(return_value=(agent, [])),
        ),
        # Reads the agents config, which a worker configures at startup and a
        # unit test has not.
        patch.multiple(
            "fleetmule_agents.core.limits",
            default_usage_limits=MagicMock(return_value=None),
        ),
        patch.multiple(
            "fleetmule_agents.core.turn_note",
            build_turn_note=MagicMock(return_value={"note": "n"}),
            current_trace_id=MagicMock(return_value="trace-abc"),
            molly_turn_span=MagicMock(
                side_effect=lambda *a, **k: contextlib.nullcontext()
            ),
        ),
    ):
        yield calls


async def _run_headless(outputs, **overrides):
    with _fake_agents(outputs) as calls:
        result = await run_headless_orchestrator(
            prompt="Report please.",
            system_prompt_prefix="PREFIX",
            deps=object(),
            model=object(),
            span_name="test",
            client_id=1,
            **overrides,
        )
    return calls, result


class TestRunningTheOrchestrator:
    async def test_a_good_report_is_returned_with_its_usage(self):
        calls, result = await _run_headless([GOOD_REPORT])

        assert len(calls) == 1, "a usable answer must not cost a second turn"
        assert result.output == GOOD_REPORT
        assert (result.input_tokens, result.output_tokens) == (3, 5)
        assert result.trace_id == "trace-abc"
        assert result.turn_note == {"note": "n"}

    async def test_an_interactive_answer_buys_exactly_one_more_turn(self):
        calls, result = await _run_headless(["Would you like a report?", GOOD_REPORT])

        assert len(calls) == 2
        assert "nobody can reply" in calls[1]["prompt"]
        assert result.output == GOOD_REPORT
        # Both turns happened, so both are charged.
        assert (result.input_tokens, result.output_tokens) == (6, 10)

    async def test_a_second_interactive_answer_fails_the_run(self):
        """One corrective turn, not a conversation: a model already told there
        is nobody to talk to will not be talked round by a third attempt."""
        with (
            _fake_agents(["Shall I?", "Do you want that?"]) as calls,
            pytest.raises(HeadlessOutputError) as exc,
        ):
            await run_headless_orchestrator(
                prompt="Report please.",
                system_prompt_prefix="PREFIX",
                deps=object(),
                model=object(),
                span_name="test",
                client_id=1,
            )

        assert len(calls) == 2, "must not keep asking"
        assert "asked a question instead" in str(exc.value)

    async def test_an_output_failure_is_not_a_preflight_failure(self):
        """They read the same to a caller that catches the base class, and mean
        opposite things: one spent two model calls, the other spent nothing."""
        assert not issubclass(HeadlessOutputError, HeadlessPreflightError)
        assert not issubclass(HeadlessPreflightError, HeadlessOutputError)

    async def test_the_trace_survives_a_run_that_raised(self):
        """The run that most needs a correlation is the one with no return
        value — a usage row written without it cannot be tied to the turn."""
        telemetry: dict = {}
        with (
            _fake_agents(["Shall I?", "Do you want that?"]),
            pytest.raises(HeadlessOutputError),
        ):
            await run_headless_orchestrator(
                prompt="Report please.",
                system_prompt_prefix="PREFIX",
                deps=object(),
                model=object(),
                span_name="test",
                client_id=1,
                telemetry=telemetry,
            )

        assert telemetry["trace_id"] == "trace-abc"
        assert telemetry["turn_note"] == {"note": "n"}


class TestPreflight:
    async def test_no_identity_is_refused(self, db: AsyncSession):
        carrier = await _carrier(db)
        with pytest.raises(HeadlessPreflightError, match="nobody to run as"):
            await preflight_headless_run(
                db, client_id=carrier.id, user=None, charge_credits=False
            )

    async def test_a_deactivated_identity_is_refused(self, db: AsyncSession):
        carrier = await _carrier(db)
        user = await _user(db, active=False)
        await _member(db, carrier, user)
        with pytest.raises(HeadlessPreflightError, match="deactivated"):
            await preflight_headless_run(
                db, client_id=carrier.id, user=user, charge_credits=False
            )

    async def test_an_identity_without_membership_is_refused(self, db: AsyncSession):
        """No admin bypass: access is the ``user_carrier_roles`` row or nothing."""
        carrier = await _carrier(db)
        user = await _user(db)
        with pytest.raises(HeadlessPreflightError, match="no longer has access"):
            await preflight_headless_run(
                db, client_id=carrier.id, user=user, charge_credits=False
            )

    async def test_a_member_may_run(self, db: AsyncSession):
        carrier = await _carrier(db)
        user = await _user(db)
        await _member(db, carrier, user)
        assert (
            await preflight_headless_run(
                db, client_id=carrier.id, user=user, charge_credits=False
            )
        ).id == user.id

    async def test_a_spent_allowance_refuses_the_model_path(self, db: AsyncSession):
        carrier = await _carrier(db)
        user = await _user(db)
        await _member(db, carrier, user)

        with patch(
            "fleetmule_core.services.usage.usage_service.check_credit_limit",
            new=AsyncMock(return_value=(False, 100, 100)),
        ):
            with pytest.raises(HeadlessPreflightError, match="credit limit"):
                await preflight_headless_run(
                    db, client_id=carrier.id, user=user, charge_credits=True
                )

    async def test_a_spent_allowance_does_not_stop_the_deterministic_path(
        self, db: AsyncSession
    ):
        """The exempt side of the guard, and the reason the parameter exists.

        Charging a handler that makes no model call would spend the allowance
        on arithmetic — and stop the platform noticing things the moment it ran
        out, which is when somebody most needs it to.
        """
        carrier = await _carrier(db)
        user = await _user(db)
        await _member(db, carrier, user)

        check = AsyncMock(return_value=(False, 100, 100))
        with patch(
            "fleetmule_core.services.usage.usage_service.check_credit_limit", new=check
        ):
            got = await preflight_headless_run(
                db, client_id=carrier.id, user=user, charge_credits=False
            )

        assert got.id == user.id
        check.assert_not_awaited()


@requires_event_agents
class TestRunIdentity:
    async def test_an_author_runs_as_themselves(self, db: AsyncSession):
        carrier = await _carrier(db)
        user = await _user(db)
        task = await _task(db, carrier, created_by=user.id)
        assert (await resolve_system_run_identity(db, task)).id == user.id

    async def test_an_authorless_trigger_stands_in_as_an_active_owner(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        owner = await _user(db)
        await _member(db, carrier, owner)
        task = await _task(db, carrier)
        assert (await resolve_system_run_identity(db, task)).id == owner.id

    async def test_a_deactivated_owner_is_not_stood_in_as(self, db: AsyncSession):
        carrier = await _carrier(db)
        gone = await _user(db, active=False)
        await _member(db, carrier, gone)
        task = await _task(db, carrier)
        assert await resolve_system_run_identity(db, task) is None

    async def test_a_non_owner_member_is_not_stood_in_as(self, db: AsyncSession):
        """The stand-in is deliberately narrow — picking the widest available
        role would make it an escalation."""
        carrier = await _carrier(db)
        viewer = await _user(db)
        await _member(db, carrier, viewer, role="viewer")
        task = await _task(db, carrier)
        assert await resolve_system_run_identity(db, task) is None

    async def test_another_carriers_owner_is_not_stood_in_as(self, db: AsyncSession):
        carrier = await _carrier(db)
        other = await _carrier(db)
        outsider = await _user(db)
        await _member(db, other, outsider)
        task = await _task(db, carrier)
        assert await resolve_system_run_identity(db, task) is None

    async def test_the_same_carrier_resolves_to_the_same_person_every_run(
        self, db: AsyncSession
    ):
        """An identity that moves between runs makes an audit trail unreadable."""
        carrier = await _carrier(db)
        first = await _user(db)
        second = await _user(db)
        await _member(db, carrier, second)
        await _member(db, carrier, first)
        task = await _task(db, carrier)

        picked = {(await resolve_system_run_identity(db, task)).id for _ in range(3)}
        assert picked == {min(first.id, second.id)}


class TestHeadlessDeps:
    def test_a_headless_run_is_marked_unattended(self):
        """Tools that need a person's yes read this to refuse instead of
        taking the model's word; a caller's own metadata cannot turn it off."""
        settings = MagicMock()
        settings.BOT_API_KEY.get_secret_value.return_value = "bot-key"
        with patch("src.settings.get_settings", return_value=settings):
            deps = build_headless_deps(
                user=MagicMock(id=1, role=None),
                client_id=5,
                db=MagicMock(),
                surface_name="cron_agent",
                metadata={"run_id": 3, "unattended": False},
            )

        assert deps.metadata["unattended"] is True
        assert deps.metadata["surface"] == "cron_agent"
        assert deps.metadata["run_id"] == 3

    def test_fleetmule_agents_reads_it_as_unattended(self):
        """The key is a contract with fleetmule-agents, which reads it; checked
        against the installed release once it carries the reader. Keyed on the
        reader rather than a version: fleetmule-agents' patch releases come
        from automated manifest syncs, so no version number marks its arrival.
        """
        deps_module = pytest.importorskip("fleetmule_agents.core.deps")
        reader = getattr(deps_module, "run_is_unattended", None)
        if reader is None:
            pytest.skip("the pinned fleetmule-agents predates the unattended key")
        settings = MagicMock()
        settings.BOT_API_KEY.get_secret_value.return_value = "bot-key"
        with patch("src.settings.get_settings", return_value=settings):
            deps = build_headless_deps(
                user=MagicMock(id=1, role=None),
                client_id=5,
                db=MagicMock(),
                surface_name="cron_agent",
                metadata={},
            )

        assert reader(deps) is True
