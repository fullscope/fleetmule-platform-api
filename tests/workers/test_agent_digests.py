"""The digest's hourly pass and its rewrite into prose.

Who is due and what a digest says are fleetmule-core's, tested there. These
drive the two tasks against a real session: that each digest built is delivered
or queued for its rewrite, that a rewrite that never lands still leaves the
person a digest, that the lock only saves work, and that a rewrite is sent only
when it passes the guard.

The database-backed classes need the digest in the installed core; the guard's
own cases need nothing and run at any pin.
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from celery.exceptions import SoftTimeLimitExceeded
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.user import User
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.workers.tasks import agent_digests
from src.workers.tasks.agent_digests import _INTERACTIVE_PHRASES, _looks_interactive
from tests.conftest import give_carrier_access, requires_agent_digest_core

#: A Monday, 08:00 in Chicago: past the default hour.
NOW = datetime(2026, 9, 14, 13, 0, tzinfo=UTC)
TASKS = "src.workers.tasks.agent_digests"


class _Redis:
    """Enough of an asyncio Redis client for the lock and the publish."""

    def __init__(self, *, lock_free: bool = True) -> None:
        self.lock_free = lock_free
        self.values: dict[str, str] = {}
        self.published: list[tuple[str, str]] = []

    async def set(self, key, value, nx=False, ex=None):
        if nx and (key in self.values or not self.lock_free):
            return None
        self.values[key] = value
        return True

    async def get(self, key):
        return self.values.get(key)

    async def delete(self, key):
        self.values.pop(key, None)

    async def publish(self, channel, body):
        self.published.append((channel, body))


def _wired(
    db: AsyncSession, redis: _Redis | None, *, polish: bool, enabled: bool = True
):
    """The tasks' session, Redis and settings, pointed at the test's."""

    @asynccontextmanager
    async def session():
        yield db

    @asynccontextmanager
    async def session_with_factory():
        # The pass takes one engine and makes a session per delivery from its
        # factory. Here both are the test's own session: the factory hands back
        # the same one rather than opening a second connection to an in-memory
        # database, which would see none of this test's rows.
        @asynccontextmanager
        async def _factory():
            yield db

        yield db, _factory

    @asynccontextmanager
    async def publisher():
        yield redis

    settings = SimpleNamespace(
        AGENT_DIGESTS_ENABLED=enabled,
        DIGEST_LLM_POLISH=polish,
        CRON_AGENT_MODEL="test-model",
    )

    @contextmanager
    def sessions():
        """Both session helpers at once, so callers keep unpacking three.

        The pass takes its engine from ``get_async_db_with_factory`` and the
        polish task still takes ``get_async_db``; a test that patched only the
        first would build a real engine against an empty database.
        """
        with (
            patch(f"{TASKS}.get_async_db", new=session),
            patch(f"{TASKS}.get_async_db_with_factory", new=session_with_factory),
        ):
            yield

    return (
        sessions(),
        patch(f"{TASKS}.worker_publisher", new=publisher),
        patch(f"{TASKS}.get_settings", new=lambda: settings),
    )


async def _owner_with_a_proposal(db: AsyncSession, usdot: str) -> tuple[User, Client]:
    """A carrier owner — a digest by default — with one proposal waiting on them."""
    from fleetmule_core.models.agent_action import (  # noqa: PLC0415
        AgentAction,
        AgentActionStatus,
        AgentActionType,
        AgentRiskTier,
        AgentSourceKind,
        DecisionMode,
    )

    owner = User(email=f"{usdot.lower()}@example.com", first_name="Owner")
    await owner.save(db)
    carrier = Client(
        name="Digest Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    await give_carrier_access(db, owner, carrier)
    await AgentAction(
        client_id=carrier.id,
        action_type=AgentActionType.create_task,
        risk_tier=AgentRiskTier.a,
        status=AgentActionStatus.proposed,
        mode=DecisionMode.queued,
        source_kind=AgentSourceKind.chat,
        decision_reason="capability_requires_approval",
        summary="Order an MVR for Dana Reyes",
        permission_key="tasks.create",
        created_at=NOW - timedelta(hours=1),
    ).save(db)
    return owner, carrier


async def _pending_digest(
    db: AsyncSession,
    owner: User,
    carrier: Client,
    *,
    built: datetime = NOW - timedelta(hours=1),
):
    from fleetmule_core.models.agent_digest import (  # noqa: PLC0415
        AgentDigest,
        AgentDigestStatus,
        DigestFrequency,
    )

    digest = AgentDigest(
        user_id=owner.id,
        client_id=carrier.id,
        digest_date=date(2026, 9, 14),
        frequency=DigestFrequency.daily,
        status=AgentDigestStatus.pending,
        window_start=NOW - timedelta(days=1),
        window_end=NOW - timedelta(hours=1),
        created_at=built,
        sections=[
            {
                "key": "needs_you",
                "title": "Waiting on you",
                "total": 1,
                "url": f"/molly/approvals?carrier={carrier.id}",
                "items": [{"text": "Order an MVR", "url": "/molly/approvals"}],
            }
        ],
    )
    await digest.save(db)
    return digest


async def _sent(db: AsyncSession) -> list:
    from fleetmule_core.models.notification import UserNotification  # noqa: PLC0415

    return list(
        (
            await db.exec(
                select(UserNotification).where(
                    UserNotification.entity_type == "agent_digest"
                )
            )
        ).all()
    )


@requires_agent_digest_core
class TestThePass:
    @pytest.mark.asyncio
    async def test_each_digest_it_builds_is_delivered_and_its_reader_told(
        self, db: AsyncSession
    ) -> None:
        owner, carrier = await _owner_with_a_proposal(db, "DIGESTPASS1")
        redis = _Redis()
        session, publisher, settings = _wired(db, redis, polish=False)

        with session, publisher, settings:
            summary = await agent_digests._send_agent_digests_async(now=NOW)

        [note] = await _sent(db)
        assert (summary["built"], summary["delivered"], summary["enqueued"]) == (
            1,
            1,
            0,
        )
        assert note.user_id == owner.id
        assert "Order an MVR for Dana Reyes" in note.message
        [(channel, body)] = redis.published
        assert channel == "agent.digest.ready"
        assert f'"user_id": {owner.id}' in body
        assert f'"carrier_id": {carrier.id}' in body
        assert redis.values == {}, "the pass left its lock behind"

    @pytest.mark.asyncio
    async def test_every_delivery_in_a_pass_shares_the_passs_engine(
        self, db: AsyncSession
    ) -> None:
        """One engine for the pass, one session per delivery.

        ``get_async_db`` builds and disposes an engine per call under
        ``NullPool``, and a pass can deliver up to ``MAX_BUILDS_PER_PASS``
        built digests plus as many stale ones — a TCP and TLS handshake each.
        The isolation ``_deliver`` wants is a session of its own, which the
        factory still gives it.
        """
        await _owner_with_a_proposal(db, "DIGESTENGINE1")
        session, publisher, settings = _wired(db, _Redis(), polish=False)

        factories: list[object] = []
        real_deliver = agent_digests._deliver

        async def spy(digest_id, **kwargs):
            factories.append(kwargs.get("session_factory"))
            return await real_deliver(digest_id, **kwargs)

        with (
            session,
            publisher,
            settings,
            patch.object(agent_digests, "_deliver", new=spy),
        ):
            summary = await agent_digests._send_agent_digests_async(now=NOW)

        assert summary["delivered"] == 1
        assert factories and all(f is not None for f in factories), (
            "a delivery inside the pass opened an engine of its own"
        )

    @pytest.mark.asyncio
    async def test_the_rewrite_task_still_opens_its_own_session(
        self, db: AsyncSession
    ) -> None:
        """The other half of the contract: the polish task is its own task with
        no pass around it, so it has no factory to borrow and must not be
        handed one."""
        owner, carrier = await _owner_with_a_proposal(db, "DIGESTENGINE2")
        digest = await _pending_digest(db, owner, carrier)
        session, publisher, settings = _wired(db, _Redis(), polish=True)

        seen: list[object] = []
        real_deliver = agent_digests._deliver

        async def spy(digest_id, **kwargs):
            seen.append(kwargs.get("session_factory"))
            return await real_deliver(digest_id, **kwargs)

        with (
            session,
            publisher,
            settings,
            patch.object(agent_digests, "_deliver", new=spy),
        ):
            await agent_digests._polish_agent_digest_async(digest.id, now=NOW)

        assert seen == [None]

    @pytest.mark.asyncio
    async def test_with_the_rewrite_on_each_digest_is_queued_for_it_instead(
        self, db: AsyncSession
    ) -> None:
        await _owner_with_a_proposal(db, "DIGESTPASS2")
        session, publisher, settings = _wired(db, _Redis(), polish=True)

        with (
            session,
            publisher,
            settings,
            patch.object(agent_digests.app, "send_task") as send_task,
        ):
            summary = await agent_digests._send_agent_digests_async(now=NOW)

        # The same Celery app queues the notification emails, so count only
        # the rewrites.
        rewrites = [
            call
            for call in send_task.call_args_list
            if call.args == (agent_digests.POLISH_TASK,)
        ]
        assert len(rewrites) == 1
        assert (summary["enqueued"], summary["delivered"]) == (1, 0)
        assert await _sent(db) == []

    @pytest.mark.asyncio
    async def test_a_digest_its_rewrite_never_reached_goes_out_as_its_list(
        self, db: AsyncSession
    ) -> None:
        owner, carrier = await _owner_with_a_proposal(db, "DIGESTPASS3")
        digest = await _pending_digest(db, owner, carrier)
        session, publisher, settings = _wired(db, _Redis(), polish=True)

        with (
            session,
            publisher,
            settings,
            patch.object(agent_digests.app, "send_task") as send_task,
        ):
            summary = await agent_digests._send_agent_digests_async(now=NOW)

        [note] = await _sent(db)
        assert note.entity_id == digest.id
        assert note.message == "Waiting on you (1):\n• Order an MVR"
        assert (summary["stale"], summary["delivered"]) == (1, 1)
        assert not [
            call
            for call in send_task.call_args_list
            if call.args == (agent_digests.POLISH_TASK,)
        ]

    @pytest.mark.asyncio
    async def test_switched_off_nothing_is_built_or_sent(
        self, db: AsyncSession
    ) -> None:
        from fleetmule_core.models.agent_digest import AgentDigest  # noqa: PLC0415

        await _owner_with_a_proposal(db, "DIGESTPASS6")
        redis = _Redis()
        session, publisher, settings = _wired(db, redis, polish=False, enabled=False)

        with session, publisher, settings:
            summary = await agent_digests._send_agent_digests_async(now=NOW)

        assert summary == {"disabled": True}
        assert (await db.exec(select(AgentDigest))).all() == []
        assert await _sent(db) == []
        assert redis.values == {} and redis.published == []

    @pytest.mark.asyncio
    async def test_a_pass_already_running_is_left_alone(self, db: AsyncSession) -> None:
        await _owner_with_a_proposal(db, "DIGESTPASS4")
        session, publisher, settings = _wired(db, _Redis(lock_free=False), polish=False)

        with session, publisher, settings:
            summary = await agent_digests._send_agent_digests_async(now=NOW)

        assert summary == {"skipped": True}
        assert await _sent(db) == []

    @pytest.mark.asyncio
    async def test_without_redis_the_pass_runs_all_the_same(
        self, db: AsyncSession
    ) -> None:
        await _owner_with_a_proposal(db, "DIGESTPASS5")
        session, publisher, settings = _wired(db, None, polish=False)

        with session, publisher, settings:
            summary = await agent_digests._send_agent_digests_async(now=NOW)

        assert summary["delivered"] == 1
        assert len(await _sent(db)) == 1

    @pytest.mark.asyncio
    async def test_the_lock_is_released_only_while_it_is_still_this_pass_s(
        self,
    ) -> None:
        redis = _Redis()
        redis.values[agent_digests._LOCK_KEY] = "a-later-pass"

        await agent_digests._release(redis, "this-pass")

        assert redis.values == {agent_digests._LOCK_KEY: "a-later-pass"}


@requires_agent_digest_core
class TestTheRewrite:
    LIST = "Waiting on you (1):\n• Order an MVR"

    async def _run(
        self,
        db: AsyncSession,
        *,
        rewrite: AsyncMock,
        allowed: bool = True,
        built: datetime = NOW - timedelta(minutes=5),
    ):
        from fleetmule_core.models.usage_record import UsageRecord  # noqa: PLC0415

        owner, carrier = await _owner_with_a_proposal(db, "DIGESTPOLISH1")
        digest = await _pending_digest(db, owner, carrier, built=built)
        session, publisher, settings = _wired(db, _Redis(), polish=True)
        with (
            session,
            publisher,
            settings,
            patch(f"{TASKS}._rewrite", new=rewrite),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new=AsyncMock(return_value=(allowed, 0, 100)),
            ),
        ):
            await agent_digests._polish_agent_digest_async(digest.id, now=NOW)
        usage = list(
            (
                await db.exec(
                    select(UsageRecord).where(UsageRecord.source == "agent_digest")
                )
            ).all()
        )
        return await _sent(db), usage

    @pytest.mark.asyncio
    async def test_a_usable_rewrite_is_what_the_person_receives(
        self, db: AsyncSession
    ) -> None:
        text = "Molly is waiting on you to approve an MVR order for one candidate."

        [note], [usage] = await self._run(
            db, rewrite=AsyncMock(return_value=(text, 120, 30))
        )

        assert note.message == text
        assert (usage.input_tokens, usage.output_tokens) == (120, 30)
        assert usage.metadata_["rewrite_used"] is True

    @pytest.mark.asyncio
    async def test_a_rewrite_the_guard_refuses_sends_the_list_and_still_bills(
        self, db: AsyncSession
    ) -> None:
        question = "One MVR order is awaiting approval. Want me to approve it for you?"

        [note], [usage] = await self._run(
            db, rewrite=AsyncMock(return_value=(question, 120, 30))
        )

        assert note.message == self.LIST
        assert usage.metadata_["rewrite_used"] is False

    @pytest.mark.asyncio
    async def test_a_failed_model_call_sends_the_list(self, db: AsyncSession) -> None:
        [note], usage = await self._run(
            db, rewrite=AsyncMock(side_effect=RuntimeError("model unavailable"))
        )

        assert note.message == self.LIST
        assert usage == []

    @pytest.mark.asyncio
    async def test_a_carrier_out_of_credit_gets_the_list_and_no_model_call(
        self, db: AsyncSession
    ) -> None:
        rewrite = AsyncMock(return_value=("unused", 1, 1))

        [note], usage = await self._run(db, rewrite=rewrite, allowed=False)

        assert note.message == self.LIST
        assert usage == []
        rewrite.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_digest_too_near_its_grace_period_is_sent_unrewritten(
        self, db: AsyncSession
    ) -> None:
        """A rewrite started this late could land after the fallback sent the
        list, and be paid for with nobody reading it."""
        rewrite = AsyncMock(return_value=("unused", 1, 1))
        late = NOW - agent_digests.POLISH_GRACE + timedelta(minutes=1)

        [note], usage = await self._run(db, rewrite=rewrite, built=late)

        assert note.message == self.LIST
        assert usage == []
        rewrite.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_rewrite_the_fallback_beat_is_billed_as_unused(
        self, db: AsyncSession
    ) -> None:
        from fleetmule_core.models.agent_digest import (  # noqa: PLC0415
            AgentDigest,
            AgentDigestStatus,
        )

        async def sent_meanwhile(_text: str, **_: object) -> tuple[str, int, int]:
            digest = (await db.exec(select(AgentDigest))).one()
            digest.status = AgentDigestStatus.sent
            db.add(digest)
            await db.commit()
            return "Molly is waiting on you for one approval.", 120, 30

        notes, [usage] = await self._run(
            db, rewrite=AsyncMock(side_effect=sent_meanwhile)
        )

        assert notes == []
        assert usage.metadata_["rewrite_used"] is False


class TestWhatARewriteMayNotSay:
    ORIGINAL = "Waiting on you (2):\n• Order an MVR\n• Send the agreement"

    def test_a_plain_report_is_usable(self) -> None:
        assert agent_digests._usable_rewrite(
            "Molly is waiting on you for two approvals: an MVR order and an agreement.",
            self.ORIGINAL,
        )

    def test_a_question_is_refused_even_where_the_scheduled_run_guard_excuses_it(
        self,
    ) -> None:
        text = "Two requests are awaiting approval. Want me to approve them for you?"

        # The guard lets a report about approvals end in a question; a digest may not.
        assert _looks_interactive(text) is False
        assert agent_digests._usable_rewrite(text, self.ORIGINAL) is False

    @pytest.mark.parametrize(
        "text",
        [
            "[SUB_AGENT_NO_CLIENT] Molly could not tell which company this is for.",
            "[error: model overloaded] Molly could not summarise this morning.",
            "[ERROR: model overloaded] Molly could not summarise the digest this morning.",
            "Done.",
            "Molly did a great many things. " * 40,
        ],
    )
    def test_a_failure_marker_a_scrap_or_an_essay_is_refused(self, text: str) -> None:
        assert agent_digests._usable_rewrite(text, self.ORIGINAL) is False

    @staticmethod
    def _beside_approvals(phrase: str) -> str:
        return f"Two requests are awaiting approval. Molly added: {phrase} more."

    @pytest.mark.parametrize("phrase", sorted(_INTERACTIVE_PHRASES))
    def test_a_reply_seeking_phrase_is_refused_beside_a_report_of_approvals(
        self, phrase: str
    ) -> None:
        text = self._beside_approvals(phrase)

        assert agent_digests._usable_rewrite(text, self.ORIGINAL) is False

    def test_the_scheduled_run_guard_alone_lets_some_of_them_through(self) -> None:
        """Why the phrases are checked again: past a report of approvals, the
        guard the scheduled runs share reads no further."""
        excused = [
            phrase
            for phrase in _INTERACTIVE_PHRASES
            if not _looks_interactive(self._beside_approvals(phrase))
        ]

        assert excused


@pytest.mark.asyncio
async def test_switched_off_the_pass_does_not_reach_for_core() -> None:
    """A run queued at a core pin without the digest answers that it is off
    rather than raising: a ``None`` in ``sys.modules`` fails the import here
    the way a core that never shipped the package would."""
    session, publisher, settings = _wired(None, _Redis(), polish=False, enabled=False)
    original = sys.modules.get("fleetmule_core.services.agent_digest")
    sys.modules["fleetmule_core.services.agent_digest"] = None
    try:
        with session, publisher, settings:
            summary = await agent_digests._send_agent_digests_async(now=NOW)
    finally:
        if original is None:
            sys.modules.pop("fleetmule_core.services.agent_digest", None)
        else:
            sys.modules["fleetmule_core.services.agent_digest"] = original

    assert summary == {"disabled": True}


def test_digests_and_their_rewrite_are_off_unless_the_deploy_turns_them_on() -> None:
    from src.settings.chat import ChatSettings  # noqa: PLC0415

    assert ChatSettings.model_fields["AGENT_DIGESTS_ENABLED"].default is False
    assert ChatSettings.model_fields["DIGEST_LLM_POLISH"].default is False


class TestTheTimeLimitIsLetThrough:
    """Celery's soft limit, where it arrives as an exception, stops the task
    rather than being logged as one step's failure; anything else is logged."""

    def test_queueing_a_rewrite(self) -> None:
        with (
            patch.object(
                agent_digests.app, "send_task", side_effect=SoftTimeLimitExceeded()
            ),
            pytest.raises(SoftTimeLimitExceeded),
        ):
            agent_digests._enqueue_polish(1)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("step", ["claim", "release"])
    async def test_taking_or_releasing_the_lock(self, step: str) -> None:
        redis = _Redis()
        redis.set = AsyncMock(side_effect=SoftTimeLimitExceeded())
        redis.get = AsyncMock(side_effect=SoftTimeLimitExceeded())

        with pytest.raises(SoftTimeLimitExceeded):
            if step == "claim":
                await agent_digests._claim(redis)
            else:
                await agent_digests._release(redis, "token")

    @pytest.mark.asyncio
    async def test_any_other_lock_failure_runs_the_pass_anyway(self) -> None:
        redis = _Redis()
        redis.set = AsyncMock(side_effect=ConnectionError("redis is down"))

        assert await agent_digests._claim(redis) is not None


def test_no_digest_is_rewritten_before_its_grace_outlasts_the_rewrite() -> None:
    """The fallback must never race a rewrite that is still running, and the
    rewrite's own check of how late it is must read the task's real limit."""
    limit = agent_digests.polish_agent_digest.time_limit

    assert limit == agent_digests._REWRITE_TIME_LIMIT
    assert agent_digests.POLISH_GRACE > timedelta(seconds=limit)


def test_the_polish_task_is_the_one_the_pass_queues() -> None:
    assert agent_digests.polish_agent_digest.name == agent_digests.POLISH_TASK


class TestRewriteOutcomes:
    """The polish call answers with the same structured outcomes as every run."""

    async def _rewrite(self, tool: str, args: dict):
        from pydantic_ai.messages import ModelResponse, ToolCallPart
        from pydantic_ai.models.function import FunctionModel

        model = FunctionModel(
            lambda messages, info: ModelResponse(parts=[ToolCallPart(tool, args)])
        )
        with (
            patch("src.workers.agent_support.ensure_worker_agents_configured"),
            patch("fleetmule_agents.build_model", return_value=model),
            patch(
                "fleetmule_agents.core.model_factory.aclose_model",
                new_callable=AsyncMock,
            ),
        ):
            return await agent_digests._rewrite("Two approvals are waiting.")

    async def test_a_done_is_the_rewrite(self) -> None:
        text = "Molly closed two tasks today and one approval is waiting."
        out, *_ = await self._rewrite("final_result_finish_done", {"report": text})

        assert out == text

    async def test_a_needs_human_is_no_rewrite_so_the_list_goes_out(self) -> None:
        out, *_ = await self._rewrite(
            "final_result_finish_needs_human",
            {"question": "Which tone?", "why": "Not stated."},
        )

        assert out == ""
        assert not agent_digests._usable_rewrite(out, "Two approvals are waiting.")
