"""Integration tests for the unified conversation-analysis pipeline.

Covers the DB-backed service: task persistence + dedup + retry-safety + usage,
the driver-linked summary-activity write and its significance gating, deriving
the carrier from the linked driver when the conversation has none, and
attachment ingest. The single, tool-free LLM call is mocked — we feed a canned
``ConversationAnalysisOutput``.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.carrier_memory import (
    CarrierMemory,
    CarrierMemoryCategory,
    CarrierMemorySource,
)
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.notification import UserNotification
from fleetmule_core.models.task import Task, TaskCreatedSource, TaskStatus
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.models.usage_record import UsageRecord
from fleetmule_core.services import carrier_memory_service
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.conversation import analysis as analysis_mod
from src.services.unifiedchat_service.conversation import analysis_service as svc_mod
from src.services.unifiedchat_service.conversation.analysis import (
    ConversationAnalysisOutput,
    ConversationSummaryOutput,
    ProposedMemoryOp,
    ProposedSubtask,
    ProposedTask,
    analyse_conversation,
)
from src.services.unifiedchat_service.conversation.analysis_service import (
    CONVERSATION_SUMMARY_ACTIVITY_TYPE,
    MAX_MEMORY_OPS,
    ConversationAnalysisService,
)

pytestmark = pytest.mark.asyncio

CARRIER_ID = 1
SUMMARY_USAGE_CATEGORY = "uc_conversation_analysis"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_driver(db: AsyncSession, *, client_id: int = CARRIER_ID) -> Driver:
    return await Driver(
        client_id=client_id,
        first_name="Jane",
        last_name="Doe",
        status=DriverStatus.active,
    ).save(db)


async def _make_conversation_with_message(
    db: AsyncSession,
    *,
    carrier_id: int | None = CARRIER_ID,
    driver_id: int | None = None,
    content: str = "Please upload your CDL front and back.",
    content_attributes: dict | None = None,
) -> tuple[UcConversation, UcMessage]:
    inbox = UcInbox(carrier_id=carrier_id, name="Inbox", email="i@test.com")
    await inbox.save(db)
    contact = UcContact(
        carrier_id=carrier_id, name="Andrew", email="a@test.com", driver_id=driver_id
    )
    await contact.save(db)
    result = await db.exec(select(UcConversation))
    display_id = max((c.display_id for c in result.all()), default=0) + 1
    conv = UcConversation(
        inbox_id=inbox.id,
        contact_id=contact.id,
        carrier_id=carrier_id,
        status="open",
        display_id=display_id,
    )
    await conv.save(db)
    msg = UcMessage(
        conversation_id=conv.id,
        inbox_id=inbox.id,
        carrier_id=carrier_id,
        content=content,
        channel_type="telegram",
        message_type="incoming",
        content_attributes=content_attributes or {},
    )
    await msg.save(db)
    return conv, msg


def _output(
    task: ProposedTask | None = None,
    *,
    is_significant: bool = False,
    summary: str | None = None,
    topics: list[str] | None = None,
    resolved_dedup_keys: list[str] | None = None,
    memory_ops: list[ProposedMemoryOp] | None = None,
) -> ConversationAnalysisOutput:
    return ConversationAnalysisOutput(
        is_significant=is_significant,
        summary=summary,
        topics=topics or [],
        task=task,
        resolved_dedup_keys=resolved_dedup_keys or [],
        memory_ops=memory_ops or [],
        reasoning="test",
    )


def _usage() -> dict:
    return {"input_tokens": 100, "output_tokens": 20, "model_spec": "gemini-2.5-flash"}


def _make_service(db: AsyncSession) -> tuple[ConversationAnalysisService, MagicMock]:
    dispatcher = AsyncMock()
    dispatcher.dispatch = AsyncMock()
    return ConversationAnalysisService(db=db, dispatcher=dispatcher), dispatcher


def _patch_agent(output: ConversationAnalysisOutput):
    return patch.object(
        svc_mod,
        "analyse_conversation",
        new=AsyncMock(return_value=(output, _usage())),
    )


# ---------------------------------------------------------------------------
# Carrier knowledge (Molly-Carrier memory) half
# ---------------------------------------------------------------------------


class TestCarrierMemoryCapture:
    async def test_create_memory_op_persists_ai_fact(self, db: AsyncSession):
        conv, msg = await _make_conversation_with_message(db)
        service, dispatcher = _make_service(db)

        op = ProposedMemoryOp(
            action="create",
            memory_key="drug-scheduling-vendor",
            content="Uses Medstop for drug scheduling",
            category=CarrierMemoryCategory.operations,
        )
        with _patch_agent(_output(memory_ops=[op])):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        rows = (
            await db.exec(
                select(CarrierMemory).where(CarrierMemory.client_id == CARRIER_ID)
            )
        ).all()
        assert len(rows) == 1
        m = rows[0]
        assert m.content == "Uses Medstop for drug scheduling"
        assert m.memory_key == "drug-scheduling-vendor"
        assert m.category == CarrierMemoryCategory.operations
        assert m.source == CarrierMemorySource.ai_agent
        assert m.source_conversation_id == conv.id

        dispatcher.dispatch.assert_awaited_once()
        _evt, payload = dispatcher.dispatch.await_args.args
        assert payload["memories_changed"] == 1

    async def test_update_memory_op_overwrites_and_feeds_prompt(self, db: AsyncSession):
        conv, msg = await _make_conversation_with_message(db)
        # Pre-seed an existing fact for this carrier.
        await carrier_memory_service.upsert_carrier_memory_by_key(
            db,
            CARRIER_ID,
            "mvr-provider",
            "Uses MVRCheck for MVRs",
            CarrierMemoryCategory.operations,
        )
        service, _ = _make_service(db)

        op = ProposedMemoryOp(
            action="update",
            memory_key="mvr-provider",
            content="Moved MVR provider to Supervision",
            category=CarrierMemoryCategory.operations,
        )
        agent_mock = AsyncMock(return_value=(_output(memory_ops=[op]), _usage()))
        with patch.object(svc_mod, "analyse_conversation", new=agent_mock):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        # The existing fact is fed into the prompt so the model can target it by key.
        assert (
            "mvr-provider" in agent_mock.await_args.kwargs["carrier_memories_summary"]
        )

        rows = (
            await db.exec(
                select(CarrierMemory).where(
                    CarrierMemory.client_id == CARRIER_ID,
                    CarrierMemory.memory_key == "mvr-provider",
                )
            )
        ).all()
        assert len(rows) == 1  # updated in place, not duplicated
        assert rows[0].content == "Moved MVR provider to Supervision"

    async def test_delete_memory_op_removes_fact(self, db: AsyncSession):
        conv, msg = await _make_conversation_with_message(db)
        await carrier_memory_service.upsert_carrier_memory_by_key(
            db, CARRIER_ID, "status", "Active carrier"
        )
        service, _ = _make_service(db)

        op = ProposedMemoryOp(action="delete", memory_key="status")
        with _patch_agent(_output(memory_ops=[op])):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        rows = (
            await db.exec(
                select(CarrierMemory).where(CarrierMemory.client_id == CARRIER_ID)
            )
        ).all()
        assert rows == []

    async def test_memory_ops_capped_at_max(self, db: AsyncSession):
        conv, msg = await _make_conversation_with_message(db)
        service, _ = _make_service(db)

        ops = [
            ProposedMemoryOp(
                action="create", memory_key=f"fact-{i}", content=f"Fact {i}"
            )
            for i in range(MAX_MEMORY_OPS + 2)
        ]
        with _patch_agent(_output(memory_ops=ops)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        rows = (
            await db.exec(
                select(CarrierMemory).where(CarrierMemory.client_id == CARRIER_ID)
            )
        ).all()
        assert len(rows) == MAX_MEMORY_OPS  # ops beyond the cap are dropped

    async def test_create_op_without_content_is_skipped(self, db: AsyncSession):
        """A create/update op missing content is ignored, not persisted empty."""
        conv, msg = await _make_conversation_with_message(db)
        service, _ = _make_service(db)

        op = ProposedMemoryOp(action="create", memory_key="no-content", content=None)
        with _patch_agent(_output(memory_ops=[op])):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        rows = (
            await db.exec(
                select(CarrierMemory).where(CarrierMemory.client_id == CARRIER_ID)
            )
        ).all()
        assert rows == []


# ---------------------------------------------------------------------------
# Task half
# ---------------------------------------------------------------------------


class TestTaskCreation:
    async def test_several_actionable_items_become_one_task_with_subtasks(
        self, db: AsyncSession
    ):
        """A message asking for several things produces a SINGLE task whose
        subtasks are the individual items — never multiple top-level tasks."""
        conv, msg = await _make_conversation_with_message(
            db, content="Please send your CDL, medical card, and SSN card."
        )
        service, _ = _make_service(db)

        proposed = ProposedTask(
            title="Collect onboarding documents from Andrew",
            dedup_key="collect-onboarding-docs-andrew",
            source_message_id=msg.id,
            subtasks=[
                ProposedSubtask(title="CDL"),
                ProposedSubtask(title="medical card"),
                ProposedSubtask(title="SSN card"),
            ],
        )

        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        tasks = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).all()
        assert len(tasks) == 1  # one task, not three

        from fleetmule_core.models.subtask import Subtask

        subs = (
            await db.exec(select(Subtask).where(Subtask.task_id == tasks[0].id))
        ).all()
        assert {s.title for s in subs} == {"CDL", "medical card", "SSN card"}

    async def test_source_message_is_kept_only_if_the_run_was_shown_it(
        self, db: AsyncSession
    ):
        """The model names the task's source message by id. One it was shown
        is kept; one from another thread is dropped rather than stored, since
        a task pointing into a thread it did not come from sends whoever opens
        it to the wrong message."""
        _other_conv, other_msg = await _make_conversation_with_message(db)
        conv, msg = await _make_conversation_with_message(db)
        service, _ = _make_service(db)

        shown = ProposedTask(
            title="Collect CDL", dedup_key="collect-cdl-shown", source_message_id=msg.id
        )
        with _patch_agent(_output(shown)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )
        foreign = ProposedTask(
            title="Verify MVR",
            dedup_key="verify-mvr-foreign",
            source_message_id=other_msg.id,
        )
        with _patch_agent(_output(foreign)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        by_key = {
            t.ai_dedup_key: t
            for t in (
                await db.exec(
                    select(Task).where(Task.source_conversation_id == conv.id)
                )
            ).all()
        }
        assert by_key[f"c{conv.id}:collect-cdl-shown"].source_message_id == msg.id
        assert by_key[f"c{conv.id}:verify-mvr-foreign"].source_message_id is None

    async def test_creates_ai_task_with_provenance_and_subtasks(self, db: AsyncSession):
        conv, msg = await _make_conversation_with_message(db)
        service, dispatcher = _make_service(db)

        proposed = ProposedTask(
            title="Collect CDL from Andrew",
            description="Andrew needs to upload CDL front and back.",
            dedup_key="collect-cdl-andrew",
            linked_entity_type="candidate",
            linked_entity_id=99,
            source_message_id=msg.id,
            subtasks=[ProposedSubtask(title="front"), ProposedSubtask(title="back")],
        )

        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        tasks = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).all()
        assert len(tasks) == 1
        t = tasks[0]
        assert t.title == "Collect CDL from Andrew"
        assert t.created_source == TaskCreatedSource.ai_agent
        assert t.created_by is None
        assert t.client_id == CARRIER_ID
        assert t.module == "unifiedchat"
        assert t.ai_dedup_key == f"c{conv.id}:collect-cdl-andrew"
        # The model said ``candidate``; a candidate is filed as a driver
        # (ENG-947).
        assert t.linked_entity_type == "driver"
        assert t.linked_entity_id == 99

        from fleetmule_core.models.subtask import Subtask

        subs = (await db.exec(select(Subtask).where(Subtask.task_id == t.id))).all()
        assert {s.title for s in subs} == {"front", "back"}

        # One LLM call → one usage record, under the conversation-summary category.
        usage = (
            await db.exec(
                select(UsageRecord).where(
                    UsageRecord.category == SUMMARY_USAGE_CATEGORY
                )
            )
        ).all()
        assert len(usage) == 1
        assert usage[0].input_tokens == 100

        dispatcher.dispatch.assert_awaited_once()
        _evt, payload = dispatcher.dispatch.await_args.args
        assert payload["tasks_created"] == 1

    async def test_no_task_created_when_ai_task_creation_disabled(
        self, db: AsyncSession
    ):
        """A conversation with the toggle off never persists a proposed task."""
        conv, msg = await _make_conversation_with_message(db)
        conv.ai_task_creation_enabled = False
        await conv.save(db)
        service, _ = _make_service(db)

        proposed = ProposedTask(
            title="Collect CDL from Andrew", dedup_key="collect-cdl-andrew"
        )
        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        tasks = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).all()
        assert tasks == []  # suppressed despite a proposed task

    async def test_disabled_toggle_runs_summary_only_and_writes_summary(
        self, db: AsyncSession
    ):
        """A disabled, driver-linked conversation calls the analyser in
        summary-only mode (tasks_enabled=False) and still writes the summary."""
        driver = await _make_driver(db)
        conv, msg = await _make_conversation_with_message(db, driver_id=driver.id)
        conv.ai_task_creation_enabled = False
        await conv.save(db)
        service, _ = _make_service(db)

        # Summary-only mode: analyse_conversation returns no task.
        output = _output(
            None, is_significant=True, summary="Driver is scheduling a road test."
        )
        agent_mock = AsyncMock(return_value=(output, _usage()))
        with patch.object(svc_mod, "analyse_conversation", new=agent_mock):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        # The service requested summary-only mode and skipped task-only context.
        assert agent_mock.await_args.kwargs["tasks_enabled"] is False
        assert agent_mock.await_args.kwargs["deps"] is None
        assert agent_mock.await_args.kwargs["members_summary"] == ""

        tasks = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).all()
        assert tasks == []  # no task
        activities = (
            await db.exec(
                select(CandidateActivity).where(
                    CandidateActivity.driver_id == driver.id,
                    CandidateActivity.type == CONVERSATION_SUMMARY_ACTIVITY_TYPE,
                )
            )
        ).all()
        assert len(activities) == 1  # summary still written

    async def test_skips_when_no_carrier_and_no_driver(self, db: AsyncSession):
        conv, msg = await _make_conversation_with_message(
            db, carrier_id=None, driver_id=None
        )
        service, _ = _make_service(db)
        agent = AsyncMock()
        with patch.object(svc_mod, "analyse_conversation", new=agent):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )
        agent.assert_not_awaited()

    async def test_dedup_skips_existing_open_key(self, db: AsyncSession):
        conv, msg = await _make_conversation_with_message(db)
        await Task(
            client_id=CARRIER_ID,
            title="Existing",
            status=TaskStatus.todo,
            created_source=TaskCreatedSource.ai_agent,
            source_conversation_id=conv.id,
            ai_dedup_key="collect-cdl-andrew",
        ).save(db)

        service, _ = _make_service(db)
        proposed = ProposedTask(
            title="Collect CDL from Andrew (dup)",
            dedup_key="Collect-CDL-Andrew",  # case-insensitive match
        )
        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        tasks = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).all()
        assert len(tasks) == 1  # no duplicate created

    async def test_same_slug_in_two_conversations_creates_both(self, db: AsyncSession):
        """``ai_dedup_key`` is unique per carrier among open tasks, and the
        model's slug only per conversation: stored bare, the second chat about
        one truck failed its insert and the whole pass with it."""
        first, first_msg = await _make_conversation_with_message(db)
        second, second_msg = await _make_conversation_with_message(db)
        service, _ = _make_service(db)
        proposed = ProposedTask(title="Fix brake light", dedup_key="brake-light-214")

        for conv, msg in ((first, first_msg), (second, second_msg)):
            with _patch_agent(_output(proposed)):
                await service.process(
                    {"conversation_id": conv.id, "trigger_message_id": msg.id}
                )

        keys = {
            t.source_conversation_id: t.ai_dedup_key
            for t in (await db.exec(select(Task))).all()
        }
        assert keys == {
            first.id: f"c{first.id}:brake-light-214",
            second.id: f"c{second.id}:brake-light-214",
        }

    async def test_the_model_sees_and_closes_by_the_bare_slug(self, db: AsyncSession):
        conv, msg = await _make_conversation_with_message(db)
        service, _ = _make_service(db)
        proposed = ProposedTask(title="Collect CDL", dedup_key="collect-cdl-andrew")
        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        agent = AsyncMock(
            return_value=(_output(resolved_dedup_keys=["collect-cdl-andrew"]), _usage())
        )
        with patch.object(svc_mod, "analyse_conversation", new=agent):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        listed = agent.await_args.kwargs["existing_tasks_summary"]
        assert "(key=collect-cdl-andrew)" in listed
        assert f"c{conv.id}:" not in listed
        task = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).one()
        assert task.status == TaskStatus.done

    async def test_a_pass_that_loses_the_race_skips_the_task(self, db: AsyncSession):
        """A concurrent pass created the task after this one loaded the open
        keys: the insert collides, and this pass carries on without it."""
        conv, msg = await _make_conversation_with_message(db)
        await Task(
            client_id=CARRIER_ID,
            title="Won the race",
            status=TaskStatus.todo,
            created_source=TaskCreatedSource.ai_agent,
            source_conversation_id=conv.id,
            ai_dedup_key=f"c{conv.id}:collect-cdl-andrew",
        ).save(db)
        service, dispatcher = _make_service(db)
        proposed = ProposedTask(title="Collect CDL", dedup_key="collect-cdl-andrew")

        with (
            _patch_agent(_output(proposed)),
            patch.object(
                service,
                "_load_prior_ai_tasks",
                AsyncMock(return_value=svc_mod._NO_PRIOR_AI_TASKS),
            ),
        ):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        titles = [
            t.title
            for t in (
                await db.exec(
                    select(Task).where(Task.source_conversation_id == conv.id)
                )
            ).all()
        ]
        assert titles == ["Won the race"]
        dispatcher.dispatch.assert_not_awaited()

    async def test_retry_is_idempotent(self, db: AsyncSession):
        conv, msg = await _make_conversation_with_message(db)
        service, _ = _make_service(db)
        proposed = ProposedTask(
            title="Schedule road test", dedup_key="schedule-road-test"
        )

        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        tasks = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).all()
        assert len(tasks) == 1  # second run deduped against the first


# ---------------------------------------------------------------------------
# Summary half
# ---------------------------------------------------------------------------


class TestSummaryActivity:
    async def test_writes_activity_when_driver_linked_and_significant(
        self, db: AsyncSession
    ):
        driver = await _make_driver(db)
        conv, msg = await _make_conversation_with_message(db, driver_id=driver.id)
        service, dispatcher = _make_service(db)

        out = _output(
            is_significant=True,
            summary="Driver requested rescheduling the road test to Friday.",
            topics=["scheduling"],
        )
        with _patch_agent(out):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        acts = (
            await db.exec(
                select(CandidateActivity).where(
                    CandidateActivity.driver_id == driver.id
                )
            )
        ).all()
        assert len(acts) == 1
        a = acts[0]
        assert a.type == CONVERSATION_SUMMARY_ACTIVITY_TYPE
        assert "Friday" in a.description
        assert a.metadata_["conversation_id"] == conv.id
        assert "scheduling" in a.metadata_["topics"]

        dispatcher.dispatch.assert_awaited_once()
        _evt, payload = dispatcher.dispatch.await_args.args
        assert payload["summary_added"] is True
        assert payload["driver_id"] == driver.id

    async def test_summary_skipped_when_not_significant_but_tasks_created(
        self, db: AsyncSession
    ):
        driver = await _make_driver(db)
        conv, msg = await _make_conversation_with_message(db, driver_id=driver.id)
        service, dispatcher = _make_service(db)

        proposed = ProposedTask(title="Schedule road test", dedup_key="schedule-rt")
        out = _output(proposed, is_significant=False, summary=None)
        with _patch_agent(out):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        acts = (
            await db.exec(
                select(CandidateActivity).where(
                    CandidateActivity.driver_id == driver.id
                )
            )
        ).all()
        assert acts == []  # no summary row written

        tasks = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).all()
        assert len(tasks) == 1  # task still created

        _evt, payload = dispatcher.dispatch.await_args.args
        assert "summary_added" not in payload
        assert payload["tasks_created"] == 1

    async def test_derives_carrier_from_driver_when_conversation_has_none(
        self, db: AsyncSession
    ):
        """NULL-carrier conversation linked to a driver still runs, and the task
        lands on the driver's carrier."""
        driver = await _make_driver(db, client_id=CARRIER_ID)
        conv, msg = await _make_conversation_with_message(
            db, carrier_id=None, driver_id=driver.id
        )
        service, _ = _make_service(db)

        proposed = ProposedTask(title="Follow up", dedup_key="follow-up")
        with _patch_agent(_output(proposed, is_significant=True, summary="x")):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        tasks = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).all()
        assert len(tasks) == 1
        assert tasks[0].client_id == CARRIER_ID  # derived from the driver

        # Usage billed to the derived carrier.
        usage = (
            await db.exec(
                select(UsageRecord).where(
                    UsageRecord.category == SUMMARY_USAGE_CATEGORY
                )
            )
        ).all()
        assert len(usage) == 1
        assert usage[0].carrier_id == CARRIER_ID


# ---------------------------------------------------------------------------
# Entity context (prompt) + roster tools (on-demand)
# ---------------------------------------------------------------------------


class TestEntityContext:
    """The small, always-inlined context: owning carrier + default contact."""

    async def test_default_driver_and_carrier(self, db: AsyncSession):
        from fleetmule_core.models.carrier import Carrier as Client

        carrier = await Client(
            id=CARRIER_ID, name="Acme Trucking", usdot_number="123456"
        ).save(db)
        driver = await _make_driver(db)  # Jane Doe, status = active
        service, _ = _make_service(db)

        ctx = await service._build_entity_context(carrier.id, driver)

        # Carrier line + the conversation's default linked entity.
        assert f"linked_entity_type='carrier', linked_entity_id={carrier.id}" in ctx
        assert "Acme Trucking" in ctx
        assert (
            f"contact is driver Jane Doe (link with linked_entity_type='driver', "
            f"linked_entity_id={driver.id})" in ctx
        )
        # The wider roster is NOT inlined — it is fetched via the tools instead.
        assert ctx.count("linked_entity_type='driver'") == 1
        assert f"id={driver.id}, name=Jane Doe" not in ctx

    async def test_hiring_stage_contact_named_a_candidate_and_linked_as_a_driver(
        self, db: AsyncSession
    ):
        driver = await Driver(
            client_id=CARRIER_ID,
            first_name="Andrew",
            last_name="Smith",
            status=DriverStatus.screening,
        ).save(db)
        service, _ = _make_service(db)

        ctx = await service._build_entity_context(CARRIER_ID, driver)

        assert (
            f"contact is candidate Andrew Smith (link with "
            f"linked_entity_type='driver', linked_entity_id={driver.id})" in ctx
        )

    async def test_no_driver_still_lists_carrier(self, db: AsyncSession):
        from fleetmule_core.models.carrier import Carrier as Client

        carrier = await Client(
            id=CARRIER_ID, name="Acme Trucking", usdot_number="123456"
        ).save(db)
        service, _ = _make_service(db)

        ctx = await service._build_entity_context(carrier.id, None)

        assert "carrier" in ctx
        # No default-entity line when there is no linked driver.
        assert "This conversation's contact" not in ctx


class TestRosterTools:
    """The on-demand tool bodies that return the carrier's full rosters."""

    async def test_driver_roster_lists_all_carrier_drivers(self, db: AsyncSession):
        contact_driver = await _make_driver(db)  # Jane Doe (active)
        other_driver = await Driver(
            client_id=CARRIER_ID,
            first_name="Bob",
            last_name="Other",
            status=DriverStatus.active,
        ).save(db)
        # A person in a different carrier must never leak in.
        await Driver(
            client_id=999,
            first_name="Zoe",
            last_name="Foreign",
            status=DriverStatus.active,
        ).save(db)
        service, _ = _make_service(db)

        roster = await service._format_driver_roster(CARRIER_ID)

        assert f"id={contact_driver.id}, name=Jane Doe" in roster
        assert f"id={other_driver.id}, name=Bob Other" in roster
        assert "Zoe Foreign" not in roster

    async def test_candidate_roster_lists_hiring_pipeline(self, db: AsyncSession):
        candidate = await Driver(
            client_id=CARRIER_ID,
            first_name="Carla",
            last_name="Pending",
            status=DriverStatus.offer,
        ).save(db)
        service, _ = _make_service(db)

        roster = await service._format_candidate_roster(CARRIER_ID)

        assert f"id={candidate.id}, name=Carla Pending" in roster

    async def test_empty_rosters_return_sentinels(self, db: AsyncSession):
        service, _ = _make_service(db)

        assert "no active drivers" in await service._format_driver_roster(CARRIER_ID)
        assert (
            "no hiring-pipeline candidates"
            in await service._format_candidate_roster(CARRIER_ID)
        )


# ---------------------------------------------------------------------------
# New-content selection
# ---------------------------------------------------------------------------


class TestClosedTasksAreNotRaisedAgain:
    """A conversation with no prior summary is re-read from its last messages on
    every pass, so a task somebody closed or deleted must not come back from the
    message that raised it."""

    async def _pass(self, service, conv, msg, proposed: ProposedTask):
        agent = AsyncMock(return_value=(_output(proposed), _usage()))
        with patch.object(svc_mod, "analyse_conversation", new=agent):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )
        return agent.await_args.kwargs

    async def _tasks(self, db, conv) -> list[Task]:
        return list(
            (
                await db.exec(
                    select(Task).where(Task.source_conversation_id == conv.id)
                )
            ).all()
        )

    async def test_a_task_marked_done(self, db: AsyncSession):
        conv, msg = await _make_conversation_with_message(db)
        service, _ = _make_service(db)
        proposed = ProposedTask(title="Fix brake light", dedup_key="brake-light")
        await self._pass(service, conv, msg, proposed)
        (task,) = await self._tasks(db, conv)
        task.status = TaskStatus.done
        task.completed_at = datetime.now(UTC)
        await task.save(db)

        prompt = await self._pass(service, conv, msg, proposed)

        assert [t.id for t in await self._tasks(db, conv)] == [task.id]
        assert (
            "(key=brake-light) Fix brake light — done "
            in (prompt["closed_tasks_summary"])
        )

    async def test_a_task_deleted_through_the_route(
        self, db: AsyncSession, client, admin_user, admin_token
    ):
        from fleetmule_core.models.carrier import Carrier

        from tests.conftest import give_carrier_access

        carrier = await Carrier(name="Wenz", usdot_number="9977001").save(db)
        await give_carrier_access(db, admin_user, carrier)
        conv, msg = await _make_conversation_with_message(db, carrier_id=carrier.id)
        service, _ = _make_service(db)
        proposed = ProposedTask(title="Fix brake light", dedup_key="brake-light")
        await self._pass(service, conv, msg, proposed)
        (task,) = await self._tasks(db, conv)

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/tasks/{task.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 204
        prompt = await self._pass(service, conv, msg, proposed)

        assert await self._tasks(db, conv) == []
        assert (
            "(key=brake-light) Fix brake light — deleted "
            in (prompt["closed_tasks_summary"])
        )

    async def test_a_task_closed_before_the_oldest_message_shown(
        self, db: AsyncSession
    ):
        """It cannot have come from these messages, so a new report of the same
        problem is new work, whatever key the model gives it."""
        conv, msg = await _make_conversation_with_message(db)
        await Task(
            client_id=CARRIER_ID,
            title="Fix brake light",
            status=TaskStatus.done,
            created_source=TaskCreatedSource.ai_agent,
            source_conversation_id=conv.id,
            ai_dedup_key=f"c{conv.id}:brake-light",
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
        ).save(db)
        service, _ = _make_service(db)

        prompt = await self._pass(
            service,
            conv,
            msg,
            ProposedTask(title="Fix brake light", dedup_key="brake-light"),
        )

        assert len(await self._tasks(db, conv)) == 2
        assert prompt["closed_tasks_summary"] == ""


class TestNewMessageSelection:
    async def test_incoming_and_outgoing_analysed_activity_excluded(
        self, db: AsyncSession
    ):
        """Both incoming and outgoing are analysed; activity markers are not."""
        conv, incoming = await _make_conversation_with_message(
            db, content="Please send your CDL."
        )
        outgoing = UcMessage(
            conversation_id=conv.id,
            inbox_id=incoming.inbox_id,
            carrier_id=CARRIER_ID,
            content="I'll schedule your road test for Friday.",
            channel_type="telegram",
            message_type="outgoing",
        )
        await outgoing.save(db)
        activity = UcMessage(
            conversation_id=conv.id,
            inbox_id=incoming.inbox_id,
            carrier_id=CARRIER_ID,
            content="conversation resolved",
            channel_type="telegram",
            message_type="activity",
        )
        await activity.save(db)

        service, _ = _make_service(db)
        msgs = await service._load_new_messages(conv.id, since=None)

        ids = {m.id for m in msgs}
        assert incoming.id in ids
        assert outgoing.id in ids  # operator reply is analysed too
        assert activity.id not in ids  # system marker excluded

    async def test_only_messages_after_prior_summary_are_new(self, db: AsyncSession):
        driver = await _make_driver(db)
        conv, old_msg = await _make_conversation_with_message(
            db, driver_id=driver.id, content="Old already-summarised message."
        )
        # A summary written now becomes the high-water mark.
        cutoff = datetime.now(UTC)
        await CandidateActivity(
            driver_id=driver.id,
            type=CONVERSATION_SUMMARY_ACTIVITY_TYPE,
            description="Prior summary.",
            created_at=cutoff,
        ).save(db)
        newer = UcMessage(
            conversation_id=conv.id,
            inbox_id=old_msg.inbox_id,
            carrier_id=CARRIER_ID,
            content="Brand new message after the summary.",
            channel_type="telegram",
            message_type="incoming",
        )
        await newer.save(db)

        service, _ = _make_service(db)
        msgs = await service._load_new_messages(conv.id, since=cutoff)

        ids = {m.id for m in msgs}
        assert newer.id in ids
        assert old_msg.id not in ids


# ---------------------------------------------------------------------------
# Assignee selection (conversation members)
# ---------------------------------------------------------------------------


async def _make_user(
    db: AsyncSession,
    *,
    email: str,
    first_name: str = "Staff",
    last_name: str = "Member",
    carrier_id: int | None = CARRIER_ID,
):
    """A user holding a role at *carrier_id* — ``None`` for one who has left."""
    from fleetmule_core.models.carrier import Carrier
    from fleetmule_core.models.user import SystemRoleEnum, User

    from tests.conftest import give_carrier_access

    user = await User(
        email=email,
        first_name=first_name,
        last_name=last_name,
        role=SystemRoleEnum.user,
        is_active=True,
    ).save(db)
    if carrier_id is not None:
        carrier = await Carrier.find(db, carrier_id) or await Carrier(
            id=carrier_id, name="Test Carrier", usdot_number=f"98{carrier_id:05d}"
        ).save(db)
        await give_carrier_access(db, user, carrier)
    return user


class TestAssigneeSelection:
    """The task's assignee is chosen from the conversation's staff members and
    validated authoritatively against that member set."""

    async def test_members_listed_in_context(self, db: AsyncSession):
        from src.services.unifiedchat_service.conversation_member_service import (
            add_member,
        )

        conv, _ = await _make_conversation_with_message(db)
        alice = await _make_user(db, email="alice@co.com", first_name="Alice")
        await add_member(db, conv.id, alice.id)
        service, _ = _make_service(db)

        members, _assignee = await service._load_assignee_pool(conv, CARRIER_ID)
        ctx = service._format_members_context(members)

        assert f"user_id={alice.id}" in ctx
        assert "name=Alice Member" in ctx
        assert "email=alice@co.com" in ctx

    async def test_model_chosen_member_is_assigned(self, db: AsyncSession):
        from src.services.unifiedchat_service.conversation_member_service import (
            add_member,
        )

        conv, msg = await _make_conversation_with_message(db)
        alice = await _make_user(db, email="alice@co.com", first_name="Alice")
        bob = await _make_user(db, email="bob@co.com", first_name="Bob")
        await add_member(db, conv.id, alice.id)
        await add_member(db, conv.id, bob.id)
        service, _ = _make_service(db)

        proposed = ProposedTask(
            title="Verify Bob's MVR",
            dedup_key="verify-mvr",
            assignee_id=bob.id,
        )
        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        task = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).one()
        assert task.assignee_ids == [bob.id]

    async def test_the_chosen_member_is_notified_exactly_once(self, db: AsyncSession):
        """P4R-11: ``create_or_touch`` notifies; the local notifier is gone."""
        from src.services.unifiedchat_service.conversation_member_service import (
            add_member,
        )

        conv, msg = await _make_conversation_with_message(db)
        alice = await _make_user(db, email="alice-n@co.com", first_name="Alice")
        await add_member(db, conv.id, alice.id)
        service, _ = _make_service(db)
        proposed = ProposedTask(
            title="Verify MVR", dedup_key="verify-mvr", assignee_id=alice.id
        )

        assert not hasattr(service, "_notify_assigned")
        for _ in range(2):
            with _patch_agent(_output(proposed)):
                await service.process(
                    {"conversation_id": conv.id, "trigger_message_id": msg.id}
                )

        task = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).one()
        assert task.assignee_ids == [alice.id]
        assert task.assignment_reason == "explicit"
        notices = [
            n
            for n in (
                await db.exec(
                    select(UserNotification).where(UserNotification.user_id == alice.id)
                )
            ).all()
            if (n.dedup_key or "").startswith("task_assigned:")
        ]
        assert len(notices) == 1

    async def test_hallucinated_assignee_dropped_and_falls_back(self, db: AsyncSession):
        """A proposed id that is not a member is rejected; with a single member
        the run falls back to that unambiguous member."""
        from src.services.unifiedchat_service.conversation_member_service import (
            add_member,
        )

        conv, msg = await _make_conversation_with_message(db)
        alice = await _make_user(db, email="alice@co.com", first_name="Alice")
        await add_member(db, conv.id, alice.id)
        service, _ = _make_service(db)

        proposed = ProposedTask(
            title="Follow up",
            dedup_key="follow-up",
            assignee_id=999999,  # not a member — must be ignored
        )
        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        task = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).one()
        assert task.assignee_ids == [alice.id]  # sole-member fallback

    async def test_falls_back_to_conversation_assignee(self, db: AsyncSession):
        """When the model picks nobody, prefer the conversation's own assignee
        if they are a member."""
        from src.services.unifiedchat_service.conversation_member_service import (
            add_member,
        )

        conv, msg = await _make_conversation_with_message(db)
        alice = await _make_user(db, email="alice@co.com", first_name="Alice")
        bob = await _make_user(db, email="bob@co.com", first_name="Bob")
        await add_member(db, conv.id, alice.id)
        await add_member(db, conv.id, bob.id)
        conv.assignee_id = bob.id
        await conv.save(db)
        service, _ = _make_service(db)

        proposed = ProposedTask(
            title="Follow up", dedup_key="follow-up", assignee_id=None
        )
        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        task = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).one()
        assert task.assignee_ids == [bob.id]

    @pytest.mark.parametrize("gone", ["left the carrier", "deactivated"])
    async def test_a_member_who_is_gone_is_not_offered_or_assigned(
        self, db: AsyncSession, gone: str
    ):
        """Membership is checked when it is recorded, not since: a task handed
        to somebody who has gone notifies them of the carrier's work."""
        from src.services.unifiedchat_service.conversation_member_service import (
            add_member,
        )

        conv, msg = await _make_conversation_with_message(db)
        alice = await _make_user(
            db,
            email="alice-gone@co.com",
            first_name="Alice",
            carrier_id=None if gone == "left the carrier" else CARRIER_ID,
        )
        if gone == "deactivated":
            alice.is_active = False
            await alice.save(db)
        await add_member(db, conv.id, alice.id)
        service, _ = _make_service(db)
        agent = AsyncMock(
            return_value=(
                _output(
                    ProposedTask(title="Follow up", dedup_key="f", assignee_id=alice.id)
                ),
                _usage(),
            )
        )

        with patch.object(svc_mod, "analyse_conversation", new=agent):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        assert agent.await_args.kwargs["members_summary"] == ""
        task = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).one()
        assert task.assignee_ids == []
        assert (await db.exec(select(UserNotification))).all() == []

    async def test_a_conversation_assignee_who_left_is_not_used(self, db: AsyncSession):
        conv, msg = await _make_conversation_with_message(db)
        carol = await _make_user(
            db, email="carol-gone@co.com", first_name="Carol", carrier_id=None
        )
        conv.assignee_id = carol.id
        await conv.save(db)
        service, _ = _make_service(db)

        with _patch_agent(_output(ProposedTask(title="Follow up", dedup_key="f"))):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        task = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).one()
        assert task.assignee_ids == []

    async def test_no_members_leaves_assignee_null(self, db: AsyncSession):
        conv, msg = await _make_conversation_with_message(db)
        service, _ = _make_service(db)

        proposed = ProposedTask(title="Follow up", dedup_key="follow-up")
        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        task = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).one()
        assert task.assignee_ids == []

    async def test_direct_ambiguous_members_still_assigned(self, db: AsyncSession):
        """DIRECT conversation: several members, no model pick, no conversation
        assignee → still assign best-effort (deterministic lowest id) rather than
        leave unassigned. Direct threads must always have an owner (requirement 4).
        """
        from src.services.unifiedchat_service.conversation_member_service import (
            add_member,
        )

        conv, msg = await _make_conversation_with_message(db)
        alice = await _make_user(db, email="alice@co.com", first_name="Alice")
        bob = await _make_user(db, email="bob@co.com", first_name="Bob")
        await add_member(db, conv.id, alice.id)
        await add_member(db, conv.id, bob.id)
        service, _ = _make_service(db)

        proposed = ProposedTask(
            title="Follow up", dedup_key="follow-up", assignee_id=None
        )
        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        task = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).one()
        assert task.assignee_ids == [min(alice.id, bob.id)]

    async def test_group_ambiguous_members_drops_task(self, db: AsyncSession):
        """GROUP channel: ambiguous owner → NO task is created at all rather than
        an unassigned or guessed one (requirements 5–6)."""
        from src.services.unifiedchat_service.conversation_member_service import (
            add_member,
        )

        conv, msg = await _make_conversation_with_message(db)
        conv.telegram_chat_type = "supergroup"
        await conv.save(db)
        alice = await _make_user(db, email="alice-g@co.com", first_name="Alice")
        bob = await _make_user(db, email="bob-g@co.com", first_name="Bob")
        await add_member(db, conv.id, alice.id)
        await add_member(db, conv.id, bob.id)
        service, _ = _make_service(db)

        proposed = ProposedTask(
            title="Follow up", dedup_key="follow-up-group", assignee_id=None
        )
        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        tasks = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).all()
        assert tasks == []

    async def test_group_with_clear_assignee_creates_task(self, db: AsyncSession):
        """GROUP channel: when the model picks a valid member, the task is created
        and assigned to them."""
        from src.services.unifiedchat_service.conversation_member_service import (
            add_member,
        )

        conv, msg = await _make_conversation_with_message(db)
        conv.telegram_chat_type = "group"
        await conv.save(db)
        alice = await _make_user(db, email="alice-g2@co.com", first_name="Alice")
        bob = await _make_user(db, email="bob-g2@co.com", first_name="Bob")
        await add_member(db, conv.id, alice.id)
        await add_member(db, conv.id, bob.id)
        service, _ = _make_service(db)

        proposed = ProposedTask(
            title="Follow up", dedup_key="follow-up-group2", assignee_id=bob.id
        )
        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        task = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).one()
        assert task.assignee_ids == [bob.id]

    async def test_an_ownerless_task_is_not_handed_to_the_carrier_owner(
        self, db: AsyncSession
    ):
        """No member and no conversation assignee: the task stays unassigned and
        nobody is told, even though the carrier has an owner the assignee
        resolver would fall back to. This producer raises hundreds of tasks a
        day at a busy carrier; routing the ownerless ones to one person is the
        notification flood P4R-11 must not ship."""
        conv, msg = await _make_conversation_with_message(db)
        owner = await _make_user(db, email="owner-fallback@co.com", first_name="Olive")
        service, _ = _make_service(db)

        proposed = ProposedTask(title="Follow up", dedup_key="ownerless")
        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        task = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).one()
        assert task.assignee_ids == []
        assert task.assignment_reason is None
        notices = (
            await db.exec(
                select(UserNotification).where(UserNotification.user_id == owner.id)
            )
        ).all()
        assert notices == []

    async def test_group_with_no_members_creates_task_unassigned(
        self, db: AsyncSession
    ):
        """GROUP channel with no staff member recorded (staff chat from Telegram
        accounts never linked to the platform): nobody is being passed over, so
        the task is created unassigned rather than dropped (ENG-778)."""
        conv, msg = await _make_conversation_with_message(
            db, content="Brake light out on truck 214, got a warning at the scale."
        )
        conv.telegram_chat_type = "supergroup"
        await conv.save(db)
        service, _ = _make_service(db)

        proposed = ProposedTask(
            title="Repair brake light on truck 214",
            dedup_key="repair-brake-light-214",
            assignee_id=None,
        )
        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        task = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).one()
        assert task.assignee_ids == []

    @pytest.mark.parametrize("task_warranted", [True, False])
    async def test_processed_log_carries_the_models_verdict(
        self, db: AsyncSession, task_warranted: bool
    ):
        """A warranted task that was not created is findable from the one log
        line every pass writes (ENG-778)."""
        from structlog.testing import capture_logs

        conv, msg = await _make_conversation_with_message(db)
        service, _ = _make_service(db)
        output = _output(None).model_copy(update={"task_warranted": task_warranted})

        with _patch_agent(output), capture_logs() as logs:
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        (processed,) = [
            e for e in logs if e["event"] == "conversation_analysis_processed"
        ]
        assert processed["task_warranted"] is task_warranted
        assert processed["tasks_created"] == 0

    async def test_group_falls_back_to_conversation_assignee_outside_members(
        self, db: AsyncSession
    ):
        """GROUP channel: a person assigned the conversation owns its task even
        when they are not a recorded member — that is not a guess."""
        from src.services.unifiedchat_service.conversation_member_service import (
            add_member,
        )

        conv, msg = await _make_conversation_with_message(db)
        alice = await _make_user(db, email="alice-g3@co.com", first_name="Alice")
        bob = await _make_user(db, email="bob-g3@co.com", first_name="Bob")
        carol = await _make_user(db, email="carol-g3@co.com", first_name="Carol")
        await add_member(db, conv.id, alice.id)
        await add_member(db, conv.id, bob.id)
        conv.telegram_chat_type = "group"
        conv.assignee_id = carol.id
        await conv.save(db)
        service, _ = _make_service(db)

        proposed = ProposedTask(
            title="Follow up", dedup_key="follow-up-group3", assignee_id=None
        )
        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        task = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).one()
        assert task.assignee_ids == [carol.id]

    @pytest.mark.parametrize("kind", ["direct", "group"])
    async def test_prompt_without_members_still_asks_for_the_task(self, kind: str):
        """The model read 'no members' as 'no task' and withheld every task in
        groups nobody had linked (ENG-778). With no members listed, the prompt
        must still ask for the task and must not make one conditional on an
        owner."""
        prompt = analysis_mod._format_prompt(
            transcript="[telegram incoming] Driver: brake light out on 214",
            prior_summary=None,
            existing_tasks_summary="",
            entity_context="",
            members_summary="",
            today=date(2026, 9, 28),
            conversation_kind=kind,
        )
        assert "still create any task the content warrants" in prompt
        for veto in ("create no task", "MUST be assigned", "never leave it"):
            assert veto not in prompt
        assert "The assignee NEVER decides whether a task exists" in (
            analysis_mod._SYSTEM_PROMPT
        )
        assert "do NOT create the task at all" not in analysis_mod._SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Several output calls in one response
# ---------------------------------------------------------------------------


_SUMMARY_ARGS = {"is_significant": True, "summary": "Driver is stuck.", "task": None}
_TASK_ARGS = {
    "is_significant": True,
    "summary": "Driver is stuck.",
    "task": {"title": "Get Thomas a trailer", "dedup_key": "trailer-thomas"},
}


async def _run_with_output_calls(*calls: dict):
    """Run a real agent whose one response makes these output calls, in order,
    under the name pydantic-ai itself gives its output tool."""
    from pydantic_ai import Agent
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    def respond(_messages, info):
        name = info.output_tools[0].name
        return ModelResponse(parts=[ToolCallPart(name, args) for args in calls])

    agent = Agent(FunctionModel(respond), output_type=ConversationAnalysisOutput)
    return await agent.run("transcript")


class TestTaskFromALaterOutputCall:
    """Gemini sometimes answers in two output calls — summary, then task — and
    a run keeps the first that passes validation: with nothing refusing the
    first, as in these runs of a bare agent, the task is lost (ENG-778)."""

    async def test_task_in_the_second_call_is_kept(self):
        result = await _run_with_output_calls(_SUMMARY_ARGS, _TASK_ARGS)
        # The premise: pydantic-ai itself keeps the first call and loses the task.
        assert result.output.task is None

        output = analysis_mod._task_from_a_later_output_call(result)

        assert output.task is not None
        assert output.task.title == "Get Thomas a trailer"

    async def test_a_single_call_without_a_task_stays_without_one(self):
        result = await _run_with_output_calls(_SUMMARY_ARGS)
        assert analysis_mod._task_from_a_later_output_call(result).task is None

    async def test_the_first_call_wins_when_it_has_a_task(self):
        other = {**_TASK_ARGS, "task": {"title": "Other", "dedup_key": "other"}}
        result = await _run_with_output_calls(_TASK_ARGS, other)
        output = analysis_mod._task_from_a_later_output_call(result)
        assert output.task.title == "Get Thomas a trailer"


class TestWarrantedTaskIsRequired:
    """An output saying a task is warranted with no task is sent back once
    (ENG-778) — through the production agent, in the order Gemini does it:
    roster round, then that output, then the corrected one."""

    @pytest.fixture
    def agent(self, monkeypatch):
        monkeypatch.setattr(analysis_mod, "_agent_singleton", None)
        monkeypatch.setattr(
            analysis_mod,
            "get_settings",
            lambda: SimpleNamespace(GOOGLE_API_KEY="test-key"),
        )
        return analysis_mod._get_agent()

    async def _analyse(self, agent, *outputs: dict):
        from pydantic_ai.messages import ModelResponse, ToolCallPart
        from pydantic_ai.models.function import FunctionModel

        requests: list = []
        self.tools_offered: list[list[str]] = []

        def respond(messages, info):
            requests.append(messages[-1])
            self.tools_offered.append(sorted(t.name for t in info.function_tools))
            if len(requests) == 1:
                tools = [ToolCallPart(t.name, {}) for t in info.function_tools]
                return ModelResponse(parts=tools)
            args = outputs[len(requests) - 2]
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

        async def roster():
            return "- id=501, name=Thomas Jhonson"

        with agent.override(model=FunctionModel(respond)):
            output, _usage = await analyse_conversation(
                transcript="[telegram] [incoming] Thomas: no trailer, stuck 3h",
                prior_summary=None,
                existing_tasks_summary="",
                entity_context="",
                members_summary="",
                deps=analysis_mod.AnalysisDeps(roster, roster),
                today=date(2026, 9, 28),
                conversation_kind="group",
            )
        return output, requests

    async def test_warranted_without_a_task_is_sent_back(self, agent):
        output, requests = await self._analyse(
            agent,
            {**_SUMMARY_ARGS, "task_warranted": True},
            {**_TASK_ARGS, "task_warranted": True},
        )
        assert output.task is not None
        assert output.task.title == "Get Thomas a trailer"
        assert len(requests) == 3
        retry = requests[2].parts[0]
        assert type(retry).__name__ == "RetryPromptPart"
        assert "task_warranted=true" in str(retry.content)

    async def test_not_warranted_without_a_task_is_accepted(self, agent):
        output, requests = await self._analyse(
            agent, {**_SUMMARY_ARGS, "task_warranted": False}
        )
        assert output.task is None
        assert len(requests) == 2

    async def test_still_without_a_task_after_the_send_back_is_accepted(self, agent):
        """Refusing it a second time would fail the whole pass, summary and
        closes included, over the one task."""
        warranted = {**_SUMMARY_ARGS, "task_warranted": True}
        output, requests = await self._analyse(agent, warranted, warranted)
        assert output.task is None
        assert output.summary == "Driver is stuck."
        assert len(requests) == 3

    async def test_a_refused_output_call_gives_way_to_the_next_one(self, agent):
        """Two output calls in one response, the first saying a task is
        warranted with none: the validator refuses it and pydantic-ai itself
        takes the next — read off the run, before any recovery of ours — so no
        request is spent sending it back."""
        from pydantic_ai.messages import ModelResponse, ToolCallPart
        from pydantic_ai.models.function import FunctionModel

        calls = [{**_SUMMARY_ARGS, "task_warranted": True}, _TASK_ARGS]
        requests: list = []

        def respond(_messages, info):
            requests.append(1)
            name = info.output_tools[0].name
            return ModelResponse(parts=[ToolCallPart(name, args) for args in calls])

        with agent.override(model=FunctionModel(respond)):
            result = await agent.run("transcript")

        assert result.output.task.title == "Get Thomas a trailer"
        assert len(requests) == 1

    async def test_the_roster_is_offered_on_the_first_request_only(self, agent):
        """So the request after a lookup, and a send-back, can only answer."""
        await self._analyse(
            agent,
            {**_SUMMARY_ARGS, "task_warranted": True},
            {**_TASK_ARGS, "task_warranted": True},
        )
        roster = sorted(["_list_carrier_drivers", "_list_carrier_candidates"])
        assert self.tools_offered == [roster, [], []]

    async def test_roster_tools_vanish_after_step_one_in_a_two_step_run(self, agent):
        """Pins the per-tool ``prepare`` contract on the pydantic-ai floor: a
        ``Tool`` whose ``prepare`` returns ``None`` is hidden from that request
        (and emits no deprecation warning), so step 2 sees no function tools."""
        offered: list[list[str]] = []
        roster_calls: list[str] = []

        from pydantic_ai.messages import ModelResponse, ToolCallPart
        from pydantic_ai.models.function import FunctionModel

        def respond(messages, info):
            offered.append(sorted(t.name for t in info.function_tools))
            if len(offered) == 1:
                return ModelResponse(
                    parts=[ToolCallPart(t.name, {}) for t in info.function_tools]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        info.output_tools[0].name,
                        {**_SUMMARY_ARGS, "task_warranted": False},
                    )
                ]
            )

        async def roster():
            roster_calls.append("called")
            return "- id=501, name=Thomas Jhonson"

        with agent.override(model=FunctionModel(respond)):
            result = await agent.run(
                "transcript", deps=analysis_mod.AnalysisDeps(roster, roster)
            )

        both = sorted(["_list_carrier_drivers", "_list_carrier_candidates"])
        assert offered == [both, []]
        assert len(roster_calls) == 2
        assert result.output.task is None


# ---------------------------------------------------------------------------
# Summary-only path (task creation disabled) — the LLM helper itself
# ---------------------------------------------------------------------------


class _FakeResult:
    """Minimal stand-in for a pydantic-ai AgentRunResult."""

    def __init__(self, output):
        self.output = output

    @property
    def usage(self):
        return SimpleNamespace(input_tokens=10, output_tokens=5)


class TestAnalyseConversationSummaryOnly:
    """``analyse_conversation(tasks_enabled=False)`` uses the lean summary-only
    agent and never emits a task — this is where the token saving happens."""

    async def test_summary_only_uses_summary_agent_and_emits_no_task(self):
        summary_out = ConversationSummaryOutput(
            is_significant=True, summary="Driver confirmed availability.", topics=[]
        )
        fake_agent = MagicMock()
        fake_agent.run = AsyncMock(return_value=_FakeResult(summary_out))

        with (
            patch.object(analysis_mod, "_get_summary_agent", return_value=fake_agent),
            patch.object(analysis_mod, "_get_agent") as combined_agent,
        ):
            output, usage = await analyse_conversation(
                transcript="[telegram] [incoming] [t] (msg=1) Andrew: I'm free Fri",
                prior_summary=None,
                existing_tasks_summary="IGNORED",
                entity_context="IGNORED",
                members_summary="IGNORED",
                deps=None,
                today=date(2026, 6, 15),
                tasks_enabled=False,
            )

        # The combined (task-producing) agent is never built or called.
        combined_agent.assert_not_called()
        # Exactly one model request, capped at 1 (no tool round).
        fake_agent.run.assert_awaited_once()
        assert fake_agent.run.await_args.kwargs["usage_limits"].request_limit == 1
        # No task, summary preserved, usage surfaced.
        assert output.task is None
        assert output.is_significant is True
        assert output.summary == "Driver confirmed availability."
        assert usage["input_tokens"] == 10
        assert usage["output_tokens"] == 5

    async def test_summary_only_empty_summary_demoted_to_not_significant(self):
        """The shared empty-summary guard also applies on the summary-only path."""
        summary_out = ConversationSummaryOutput(
            is_significant=True, summary="   ", topics=[]
        )
        fake_agent = MagicMock()
        fake_agent.run = AsyncMock(return_value=_FakeResult(summary_out))

        with patch.object(analysis_mod, "_get_summary_agent", return_value=fake_agent):
            output, _ = await analyse_conversation(
                transcript="hi",
                prior_summary=None,
                existing_tasks_summary="",
                entity_context="",
                members_summary="",
                deps=None,
                today=date(2026, 6, 15),
                tasks_enabled=False,
            )

        assert output.is_significant is False
        assert output.task is None


# ---------------------------------------------------------------------------
# Attachment ingest
# ---------------------------------------------------------------------------


class TestAttachmentIngest:
    async def test_attaches_telegram_file(self, db: AsyncSession):
        from src.services.unifiedchat_service.conversation import (
            attachment_ingest as ing,
        )

        conv, msg = await _make_conversation_with_message(
            db,
            content_attributes={
                "telegram_file_id": "FILE123",
                "file_name": "cdl.jpg",
                "mime_type": "image/jpeg",
            },
        )
        task = await Task(
            client_id=CARRIER_ID, title="t", source_conversation_id=conv.id
        ).save(db)

        s3 = MagicMock()
        s3.upload_file = MagicMock(return_value=True)
        with (
            patch.object(
                ing,
                "fetch_telegram_file_bytes",
                new=AsyncMock(return_value=(b"bytes", "image/jpeg", "cdl.jpg")),
            ),
            patch.object(ing, "get_s3_service", return_value=s3),
        ):
            att = await ing.attach_message_files_to_task(
                db,
                task=task,
                carrier_id=CARRIER_ID,
                message=msg,
                attachment_ref="FILE123",
            )

        assert att is not None
        assert att.uploaded_by_id is None
        assert att.filename == "cdl.jpg"
        assert att.s3_key.startswith(
            f"clients/{CARRIER_ID}/tasks/{task.id}/attachments/"
        )
        s3.upload_file.assert_called_once()

    async def test_album_uses_per_item_metadata(self, db: AsyncSession):
        """An album message resolves the cached path/mime/name from the matching
        attachments item, not the (first-item) top-level fields."""
        from src.services.unifiedchat_service.conversation import (
            attachment_ingest as ing,
        )

        msg = UcMessage(
            id=5,
            conversation_id=1,
            inbox_id=1,
            channel_type="telegram",
            message_type="incoming",
            content_attributes={
                "mime_type": "image/jpeg",  # top-level mirrors the first item only
                "attachments": [
                    {
                        "telegram_file_id": "F1",
                        "telegram_file_path": "p/1.jpg",
                        "mime_type": "image/jpeg",
                        "file_name": "first.jpg",
                    },
                    {
                        "telegram_file_id": "F2",
                        "telegram_file_path": "p/2.png",
                        "mime_type": "image/png",
                        "file_name": "second.png",
                    },
                ],
            },
        )

        fake_settings = MagicMock()
        fake_settings.unifiedchat.telegram.bot_token.get_secret_value.return_value = (
            "TOKEN"
        )
        with (
            patch.object(ing, "get_settings", return_value=fake_settings),
            patch.object(
                ing, "_download_telegram", new=AsyncMock(return_value=b"img")
            ) as dl,
            patch.object(
                ing, "_resolve_telegram_file_path", new=AsyncMock()
            ) as resolve,
        ):
            content, mime, name = await ing.fetch_telegram_file_bytes(db, msg, "F2")

        assert content == b"img"
        assert mime == "image/png"
        assert name == "second.png"
        # Cached per-item path used -> no getFile round trip, downloaded that path.
        resolve.assert_not_called()
        assert dl.await_args.args[2] == "p/2.png"

    async def test_fetch_failure_is_swallowed(self, db: AsyncSession):
        from src.services.unifiedchat_service.conversation import (
            attachment_ingest as ing,
        )

        conv, msg = await _make_conversation_with_message(
            db, content_attributes={"telegram_file_id": "FILE123"}
        )
        task = await Task(
            client_id=CARRIER_ID, title="t", source_conversation_id=conv.id
        ).save(db)

        with patch.object(
            ing,
            "fetch_telegram_file_bytes",
            new=AsyncMock(side_effect=ing.AttachmentFetchError("boom")),
        ):
            att = await ing.attach_message_files_to_task(
                db,
                task=task,
                carrier_id=CARRIER_ID,
                message=msg,
                attachment_ref="FILE123",
            )

        assert att is None  # failure swallowed, no raise

    async def test_fetch_email_attachment_resend(self, db: AsyncSession):
        """Resend-sourced messages resolve via the Resend provider, not AgentMail."""
        from src.services.unifiedchat_service.conversation import (
            attachment_ingest as ing,
        )

        msg = UcMessage(
            id=7,
            conversation_id=1,
            inbox_id=1,
            channel_type="email",
            message_type="incoming",
            content_attributes={
                "resend_email_id": "re_123",
                "resend_message_id": "<m@resend>",
                "attachments": [
                    {
                        "attachment_id": "att_1",
                        "filename": "cdl.pdf",
                        "content_type": "application/pdf",
                    }
                ],
            },
        )

        resend_svc = MagicMock()
        resend_svc.get_received_attachment = MagicMock(
            return_value=MagicMock(download_url="https://resend.example/dl")
        )
        providers = "src.services.unifiedchat_service.providers"
        with (
            patch(f"{providers}.get_resend_email_service", return_value=resend_svc),
            patch(f"{providers}.get_agentmail_email_service") as agentmail,
            patch.object(ing, "httpx") as httpx_mod,
        ):
            resp = MagicMock(status_code=200, content=b"pdfbytes", headers={})
            httpx_mod.AsyncClient.return_value.__aenter__.return_value.get = AsyncMock(
                return_value=resp
            )
            content, mime, name = await ing.fetch_email_attachment_bytes(
                db, msg, "att_1"
            )

        assert content == b"pdfbytes"
        assert mime == "application/pdf"
        assert name == "cdl.pdf"
        resend_svc.get_received_attachment.assert_called_once_with(
            email_id="re_123", attachment_id="att_1"
        )
        agentmail.assert_not_called()

    async def test_fetch_email_attachment_missing_metadata(self, db: AsyncSession):
        """A message with neither provider's identifiers raises a clear error."""
        from src.services.unifiedchat_service.conversation import (
            attachment_ingest as ing,
        )

        msg = UcMessage(
            id=8,
            conversation_id=1,
            inbox_id=1,
            channel_type="email",
            message_type="incoming",
            content_attributes={"attachments": [{"attachment_id": "att_1"}]},
        )

        with pytest.raises(ing.AttachmentFetchError, match="Missing provider metadata"):
            await ing.fetch_email_attachment_bytes(db, msg, "att_1")


class TestAttachmentMarker:
    async def test_telegram_album_cites_every_file_id(self, db: AsyncSession):
        """A grouped album message must surface every image's file_id so the
        agent can cite each one and all photos get attached to the task."""
        service, _ = _make_service(db)
        msg = UcMessage(
            id=42,
            conversation_id=1,
            inbox_id=1,
            content="here are the photos",
            channel_type="telegram",
            message_type="incoming",
            content_attributes={
                "mime_type": "image/jpeg",
                "attachments": [
                    {"telegram_file_id": "F1", "mime_type": "image/jpeg"},
                    {"telegram_file_id": "F2", "mime_type": "image/jpeg"},
                ],
            },
        )

        marker = service._attachment_marker(msg)
        assert "msg=42" in marker
        assert "ref=F1" in marker
        assert "ref=F2" in marker

    async def test_single_telegram_file_still_marked(self, db: AsyncSession):
        service, _ = _make_service(db)
        msg = UcMessage(
            id=7,
            conversation_id=1,
            inbox_id=1,
            channel_type="telegram",
            message_type="incoming",
            content_attributes={"telegram_file_id": "SOLO", "file_name": "cdl.jpg"},
        )

        marker = service._attachment_marker(msg)
        assert "ref=SOLO" in marker
        assert "cdl.jpg" in marker


class _FakeRedis:
    """Minimal async Redis for the analysis-listener debounce SET."""

    def __init__(self):
        self.store: dict = {}

    async def set(self, key, value, nx=False, ex=None):
        if nx and key in self.store:
            return None
        self.store[key] = value
        return True

    async def aclose(self):
        pass


class TestMediaGroupTriggersAnalysisOnce:
    """The finalized Telegram album message must fire the AI conversation
    analysis trigger exactly once (the buffered images create no message and
    fire nothing)."""

    async def test_finalize_schedules_analysis_once(self, db: AsyncSession):
        from contextlib import asynccontextmanager

        from fleetmule_core.models.uc_inbox import UcInboxType

        from src.events.listeners.conversation_analysis import ANALYSIS_TASK_NAME
        from src.services.unifiedchat_service.telegram import media_group
        from src.workers.tasks import uc_telegram

        # Custom inbox with a carrier makes the resulting conversation eligible.
        inbox = UcInbox(
            carrier_id=CARRIER_ID,
            name="TG",
            email="tg@test.com",
            type=UcInboxType.custom,
            telegram_id="12345",
        )
        await inbox.save(db)

        envelope = {
            "message_id": 1,
            "media_group_id": "MG1",
            "from": {"id": 12345, "first_name": "Ann"},
            "chat": {"id": 12345, "type": "private"},
        }
        attachments = [
            {"telegram_file_id": "A", "mime_type": "image/jpeg", "_caption": "pics"},
            {"telegram_file_id": "B", "mime_type": "image/jpeg", "_caption": None},
        ]

        redis = _FakeRedis()

        @asynccontextmanager
        async def _yield_db():
            yield db

        def _factory():
            return _yield_db()

        @asynccontextmanager
        async def _fake_get_db():
            yield (db, _factory)

        with (
            patch("redis.asyncio.Redis.from_url", return_value=redis),
            patch.object(
                media_group,
                "claim_group",
                new_callable=AsyncMock,
                return_value=(envelope, attachments),
            ),
            patch.object(uc_telegram, "get_async_db_with_factory", _fake_get_db),
            # Keep the realtime (websocket) listener out of the way.
            patch("src.events.listeners.on_realtime_event", new=AsyncMock()),
            patch("src.workers.celery_app.app.send_task") as send_task,
        ):
            await uc_telegram._finalize_telegram_media_group_async("12345", "MG1")

        # Exactly one grouped image message was created...
        msgs = (
            await db.exec(select(UcMessage).where(UcMessage.content_type == "image"))
        ).all()
        assert len(msgs) == 1
        assert len(msgs[0].content_attributes["attachments"]) == 2

        # ...and the analysis trigger fired exactly once for it.
        analysis_calls = [
            c
            for c in send_task.call_args_list
            if c.args and c.args[0] == ANALYSIS_TASK_NAME
        ]
        assert len(analysis_calls) == 1
        payload = analysis_calls[0].kwargs["args"][0]
        assert payload["conversation_id"] == msgs[0].conversation_id
        assert payload["trigger_message_id"] == msgs[0].id


class TestAutoCloseAndDeadline:
    """AI-created history (Part C), resolution auto-close (Part D), and the
    always-set deadline (Part F1)."""

    async def test_ai_task_gets_default_deadline_when_none(self, db: AsyncSession):
        from datetime import timedelta

        conv, msg = await _make_conversation_with_message(db)
        service, _ = _make_service(db)
        proposed = ProposedTask(title="Do it", dedup_key="do-it", due_date=None)

        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        task = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).one()
        assert task.due_date is not None
        expected = datetime.now(UTC).date() + timedelta(days=3)
        assert task.due_date == expected

    async def test_ai_task_keeps_explicit_deadline(self, db: AsyncSession):
        conv, msg = await _make_conversation_with_message(db)
        service, _ = _make_service(db)
        explicit = date(2030, 1, 15)
        proposed = ProposedTask(
            title="Do it by", dedup_key="do-it-by", due_date=explicit
        )

        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        task = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).one()
        assert task.due_date == explicit

    async def test_ai_created_task_records_history(self, db: AsyncSession):
        from fleetmule_core.models.audit_log import AuditLog

        conv, msg = await _make_conversation_with_message(db)
        service, _ = _make_service(db)
        proposed = ProposedTask(title="Track me", dedup_key="track-me")

        with _patch_agent(_output(proposed)):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        task = (
            await db.exec(select(Task).where(Task.source_conversation_id == conv.id))
        ).one()
        logs = (
            await db.exec(
                select(AuditLog).where(
                    AuditLog.target_type == "task",
                    AuditLog.target_id == str(task.id),
                    AuditLog.action == "task.auto_created",
                )
            )
        ).all()
        assert len(logs) == 1
        assert logs[0].actor_name == "Molly (AI Assistant)"
        assert logs[0].actor_user_id is None

    async def test_resolution_closes_open_ai_task(self, db: AsyncSession):
        from fleetmule_core.models.audit_log import AuditLog

        # Seed an existing open AI task for this conversation.
        conv, msg = await _make_conversation_with_message(db)
        existing = Task(
            client_id=CARRIER_ID,
            title="Collect CDL",
            status=TaskStatus.todo,
            created_source=TaskCreatedSource.ai_agent,
            source_conversation_id=conv.id,
            ai_dedup_key="collect-cdl",
        )
        await existing.save(db)

        service, dispatcher = _make_service(db)
        # New pass: no new task, but marks the existing one resolved.
        with _patch_agent(_output(None, resolved_dedup_keys=["collect-cdl"])):
            await service.process(
                {"conversation_id": conv.id, "trigger_message_id": msg.id}
            )

        await db.refresh(existing)
        assert existing.status == TaskStatus.done
        assert existing.completed_at is not None
        assert existing.completed_by is None

        logs = (
            await db.exec(
                select(AuditLog).where(
                    AuditLog.target_type == "task",
                    AuditLog.target_id == str(existing.id),
                    AuditLog.action == "task.ai_completed",
                )
            )
        ).all()
        assert len(logs) == 1
        assert logs[0].actor_name == "Molly (AI Assistant)"

        _evt, payload = dispatcher.dispatch.await_args.args
        assert payload["tasks_closed"] == 1
