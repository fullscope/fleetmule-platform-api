"""Analyse a UnifiedChat conversation in one pass: summary + task creation.

The DB/event-dispatch counterpart to ``analyse_conversation`` in
``analysis.py``. Called by the Celery task fired by the
``conversation_analysis`` listener after the debounce window elapses. It
replaces the two former pipelines (``ConversationSummaryService`` and
``ConversationTaskService``) with a single Gemini call that emits both halves.

Flow:
1. Resolve conversation → contact → driver. Derive the effective carrier:
   ``conversation.carrier_id or driver.client_id`` — a driver always belongs
   to a carrier, so any driver-linked conversation has one. Skip when there is
   no effective carrier (nowhere to attach tasks, and no driver to summarise).
2. Load the prior ``conversation_summary`` activity (only when driver-linked)
   and the open AI tasks already created for this conversation (dedup baseline).
   The prior summary doubles as the high-water mark: only messages newer than
   it are fed to the model (fallback: the last N when there is no prior
   summary). Both incoming and outgoing messages count as new content — an
   operator reply can carry a commitment that becomes a task.
3. Listen to any voice message or voicemail among them, or among the day's
   older ones, that has not been listened to yet (``voice_transcription``),
   and raise a review task for each incoming one Molly could not follow,
   pointing at that message — urgent and under ``safety`` where the recording
   suggests a safety issue. That step is deterministic, not the model's call,
   and runs before the transcript is built and before step 4, so neither an
   empty transcript nor a failing model call can cost a review. Then build one
   chronological transcript from the new messages, extracting voice-call
   dialogue, reading each recording as what was heard in it, and annotating
   messages that carry files with an ``[ATTACHMENTS ...]`` marker. Pre-resolve
   a small entity context — the owning carrier and the conversation's default
   linked driver/candidate — into the prompt, and expose the carrier's wider
   driver/candidate rosters as on-demand tools (``AnalysisDeps``) so the model
   can link a task to whichever person the message names without inlining the
   whole roster every run. Also load the conversation's staff members (the
   people working it) — these are the candidate assignees for any task the run
   creates, listed in the prompt so the model can pick the best one.
4. Run the combined agent (at most one tool-call round, then output, which is
   sent back once when it says a task is warranted and carries none).
5. Persist the summary activity — only when the conversation is driver-linked
   and the model marked it significant. Persist each non-duplicate proposed
   task (+ assignee + subtasks + downloaded files). The assignee the model
   chooses is validated against the actual member set here (authoritative, like
   dedup): a hallucinated id is dropped and a fallback member chosen.
6. Track the call's LLM token usage (under the conversation-analysis
   category; listening to a recording is tracked the same way, one record per
   recording, in step 3) and emit a ``CONVERSATION_UPDATED`` event carrying
   ``summary_added``, ``tasks_created`` and ``voice_messages_processed`` so
   the frontend can refresh the driver's activities, the conversation's task
   list and messages, and the Tasks screen.

De-duplication is enforced authoritatively here (not just in the prompt): a
proposed task is skipped when an open AI task with the same ``ai_dedup_key``
already exists for the conversation. This also makes Celery retries safe.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import NamedTuple

import structlog
from fleetmule_core.models.audit_log import AuditLog
from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_memory import CarrierMemory, CarrierMemorySource
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.subtask import Subtask
from fleetmule_core.models.task import (
    Task,
    TaskCreatedSource,
    TaskPriority,
    TaskStatus,
)
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_message import ContentType, UcMessage
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.services import (
    agent_task_service,
    audit_service,
    carrier_memory_service,
    driver_service,
    hiring_service,
    notification_service,
)
from fleetmule_core.services.appointment_confirmation_service import (
    is_appointment_task_key,
)
from sqlalchemy.exc import IntegrityError
from sqlmodel import desc, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.services.unifiedchat_service.conversation import voice_transcription
from src.services.unifiedchat_service.conversation.analysis import (
    AnalysisDeps,
    ConversationAnalysisOutput,
    ProposedMemoryOp,
    ProposedTask,
    analyse_conversation,
)
from src.services.unifiedchat_service.conversation.attachment_ingest import (
    attach_message_files_to_task,
)
from src.services.unifiedchat_service.conversation_member_service import (
    list_member_user_ids,
)
from src.services.unifiedchat_service.usage_tracking import (
    track_conversation_analysis_tokens,
)
from src.utils.email_quotes import strip_quoted_reply
from src.utils.service_accounts import not_service_account

logger = structlog.get_logger(__name__)


CONVERSATION_SUMMARY_ACTIVITY_TYPE = "conversation_summary"

# How many recent messages to feed the model when there is no prior summary to
# bound from. Caps the prompt size on long-running threads; once a summary
# exists we only feed messages newer than it, so this rarely bites.
MAX_MESSAGES_FOR_PROMPT = 12

# Statuses that count as "still open" for task dedup purposes.
_OPEN_STATUSES = (TaskStatus.todo, TaskStatus.in_progress)

# Telegram chat types that make a conversation a GROUP (many participants) rather
# than a DIRECT one-to-one thread. Everything else (sms, email, voice_call, and a
# private Telegram DM) is treated as direct. Mirrors the _GROUP_CHAT_TYPES set in
# telegram/incoming.py, plus broadcast channels.
_GROUP_TELEGRAM_CHAT_TYPES = {"group", "supergroup", "channel"}

# Display name stamped on AI-created / AI-closed task audit rows so the task
# history reads "Molly (AI Assistant) created/closed this task".
_AI_ACTOR_NAME = "Molly (AI Assistant)"

# The ``content`` Telegram ingest writes for an uncaptioned voice note or audio
# file. Anything else there — a caption, an audio file's own title, an MMS
# body — says something the transcript does not, so it is kept.
_AUDIO_STAND_IN_LABELS = frozenset({"voice message", "audio"})

# A recording Molly could not follow, where it may be about safety, is due the
# day it arrives; one that is merely unclear waits a day.
VOICE_SAFETY_REVIEW_DUE_DAYS = 0
VOICE_REVIEW_DUE_DAYS = 1

# How long a recording stays Molly's to flag. A pass runs within a minute or so
# of a recording arriving, so one a day old without a review has had its
# chance: it predates this feature — the first pass over a thread after it
# ships reads the thread's last messages, whatever their age — or the passes
# meant to raise it did not run for a day. A review about last month's voice
# note is noise, not a flag.
VOICE_REVIEW_WINDOW = timedelta(hours=24)

# Messages that can carry a recording — audio messages and calls — that a pass
# looks at beyond the messages it reads. A pass reads the newest
# MAX_MESSAGES_FOR_PROMPT, so a burst longer than that pushes a voice note out
# of every pass's window — never listened to, never flagged. Newest first,
# within VOICE_REVIEW_WINDOW: it takes more than this many audio messages and
# calls inside one burst to push a recording past it.
MAX_VOICE_BACKLOG = 20

# When the model proposes an AI task with no derivable due date, fall back to
# this many days out — AI tasks always carry a deadline (drives the Overdue
# grouping and keeps them from lingering without a date).
DEFAULT_AI_TASK_DUE_DAYS = 3

# Cap on how many existing open AI tasks are listed in the prompt as the dedup
# baseline. Bounds prompt size on conversations that accumulate many open tasks.
# Only the prompt listing is capped — every open task's dedup key is still loaded
# so authoritative de-duplication (and Celery-retry safety) stays exact.
MAX_EXISTING_TASKS_FOR_PROMPT = 10

# Cap on how many of the carrier's existing knowledge facts are listed in the
# prompt (newest first) so the model can update/delete them by key. Bounds prompt
# size for carriers that accumulate a lot of knowledge.
MAX_CARRIER_MEMORIES_FOR_PROMPT = 30

# Cap on how many carrier-knowledge operations we apply from a single run, to
# bound cost and guard against a model that over-captures. Extra ops are dropped
# (logged) rather than applied.
MAX_MEMORY_OPS = 5

# Statuses that mark a person as a hiring-pipeline *candidate* rather
# than an active *driver* — used to label the pre-resolved linked entity.
_CANDIDATE_STAGES = frozenset(
    {
        DriverStatus.lead,
        DriverStatus.screening,
        DriverStatus.background_check,
        DriverStatus.offer,
        DriverStatus.onboarding,
    }
)

# Cap on how many drivers/candidates of the carrier roster are dumped into the
# prompt (per list). Bounds prompt size/cost on large fleets; if a carrier
# exceeds it we log and truncate rather than blow up the context. Revisit with
# a search tool if real carriers routinely run past this.
_ROSTER_LIMIT = 200


# The length ``tasks.ai_dedup_key`` holds, read off the column rather than
# restated, so a scoped key can never outgrow it.
_TASK_KEY_MAX_LENGTH = Task.__table__.c.ai_dedup_key.type.length


def _task_key(conversation_id: int, key: str | None) -> str:
    """The ``ai_dedup_key`` an analysis task is stored and compared under.

    The model's slug names a piece of work within one conversation, and is
    compared against that conversation's tasks only. ``ai_dedup_key`` is unique
    per carrier among open tasks, though, so a bare slug another conversation
    already held — two chats about one truck, or just "follow-up" — failed the
    insert and the whole pass with it. Prefixing the conversation keeps them
    apart; the prefix is terse because task auto-close matches keywords as
    substrings of the key.

    Takes a bare slug or a stored key, so every comparison goes through here:
    a key stored before the prefix existed maps to the same value as its slug.
    """
    prefix = f"c{conversation_id}:"
    slug = (key or "").strip().lower().removeprefix(prefix)
    return f"{prefix}{slug}"[:_TASK_KEY_MAX_LENGTH] if slug else ""


def _task_slug(conversation_id: int, key: str | None) -> str:
    """The model-facing slug of a stored key — what the prompt lists as ``key=``."""
    return _task_key(conversation_id, key).removeprefix(f"c{conversation_id}:")


class _PriorAiTasks(NamedTuple):
    """The conversation's earlier AI tasks, as dedup keys and prompt listings."""

    open_keys: set[str]
    open_summary: str
    closed_keys: set[str]
    closed_summary: str


_NO_PRIOR_AI_TASKS = _PriorAiTasks(set(), "", set(), "")


def _as_utc(value: datetime) -> datetime:
    """``value`` as an aware UTC instant; a naive one is taken to be UTC."""
    return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)


def _stamp(value: datetime) -> str:
    """An instant in UTC, for the model to set against the transcript's times."""
    return f"{_as_utc(value):%Y-%m-%d %H:%M} UTC"


class ConversationAnalysisService:
    """Generate and persist an AI summary and AI tasks from one conversation."""

    def __init__(self, db: AsyncSession, dispatcher: UcEventDispatcher):
        self.db = db
        self.dispatcher = dispatcher

    async def process(self, payload: dict) -> None:
        conversation_id = payload.get("conversation_id")
        trigger_message_id = payload.get("trigger_message_id") or payload.get(
            "message_id"
        )
        if not conversation_id:
            logger.info("conversation_analysis_skip_missing_conversation")
            return

        conversation = await UcConversation.find(self.db, conversation_id)
        if not conversation:
            logger.info(
                "conversation_analysis_no_conversation",
                conversation_id=conversation_id,
            )
            return

        contact = await UcContact.find(self.db, conversation.contact_id)
        driver = await self._resolve_driver(contact)

        # Derive the effective carrier. A driver always belongs to a carrier,
        # so a driver-linked conversation has one even when the conversation
        # row itself sits in the platform (NULL-carrier) inbox.
        carrier_id = conversation.carrier_id or (driver.client_id if driver else None)
        if carrier_id is None:
            logger.info(
                "conversation_analysis_skip_no_carrier",
                conversation_id=conversation_id,
                contact_id=conversation.contact_id,
            )
            return

        # When task creation is disabled the pass only produces a driver
        # summary, so a non-driver conversation has nothing to do — skip before
        # spending any LLM tokens. (The listener already filters this; re-check
        # here in case the toggle flipped during the debounce window, and so a
        # Celery retry stays correct.)
        tasks_enabled = conversation.ai_task_creation_enabled
        if not tasks_enabled and driver is None:
            logger.info(
                "conversation_analysis_skip_disabled_no_driver",
                conversation_id=conversation_id,
            )
            return

        # The prior summary is both context and the high-water mark: only
        # messages newer than it are "new" content to analyse.
        prior_activity = (
            await self._latest_prior_summary_activity(driver.id) if driver else None
        )
        prior_summary = prior_activity.description if prior_activity else None
        since = prior_activity.created_at if prior_activity else None

        messages = await self._load_new_messages(conversation_id, since)
        if not messages:
            logger.info(
                "conversation_analysis_skip_no_new_messages",
                conversation_id=conversation_id,
            )
            return

        # Voice messages are listened to before the transcript is built from
        # them; until then each one reads as the word "Voice message". Those
        # the window above left out are listened to and flagged as well, but
        # not read into the prompt.
        voice_messages = [
            *await self._load_voice_backlog(conversation_id, messages),
            *messages,
        ]
        voice_processed = await voice_transcription.ensure_transcribed(
            self.db,
            voice_messages,
            carrier_id=carrier_id,
            conversation=conversation,
            driver_id=driver.id if driver else None,
        )

        # --- Voice reviews: a task per voice message Molly could not follow.
        # Not the model's to decide — it cannot judge a recording nobody could
        # hear — and raised ahead of every early return below and of the model
        # call, so neither an empty window nor a failing model can cost one.
        voice_reviews = 0
        if tasks_enabled:
            voice_reviews = await self._raise_voice_reviews(
                conversation=conversation,
                carrier_id=carrier_id,
                driver=driver,
                contact=contact,
                messages=voice_messages,
            )

        transcript = self._build_transcript(messages, contact, driver)
        if not transcript.strip():
            logger.info(
                "conversation_analysis_skip_empty_transcript",
                conversation_id=conversation_id,
            )
            return

        # Task-only context (existing tasks, entity roster, member assignees) is
        # built only when task creation is enabled — the summary-only run does
        # not use it, so loading it would be wasted DB work and prompt tokens.
        prior_tasks = _NO_PRIOR_AI_TASKS
        entity_context = ""
        members_summary = ""
        carrier_memories_summary = ""
        carrier_mem_keys: set[str] = set()
        member_ids: set[int] = set()
        conversation_assignee_id: int | None = None
        deps: AnalysisDeps | None = None
        if tasks_enabled:
            prior_tasks = await self._load_prior_ai_tasks(
                conversation_id, carrier_id, since=messages[0].created_at
            )
            entity_context = await self._build_entity_context(carrier_id, driver)
            members, conversation_assignee_id = await self._load_assignee_pool(
                conversation, carrier_id
            )
            members_summary = self._format_members_context(members)
            member_ids = {m.id for m in members}
            (
                carrier_mem_keys,
                carrier_memories_summary,
            ) = await self._load_carrier_memories(carrier_id)
            deps = AnalysisDeps(
                list_drivers=partial(self._format_driver_roster, carrier_id),
                list_candidates=partial(self._format_candidate_roster, carrier_id),
            )

        conversation_kind = self._conversation_kind(conversation)

        try:
            output, usage = await analyse_conversation(
                transcript=transcript,
                prior_summary=prior_summary,
                existing_tasks_summary=prior_tasks.open_summary,
                closed_tasks_summary=prior_tasks.closed_summary,
                entity_context=entity_context,
                members_summary=members_summary,
                deps=deps,
                today=datetime.now(UTC).date(),
                tasks_enabled=tasks_enabled,
                conversation_kind=conversation_kind,
                carrier_memories_summary=carrier_memories_summary,
            )
        except Exception:
            logger.exception(
                "conversation_analysis_generation_failed",
                conversation_id=conversation_id,
                carrier_id=carrier_id,
            )
            raise

        trigger_message = self._resolve_trigger(messages, trigger_message_id)

        # --- Summary half: only for driver-linked, significant conversations.
        activity: CandidateActivity | None = None
        if driver and output.is_significant:
            activity = await self._record_activity(
                driver=driver,
                conversation=conversation,
                trigger_message=trigger_message,
                output=output,
            )
        elif driver:
            logger.info(
                "conversation_analysis_summary_not_significant",
                conversation_id=conversation_id,
                driver_id=driver.id,
                reason=output.reason_skipped,
            )

        # --- Task half: persist at most ONE task per run. Multiple actionable
        # items in the content are folded into that task's subtasks by the model.
        # When task creation is disabled the summary-only run returns task=None,
        # so there is nothing to persist here — the suppression is enforced at
        # the model layer (lean prompt, no task output) rather than discarded
        # after the fact.
        message_by_id = {m.id: m for m in messages}
        created_count = 0
        assigned_to: int | None = None
        skipped_group_unassignable = False
        proposed = output.task
        if proposed is not None:
            key = _task_key(conversation_id, proposed.dedup_key)
            if key and key in prior_tasks.open_keys:
                logger.info(
                    "conversation_analysis_skip_duplicate_task",
                    conversation_id=conversation_id,
                    dedup_key=key,
                )
            elif key and key in prior_tasks.closed_keys:
                logger.info(
                    "conversation_analysis_skip_closed_task",
                    conversation_id=conversation_id,
                    dedup_key=key,
                )
            else:
                assigned_to = self._resolve_assignee(
                    proposed.assignee_id,
                    member_ids=member_ids,
                    conversation_assignee_id=conversation_assignee_id,
                    conversation_kind=conversation_kind,
                    conversation_id=conversation_id,
                )
                # Group channels: drop a task whose owner is ambiguous rather
                # than persist a guessed one (see _owner_ambiguous).
                if self._owner_ambiguous(assigned_to, member_ids, conversation_kind):
                    skipped_group_unassignable = True
                    logger.info(
                        "conversation_analysis_skip_group_task_no_assignee",
                        conversation_id=conversation_id,
                        dedup_key=key,
                    )
                else:
                    task = await self._persist_task(
                        conversation=conversation,
                        carrier_id=carrier_id,
                        proposed=proposed,
                        dedup_key=key,
                        assignee_id=assigned_to,
                        message_by_id=message_by_id,
                    )
                    if task is not None:
                        created_count += 1

        # --- Resolution half: auto-close open AI tasks the model marked done.
        closed_count = await self._close_resolved_tasks(
            conversation_id=conversation_id,
            carrier_id=carrier_id,
            resolved_keys=output.resolved_dedup_keys,
        )

        # --- Knowledge half: apply the carrier-knowledge create/update/delete
        # operations. Carrier-scoped; independent of the task/summary halves.
        mem_created, mem_updated, mem_deleted = await self._apply_memory_ops(
            carrier_id=carrier_id,
            ops=output.memory_ops,
            conversation=conversation,
            existing_keys=carrier_mem_keys,
        )
        mem_changed = mem_created + mem_updated + mem_deleted

        # One call, one usage record (under the conversation-analysis category).
        await self._track_usage(
            conversation=conversation,
            carrier_id=carrier_id,
            driver=driver,
            trigger_message=trigger_message,
            usage=usage,
        )

        tasks_created = created_count + voice_reviews
        if (
            activity is not None
            or tasks_created
            or closed_count
            or mem_changed
            or voice_processed
        ):
            await self._dispatch_updated(
                conversation=conversation,
                carrier_id=carrier_id,
                driver=driver,
                activity=activity,
                created_count=tasks_created,
                closed_count=closed_count,
                memories_changed=mem_changed,
                voice_messages_processed=voice_processed,
            )

        logger.info(
            "conversation_analysis_processed",
            conversation_id=conversation_id,
            carrier_id=carrier_id,
            driver_id=driver.id if driver else None,
            conversation_kind=conversation_kind,
            summary_added=activity is not None,
            proposed_tasks=1 if output.task is not None else 0,
            # The model's own verdict, apart from what became of it: true
            # beside tasks_created=0 is a task it judged due and none was made.
            task_warranted=output.task_warranted,
            tasks_created=created_count,
            voice_messages_processed=voice_processed,
            voice_reviews_raised=voice_reviews,
            tasks_closed=closed_count,
            skipped_group_unassignable=skipped_group_unassignable,
            task_assignee_id=assigned_to,
            member_count=len(member_ids),
            # The model's own explanation of what it found / why nothing was
            # created — the key signal when proposed_tasks=0 (model declined vs.
            # already covered by an existing task).
            task_reasoning=output.reasoning,
            existing_open_task_count=len(prior_tasks.open_keys),
            messages_analysed=len(messages),
            memories_created=mem_created,
            memories_updated=mem_updated,
            memories_deleted=mem_deleted,
            proposed_memory_ops=len(output.memory_ops),
        )

    async def _resolve_driver(self, contact: UcContact | None) -> Driver | None:
        if not contact or contact.driver_id is None:
            return None
        return await Driver.find(self.db, contact.driver_id)

    @staticmethod
    def _conversation_kind(conversation: UcConversation) -> str:
        """Classify a conversation as ``"direct"`` or ``"group"`` for assignment.

        Group = a Telegram group/supergroup/broadcast channel (many participants,
        ambiguous ownership). Everything else — SMS, email, voice call, and a
        private Telegram DM — is a direct one-to-one thread. The only reliable
        group marker on the conversation is ``telegram_chat_type`` (set by the
        Telegram ingest for group threads).
        """
        chat_type = (conversation.telegram_chat_type or "").lower()
        if chat_type in _GROUP_TELEGRAM_CHAT_TYPES:
            return "group"
        return "direct"

    async def _load_new_messages(
        self, conversation_id: int, since: datetime | None
    ) -> list[UcMessage]:
        """Fetch conversation messages newer than ``since``, oldest first.

        Both incoming (contact → carrier) and outgoing (operator → contact)
        messages count as new content: an operator reply can carry a commitment
        that becomes a task, so it is analysed too. System ``activity`` markers
        are excluded. When there is no prior summary (``since is None``) we fall
        back to the last ``MAX_MESSAGES_FOR_PROMPT`` messages so a
        never-summarised conversation still gets a bounded transcript.
        """
        stmt = (
            select(UcMessage)
            .where(UcMessage.conversation_id == conversation_id)
            .where(UcMessage.message_type != "activity")
        )
        if since is not None:
            stmt = stmt.where(UcMessage.created_at > since)
        stmt = stmt.order_by(desc(UcMessage.created_at), desc(UcMessage.id)).limit(
            MAX_MESSAGES_FOR_PROMPT
        )
        result = await self.db.exec(stmt)
        newest_first = list(result.all())
        return list(reversed(newest_first))

    async def _load_voice_backlog(
        self, conversation_id: int, window: Sequence[UcMessage]
    ) -> list[UcMessage]:
        """Recent messages that can carry a recording outside *window*, oldest first.

        Returned whether or not they have been dealt with: listening and raising
        a review both skip a message already done, so what is left to do is
        decided there rather than guessed at here.
        """
        in_window = {m.id for m in window}
        result = await self.db.exec(
            select(UcMessage)
            .where(UcMessage.conversation_id == conversation_id)
            .where(
                UcMessage.content_type.in_(  # type: ignore[attr-defined]
                    (ContentType.audio, ContentType.voice_call)
                )
            )
            .where(UcMessage.created_at > datetime.now(UTC) - VOICE_REVIEW_WINDOW)
            .order_by(desc(UcMessage.created_at), desc(UcMessage.id))
            .limit(MAX_VOICE_BACKLOG)
        )
        return [m for m in reversed(result.all()) if m.id not in in_window]

    def _resolve_trigger(
        self, messages: Sequence[UcMessage], trigger_message_id: int | None
    ) -> UcMessage:
        """Pick the message that fired the listener (or the newest fallback)."""
        if trigger_message_id is not None:
            for m in messages:
                if m.id == trigger_message_id:
                    return m
        return messages[-1]

    async def _latest_prior_summary_activity(
        self, driver_id: int
    ) -> CandidateActivity | None:
        """Return the most recent conversation-summary activity, or None.

        Its ``description`` is the prior summary; its ``created_at`` is the
        high-water mark for selecting new incoming messages.
        """
        result = await self.db.exec(
            select(CandidateActivity)
            .where(CandidateActivity.driver_id == driver_id)
            .where(CandidateActivity.type == CONVERSATION_SUMMARY_ACTIVITY_TYPE)
            .order_by(desc(CandidateActivity.created_at), desc(CandidateActivity.id))
            .limit(1)
        )
        return result.first()

    async def _build_entity_context(
        self, carrier_id: int, driver: Driver | None
    ) -> str:
        """Build the small, always-relevant entity context for the prompt.

        Only the owning carrier and the conversation's own (default) linked
        driver/candidate go here — both are small and needed on nearly every
        run. The carrier's wider driver/candidate rosters are NOT inlined; the
        agent fetches them on demand via the ``list_carrier_drivers`` /
        ``list_carrier_candidates`` tools (see ``_format_driver_roster`` /
        ``_format_candidate_roster``), so a conversation that links nothing
        beyond the contact never pays for the roster.
        """
        sections: list[str] = []

        carrier = await Client.find(self.db, carrier_id)
        if carrier is not None:
            sections.append(
                f"Owning carrier: id={carrier.id}, name={carrier.name} "
                f"(link with linked_entity_type='carrier', "
                f"linked_entity_id={carrier.id})"
            )

        if driver is not None:
            entity_type = (
                "candidate" if driver.status in _CANDIDATE_STAGES else "driver"
            )
            name = f"{driver.first_name} {driver.last_name}".strip()
            sections.append(
                f"This conversation's contact is linked to {entity_type} "
                f"id={driver.id} ({name}). Prefer this entity when the message "
                f"refers to the contact generically ('the driver', 'you'); look "
                f"up the roster tools only when a different person is clearly "
                f"named."
            )

        return "\n\n".join(sections)

    async def _load_assignee_pool(
        self, conversation: UcConversation, carrier_id: int
    ) -> tuple[list[User], int | None]:
        """The people a task here may go to: members, and the conversation's assignee.

        Members are the carrier users actively working the conversation (anyone
        who sent an outgoing message, answered a call, or was added manually),
        in assignment order (oldest first), as ``list_member_user_ids`` yields
        them. The assignee is ``None`` when the conversation has none.

        Both are checked when they are written, not since: somebody who has left
        the carrier stays a member and can stay the assignee, and a task handed
        to them notifies them of the carrier's work and is seen by nobody it
        was meant for. So each counts only while they are still an active
        person at *carrier_id*.
        """
        member_ids = await list_member_user_ids(self.db, conversation.id)
        candidates = {*member_ids, conversation.assignee_id} - {None}
        if not candidates:
            return [], None
        result = await self.db.exec(
            select(User)
            .join(UserCarrierRole, UserCarrierRole.user_id == User.id)
            .where(UserCarrierRole.carrier_id == carrier_id)
            .where(User.id.in_(candidates))  # type: ignore[attr-defined]
            .where(User.is_active.is_(True))  # type: ignore[attr-defined]
            .where(not_service_account())
        )
        staff = {u.id: u for u in result.all()}
        members = [staff[uid] for uid in member_ids if uid in staff]
        assignee_id = conversation.assignee_id
        return members, assignee_id if assignee_id in staff else None

    @staticmethod
    def _format_members_context(members: Sequence[User]) -> str:
        """Format the member roster for the prompt — one line per staff user.

        Each line exposes the platform ``user_id`` the model copies into a task's
        ``assignee_id`` plus the name/email/role it matches against the message
        senders. Empty string when there are no members.
        """
        lines: list[str] = []
        for u in members:
            name = f"{u.first_name} {u.last_name or ''}".strip()
            bits = [f"user_id={u.id}", f"name={name}"]
            if u.email:
                bits.append(f"email={u.email}")
            if u.role:
                bits.append(f"role={u.role}")
            lines.append("- " + ", ".join(bits))
        return "\n".join(lines)

    def _resolve_assignee(
        self,
        proposed_id: int | None,
        *,
        member_ids: set[int],
        conversation_assignee_id: int | None,
        conversation_kind: str,
        conversation_id: int,
    ) -> int | None:
        """Pick the task's assignee, authoritatively constrained to members.

        The model proposes an assignee from the conversation's members; we honour
        it only when it really is one (guarding against a hallucinated id). When
        the model gives nothing usable, fall back to the conversation's own
        assignee if they are a member, then to the sole member when there is no
        ambiguity.

        Past the members, the conversation's own assignee owns the task in
        either kind, member or not: a person picked them for this thread. Both
        arrive already limited to people still at the carrier
        (``_load_assignee_pool``).

        Direct vs group policy (requirements 4–6):
        - ``direct`` (phone call, email, SMS, private Telegram): ALWAYS resolve an
          assignee when there is anyone to pick, falling back to a deterministic
          member pick. Only a conversation with no members and no assignee
          yields None.
        - ``group`` (Telegram group/supergroup/channel): return None rather than
          pick between several members; ``_owner_ambiguous`` then decides
          whether the task is dropped.
        """
        if proposed_id is not None and proposed_id in member_ids:
            return proposed_id
        if proposed_id is not None:
            logger.info(
                "conversation_analysis_assignee_not_member",
                conversation_id=conversation_id,
                proposed_assignee_id=proposed_id,
            )
        if conversation_assignee_id in member_ids:
            return conversation_assignee_id
        if len(member_ids) == 1:
            return next(iter(member_ids))
        if conversation_assignee_id is not None:
            return conversation_assignee_id

        # Direct conversations must always assign — reach past strict membership.
        if conversation_kind == "direct" and member_ids:
            # Deterministic best-effort pick (lowest user id) so retries are
            # stable; a 1:1 thread rarely has more than one member anyway.
            return min(member_ids)

        return None

    @staticmethod
    def _owner_ambiguous(
        assignee_id: int | None, member_ids: set[int], conversation_kind: str
    ) -> bool:
        """Whether a group task goes undone for want of an owner (requirement 6).

        Ambiguous means several staff members could own it and nothing picks
        one, so any pick would be a guess. A group with no member recorded is
        not that. Staff chatting from a Telegram account they never linked to
        the platform are not recorded, so a carrier whose staff all work that
        way has no members in any group, and dropping there dropped every
        task those groups raised. Such a task is created unassigned, where the
        carrier's owners and admins see it.
        """
        return conversation_kind == "group" and assignee_id is None and bool(member_ids)

    async def _format_driver_roster(self, carrier_id: int) -> str:
        """Tool body for ``list_carrier_drivers``: the carrier's active drivers.

        Returns one ``- id=..., name=..., ...`` line per driver, or a short
        sentinel when the carrier has none.
        """
        drivers = await self._list_roster(driver_service.list_for_client, carrier_id)
        if not drivers:
            return "(no active drivers in this carrier)"
        return "\n".join(self._format_roster_line(d) for d in drivers)

    async def _format_candidate_roster(self, carrier_id: int) -> str:
        """Tool body for ``list_carrier_candidates``: hiring-pipeline candidates.

        Returns one ``- id=..., name=..., ...`` line per candidate, or a short
        sentinel when the carrier has none.
        """
        candidates = await self._list_roster(hiring_service.list_for_client, carrier_id)
        if not candidates:
            return "(no hiring-pipeline candidates in this carrier)"
        return "\n".join(self._format_roster_line(c) for c in candidates)

    async def _list_roster(self, list_fn, carrier_id: int) -> list[Driver]:
        """Run a ``*_service.list_for_client`` builder and return capped rows."""
        stmt = await list_fn(self.db, client_id=carrier_id)
        result = await self.db.exec(stmt.limit(_ROSTER_LIMIT + 1))
        rows = list(result.all())
        if len(rows) > _ROSTER_LIMIT:
            logger.info(
                "conversation_analysis_roster_truncated",
                carrier_id=carrier_id,
                limit=_ROSTER_LIMIT,
            )
            rows = rows[:_ROSTER_LIMIT]
        return rows

    @staticmethod
    def _format_roster_line(d: Driver) -> str:
        bits = [f"id={d.id}", f"name={d.first_name} {d.last_name}".rstrip()]
        if d.email:
            bits.append(f"email={d.email}")
        if d.phone:
            bits.append(f"phone={d.phone}")
        bits.append(f"stage={d.status}")
        return "- " + ", ".join(bits)

    async def _load_prior_ai_tasks(
        self, conversation_id: int, carrier_id: int, *, since: datetime
    ) -> _PriorAiTasks:
        """This conversation's earlier AI tasks: the open ones, and those closed.

        Open tasks are what the model must not duplicate. Closed ones are the
        tasks done, removed or deleted that were created no earlier than
        *since*, the oldest message this pass reads, and so may have come from
        those very messages. A pass re-reads a conversation's recent messages
        whatever earlier passes made of them — every pass, where no summary
        bounds the window — so without these a task somebody finished or
        deleted comes back on the next message in the thread.

        A deleted task leaves no row: its key is read off the ``task.deleted``
        entry the delete route records.
        """
        base = (
            select(Task)
            .where(Task.source_conversation_id == conversation_id)
            .where(Task.created_source == TaskCreatedSource.ai_agent)
            .order_by(desc(Task.created_at))
        )
        is_open = Task.status.in_(_OPEN_STATUSES)  # type: ignore[attr-defined]
        open_tasks = (await self.db.exec(base.where(is_open))).all()
        closed_tasks = (
            await self.db.exec(base.where(~is_open).where(Task.created_at >= since))
        ).all()
        origin = AuditLog.metadata_["source_conversation_id"]  # type: ignore[index]
        deletions = (
            await self.db.exec(
                select(AuditLog)
                .where(AuditLog.client_id == carrier_id)
                .where(AuditLog.action == "task.deleted")
                .where(AuditLog.created_at >= since)
                .where(origin.as_integer() == conversation_id)
                .order_by(desc(AuditLog.created_at))
            )
        ).all()

        open_keys, open_lines = self._list_tasks(conversation_id, open_tasks)
        closed_keys, closed_lines = self._list_tasks(
            conversation_id, closed_tasks, closed=True
        )
        for entry in deletions:
            meta = entry.metadata_ or {}
            key = _task_key(conversation_id, meta.get("ai_dedup_key"))
            if not key:
                continue
            closed_keys.add(key)
            if len(closed_lines) < MAX_EXISTING_TASKS_FOR_PROMPT:
                closed_lines.append(
                    f"- (key={_task_slug(conversation_id, key)}) "
                    f"{meta.get('title') or ''} — deleted {_stamp(entry.created_at)}"
                )
        return _PriorAiTasks(
            open_keys, "\n".join(open_lines), closed_keys, "\n".join(closed_lines)
        )

    @staticmethod
    def _list_tasks(
        conversation_id: int, tasks: Sequence[Task], *, closed: bool = False
    ) -> tuple[set[str], list[str]]:
        """``(keys, prompt lines)`` for *tasks*, newest first.

        Every key is kept for dedup; only the newest few are listed, to bound
        the prompt. A *closed* task's line ends with its status and when.
        """
        keys: set[str] = set()
        lines: list[str] = []
        for t in tasks:
            key = _task_key(conversation_id, t.ai_dedup_key)
            if key:
                keys.add(key)
            if len(lines) >= MAX_EXISTING_TASKS_FOR_PROMPT:
                continue
            entity = (
                f" [{t.linked_entity_type} #{t.linked_entity_id}]"
                if t.linked_entity_type
                else ""
            )
            slug = _task_slug(conversation_id, key) or "none"
            line = f"- (key={slug}) {t.title}{entity}"
            if closed:
                closed_at = t.completed_at or t.updated_at
                line += f" — {t.status.value} {_stamp(closed_at)}"
            lines.append(line)
        return keys, lines

    async def _load_carrier_memories(self, carrier_id: int) -> tuple[set[str], str]:
        """Return ``(existing_keys, prompt_summary)`` for the carrier's knowledge.

        Lists up to ``MAX_CARRIER_MEMORIES_FOR_PROMPT`` facts (newest first) as
        ``- (key=...) [category] content`` lines so the model can update or delete
        them by key and avoid recreating duplicates. ``existing_keys`` holds the
        normalized keys of keyed facts so the consumer can classify a subsequent
        op as create vs update without an extra query.
        """
        memories = await carrier_memory_service.list_carrier_memories(
            self.db, carrier_id, limit=MAX_CARRIER_MEMORIES_FOR_PROMPT
        )
        keys: set[str] = set()
        lines: list[str] = []
        for m in memories:
            key = self._normalize_key(m.memory_key)
            if key:
                keys.add(key)
            lines.append(self._format_carrier_memory_line(m))
        return keys, "\n".join(lines)

    @staticmethod
    def _format_carrier_memory_line(m: CarrierMemory) -> str:
        key = m.memory_key or "none"
        return f"- (key={key}) [{m.category.value}] {m.content}"

    async def _apply_memory_ops(
        self,
        *,
        carrier_id: int,
        ops: Sequence[ProposedMemoryOp],
        conversation: UcConversation,
        existing_keys: set[str],
    ) -> tuple[int, int, int]:
        """Apply the model's carrier-knowledge operations.

        Returns ``(created, updated, deleted)``. Each op is best-effort — a
        failure is logged and the remaining ops still apply. Ops beyond
        ``MAX_MEMORY_OPS`` are dropped (logged) to bound cost. create vs update
        is classified against ``existing_keys`` (the keys loaded before the run),
        updated in place so repeated ops on the same key stay consistent.
        """
        if not ops:
            return 0, 0, 0
        if len(ops) > MAX_MEMORY_OPS:
            logger.info(
                "conversation_analysis_memory_ops_capped",
                conversation_id=conversation.id,
                proposed=len(ops),
                cap=MAX_MEMORY_OPS,
            )
            ops = list(ops)[:MAX_MEMORY_OPS]

        seen = set(existing_keys)
        created = updated = deleted = 0
        for op in ops:
            key = self._normalize_key(op.memory_key)
            if not key:
                continue
            try:
                if op.action == "delete":
                    if await carrier_memory_service.delete_carrier_memory_by_key(
                        self.db, carrier_id, key
                    ):
                        deleted += 1
                        seen.discard(key)
                    continue
                # create / update — both require content.
                content = (op.content or "").strip()
                if not content:
                    logger.info(
                        "conversation_analysis_memory_op_no_content",
                        conversation_id=conversation.id,
                        action=op.action,
                        memory_key=key,
                    )
                    continue
                await carrier_memory_service.upsert_carrier_memory_by_key(
                    self.db,
                    carrier_id,
                    key,
                    content,
                    op.category,
                    source=CarrierMemorySource.ai_agent,
                    source_conversation_id=conversation.id,
                )
                if key in seen:
                    updated += 1
                else:
                    created += 1
                    seen.add(key)
            except Exception:
                logger.warning(
                    "conversation_analysis_memory_op_failed",
                    conversation_id=conversation.id,
                    action=op.action,
                    memory_key=key,
                    exc_info=True,
                )

        if created or updated or deleted:
            logger.info(
                "conversation_analysis_memories_applied",
                conversation_id=conversation.id,
                carrier_id=carrier_id,
                created=created,
                updated=updated,
                deleted=deleted,
            )
        return created, updated, deleted

    async def _close_resolved_tasks(
        self,
        *,
        conversation_id: int,
        carrier_id: int,
        resolved_keys: Sequence[str],
    ) -> int:
        """Auto-close open AI tasks the model flagged as resolved (trigger b).

        Matches each returned ``dedup_key`` against this conversation's open AI
        tasks, marks the matches ``done`` (auto-closing their open subtasks,
        Linear-style), and records an AI-actor ``task.ai_completed`` history entry
        so the timeline reads "Molly (AI Assistant) closed this task". Returns how
        many tasks were closed. Unknown keys are ignored.
        """
        wanted = {_task_key(conversation_id, k) for k in resolved_keys} - {""}
        if not wanted:
            return 0

        result = await self.db.exec(
            select(Task)
            .where(Task.source_conversation_id == conversation_id)
            .where(Task.created_source == TaskCreatedSource.ai_agent)
            .where(Task.status.in_(_OPEN_STATUSES))  # type: ignore[attr-defined]
        )
        now = datetime.now(UTC)
        closed = 0
        for task in result.all():
            if _task_key(conversation_id, task.ai_dedup_key) not in wanted:
                continue
            # Somebody has to listen to the recording: a later message that
            # seems to cover it is not evidence that anyone did.
            if voice_transcription.is_review_task_key(task.ai_dedup_key):
                logger.info(
                    "conversation_analysis_voice_review_not_autoclosed",
                    conversation_id=conversation_id,
                    task_id=task.id,
                )
                continue
            # An orientation or road test is over when its result is recorded;
            # the driver confirming it is not that. The task is listed to the
            # model so that it is not filed twice, never so it can be closed.
            if is_appointment_task_key(task.ai_dedup_key):
                logger.info(
                    "conversation_analysis_appointment_task_not_autoclosed",
                    conversation_id=conversation_id,
                    task_id=task.id,
                )
                continue
            task.status = TaskStatus.done
            task.completed_at = now
            task.completed_by = None
            await task.save(self.db)

            # Auto-close remaining open subtasks to match the endpoint's behaviour.
            sub_result = await self.db.exec(
                select(Subtask).where(
                    Subtask.task_id == task.id,
                    Subtask.is_completed == False,  # noqa: E712
                )
            )
            for subtask in sub_result.all():
                subtask.is_completed = True
                subtask.completed_at = now
                await subtask.save(self.db)

            try:
                await audit_service.record(
                    self.db,
                    actor=None,
                    actor_name=_AI_ACTOR_NAME,
                    action="task.ai_completed",
                    target_type="task",
                    target_id=task.id,
                    client_id=carrier_id,
                    metadata={
                        "dedup_key": task.ai_dedup_key,
                        "reason": "ai_detected_resolution",
                    },
                )
            except Exception:
                logger.warning(
                    "conversation_analysis_task_close_audit_failed",
                    task_id=task.id,
                    exc_info=True,
                )
            closed += 1

        if closed:
            logger.info(
                "conversation_analysis_tasks_autoclosed",
                conversation_id=conversation_id,
                closed=closed,
            )
        return closed

    async def _raise_voice_reviews(
        self,
        *,
        conversation: UcConversation,
        carrier_id: int,
        driver: Driver | None,
        contact: UcContact | None,
        messages: Sequence[UcMessage],
    ) -> int:
        """Raise a task for each incoming recording Molly could not follow.

        One task per message, pointing at it, so a person can go straight to
        the recording. A message that may be about safety is filed under the
        safety module as urgent. Only recordings inside VOICE_REVIEW_WINDOW
        qualify. Returns how many tasks were created.

        Raised once per message, ever: the task id is stamped on the message's
        transcription record, and a stamped message is skipped. The task's own
        key cannot carry that — it is released when the task closes, and a
        group thread re-reads its last twelve messages on every pass, so a
        review somebody finished would be raised again on the next message.

        Assigned like any other task here, with one exception to the group
        rule. A group task whose owner is ambiguous is dropped, because a group
        is where Molly would otherwise file every passing remark as work. That
        is the right trade for an unclear message and the wrong one for a
        possible accident: a safety review is raised unassigned rather than
        not at all.
        """
        cutoff = datetime.now(UTC) - VOICE_REVIEW_WINDOW
        owed = [
            (m, record)
            for m in messages
            if m.message_type == "incoming"
            and _as_utc(m.created_at) > cutoff
            and (record := voice_transcription.transcription_of(m)) is not None
            and voice_transcription.needs_review(record)
            and record.get("review_task_id") is None
        ]
        if not owed:
            return 0

        # Loaded here: the caller loads members further down, behind early
        # returns this step must not wait on.
        members, conversation_assignee_id = await self._load_assignee_pool(
            conversation, carrier_id
        )
        member_ids = {u.id for u in members}
        conversation_kind = self._conversation_kind(conversation)
        default_name = self._default_sender_name(contact, driver)
        raised = 0
        for m, record in owed:
            safety = bool(record.get("safety_concern"))
            assignee_id = self._resolve_assignee(
                None,
                member_ids=member_ids,
                conversation_assignee_id=conversation_assignee_id,
                conversation_kind=conversation_kind,
                conversation_id=conversation.id,
            )
            if (
                self._owner_ambiguous(assignee_id, member_ids, conversation_kind)
                and not safety
            ):
                logger.info(
                    "conversation_analysis_skip_voice_review_no_assignee",
                    conversation_id=conversation.id,
                    message_id=m.id,
                )
                continue

            sender = m.sender_name or default_name
            noun = voice_transcription.voice_noun(m)
            where = self._chat_label(conversation, conversation_kind)
            due_days = VOICE_SAFETY_REVIEW_DUE_DAYS if safety else VOICE_REVIEW_DUE_DAYS
            linked_type, linked_id = self._driver_link(driver)
            task, created = await agent_task_service.create_or_touch(
                self.db,
                client_id=carrier_id,
                dedup_key=voice_transcription.review_task_key(m.id),
                title=self._voice_review_title(sender, noun, where, safety=safety),
                description=self._voice_review_description(
                    record, sender=sender, noun=noun, where=where, message=m
                ),
                module="safety" if safety else "unifiedchat",
                priority=TaskPriority.urgent if safety else TaskPriority.normal,
                due_date=datetime.now(UTC).date() + timedelta(days=due_days),
                linked_entity_type=linked_type,
                linked_entity_id=linked_id,
                assignee_ids=[assignee_id] if assignee_id is not None else [],
                source_row=f"uc_message:{m.id}",
            )
            # ``create_or_touch`` takes no origin, and the origin is the point:
            # without it the task has no way back to the recording. Set on a
            # task found rather than created too, which repairs one whose run
            # stopped between the two commits. Committed with the stamp.
            task.source_conversation_id = conversation.id
            task.source_message_id = m.id
            self.db.add(task)
            await voice_transcription.write_transcription(
                self.db, m, {**record, "review_task_id": task.id}
            )
            if not created:
                continue
            raised += 1
            logger.info(
                "conversation_analysis_voice_review_raised",
                conversation_id=conversation.id,
                message_id=m.id,
                task_id=task.id,
                safety_concern=safety,
                status=record.get("status"),
                clarity=record.get("clarity"),
                assignee_id=assignee_id,
            )
            if assignee_id is not None:
                await self._notify_assigned(task, carrier_id, assignee_id)
        return raised

    @staticmethod
    def _chat_label(conversation: UcConversation, conversation_kind: str) -> str | None:
        """The group's name, which is how people know which chat to open."""
        if conversation_kind == "group":
            return conversation.telegram_chat_title or None
        return None

    @staticmethod
    def _driver_link(driver: Driver | None) -> tuple[str | None, int | None]:
        if driver is None:
            return None, None
        if driver.status in _CANDIDATE_STAGES:
            return "candidate", driver.id
        return "driver", driver.id

    @staticmethod
    def _voice_review_title(
        sender: str, noun: str, where: str | None, *, safety: bool
    ) -> str:
        in_chat = f" in {where}" if where else ""
        if safety:
            return f"Possible safety issue: listen to {sender}'s {noun}{in_chat}"
        return f"Listen to {sender}'s {noun}{in_chat}"

    @staticmethod
    def _voice_review_description(
        record: dict,
        *,
        sender: str,
        noun: str,
        where: str | None,
        message: UcMessage,
    ) -> str:
        if record.get("status") == "transcribed":
            lead = (
                f"Molly could not understand this {noun} clearly. Someone needs "
                "to listen to it."
            )
        else:
            lead = (
                f"Molly could not process this {noun}, so she does not know what "
                "it says. Someone needs to listen to it."
            )
        lines = [lead, "", f"From: {sender}"]
        if where:
            lines.append(f"Chat: {where}")
        lines.append(f"Sent: {_as_utc(message.created_at):%Y-%m-%d %H:%M} UTC")
        if record.get("language"):
            lines.append(f"Language: {record['language']}")
        if record.get("transcript"):
            lines.append(f'Molly made out: "{record["transcript"]}"')
        if record.get("english_summary"):
            lines.append(f"Possible meaning: {record['english_summary']}")
        if record.get("safety_concern"):
            note = record.get("safety_note") or "no detail given"
            lines.append(f"Possible safety concern: {note}")
        return "\n".join(lines)

    async def _notify_assigned(
        self, task: Task, carrier_id: int, assignee_id: int
    ) -> None:
        """Tell the assignee Molly gave them a task — best-effort."""
        try:
            await notification_service.notify_task_assigned(
                client_id=carrier_id,
                task_id=task.id,
                # ``entity_name`` is VARCHAR(255); task titles allow 500.
                task_title=task.title[:255],
                assignee_id=assignee_id,
                assigner_name=_AI_ACTOR_NAME,
                db=self.db,
            )
            await self.db.commit()
        except Exception:
            logger.warning(
                "conversation_analysis_task_assigned_notify_failed",
                task_id=task.id,
                assignee_id=assignee_id,
                exc_info=True,
            )

    def _build_transcript(
        self,
        messages: Sequence[UcMessage],
        contact: UcContact | None,
        driver: Driver | None,
    ) -> str:
        lines: list[str] = []
        default_name = self._default_sender_name(contact, driver)
        for m in messages:
            content = self._extract_content(m).strip()
            attachment_marker = self._attachment_marker(m)
            if not content and not attachment_marker:
                continue
            channel = m.channel_type or "unknown"
            direction = m.message_type or "unknown"
            sender = self._sender_label(m, default_name)
            ts = m.created_at.isoformat() if m.created_at else "?"
            body = content or "(no text)"
            suffix = f" {attachment_marker}" if attachment_marker else ""
            lines.append(
                f"[{channel}] [{direction}] [{ts}] (msg={m.id}) "
                f"{sender}: {body}{suffix}"
            )
        return "\n".join(lines)

    def _default_sender_name(
        self, contact: UcContact | None, driver: Driver | None
    ) -> str:
        if driver:
            name = f"{driver.first_name} {driver.last_name}".strip()
            if name:
                return name
        if contact and contact.name:
            return contact.name
        return "contact"

    def _extract_content(self, m: UcMessage) -> str:
        """The body text of one message as the transcript should carry it.

        Email replies are de-quoted: the transcript already lists every earlier
        message on its own line, so leaving the quoted chain in makes each
        message repeat the ones before it — six real messages arrive as one
        matter told six times, and the agent starts reasoning about copies.
        """
        voice = voice_transcription.transcription_of(m)
        if m.content_type == "voice_call":
            data = (m.content_attributes or {}).get("data") or {}
            transcript = data.get("transcript") or {}
            dialogue = (transcript.get("dialogue") or "").strip()
            if dialogue:
                return f"(call transcript)\n{dialogue}"
            # A missed call has no dialogue; the voicemail left on it may.
            if voice is not None:
                return voice_transcription.transcript_text(
                    voice, voice_transcription.voice_noun(m)
                )
            return ""
        if voice is not None:
            heard = voice_transcription.transcript_text(
                voice, voice_transcription.voice_noun(m)
            )
            # A voice note's content is the ingest's stand-in label, which says
            # nothing the line does not; anything else there is kept.
            caption = (m.content or "").strip()
            if caption and caption.lower() not in _AUDIO_STAND_IN_LABELS:
                return f"{caption}\n{heard}"
            return heard
        return strip_quoted_reply(m.content or "")

    def _attachment_marker(self, m: UcMessage) -> str:
        """Build an ``[ATTACHMENTS ...]`` marker the agent can cite, or ''."""
        attrs = m.content_attributes or {}
        files: list[str] = []
        # Multi-file messages: email attachments carry ``attachment_id``; Telegram
        # albums (media groups) carry ``telegram_file_id`` per item.
        for att in attrs.get("attachments") or []:
            ref = att.get("attachment_id") or att.get("telegram_file_id")
            name = att.get("filename") or att.get("file_name") or "file"
            if ref:
                files.append(f"{name}(ref={ref})")
        # Telegram single-file message.
        tg_ref = attrs.get("telegram_file_id")
        if tg_ref:
            name = attrs.get("file_name") or "file"
            files.append(f"{name}(ref={tg_ref})")
        if not files:
            return ""
        return f"[ATTACHMENTS msg={m.id} files={', '.join(files)}]"

    def _sender_label(self, m: UcMessage, default_name: str) -> str:
        if m.message_type == "incoming":
            return m.sender_name or default_name
        if m.message_type == "outgoing":
            base = m.sender_name or "operator"
            # Tag the staff sender with their platform user_id so the model can
            # map an outgoing message to a conversation member when choosing the
            # task's assignee.
            if m.sender_id is not None:
                return f"{base} (staff user_id={m.sender_id})"
            return base
        return m.sender_name or m.message_type or "system"

    @staticmethod
    def _normalize_key(key: str | None) -> str:
        return (key or "").strip().lower()

    async def _record_activity(
        self,
        *,
        driver: Driver,
        conversation: UcConversation,
        trigger_message: UcMessage,
        output: ConversationAnalysisOutput,
    ) -> CandidateActivity:
        activity = CandidateActivity(
            driver_id=driver.id,
            type=CONVERSATION_SUMMARY_ACTIVITY_TYPE,
            description=output.summary or "",
            metadata_={
                "conversation_id": conversation.id,
                "message_id": trigger_message.id,
                "channel_type": trigger_message.channel_type,
                "topics": list(output.topics),
                "model_spec": "google:gemini-2.5-flash",
            },
            actor_id=None,
        )
        await activity.save(self.db)
        return activity

    async def _persist_task(
        self,
        *,
        conversation: UcConversation,
        carrier_id: int,
        proposed: ProposedTask,
        dedup_key: str,
        assignee_id: int | None,
        message_by_id: dict[int, UcMessage],
    ) -> Task | None:
        """Create the proposed task; ``None`` when a concurrent pass got there first."""
        conversation_id = conversation.id
        # AI tasks always carry a deadline — fall back to a near-term default
        # when the model could not derive one from the conversation.
        due_date = proposed.due_date or (
            datetime.now(UTC).date() + timedelta(days=DEFAULT_AI_TASK_DUE_DAYS)
        )
        # The model names the message by id, and it can name one it was never
        # shown — another thread's, or none at all, which the foreign key
        # rejects and fails the run. Only a message this run read is kept.
        source_message_id = proposed.source_message_id
        if source_message_id is not None and source_message_id not in message_by_id:
            logger.info(
                "conversation_analysis_source_message_not_in_batch",
                conversation_id=conversation_id,
                proposed_source_message_id=source_message_id,
            )
            source_message_id = None
        task = Task(
            client_id=carrier_id,
            title=proposed.title,
            description=proposed.description,
            notes=proposed.notes,
            priority=proposed.priority,
            status=TaskStatus.todo,
            due_date=due_date,
            module="unifiedchat",
            linked_entity_type=proposed.linked_entity_type,
            linked_entity_id=proposed.linked_entity_id,
            assignee_ids=[assignee_id] if assignee_id is not None else [],
            created_by=None,
            created_source=TaskCreatedSource.ai_agent,
            source_conversation_id=conversation_id,
            source_message_id=source_message_id,
            ai_dedup_key=dedup_key or None,
        )
        # The key is scoped to this conversation, so the only open task that
        # can already hold it is one a concurrent pass over the same messages
        # just created: that is this task, and the loser skips it.
        await self.db.flush()
        try:
            async with self.db.begin_nested():
                self.db.add(task)
                await self.db.flush()
        except IntegrityError:
            holder = await self._open_ai_task_with_key(carrier_id, dedup_key)
            if holder is None:
                raise
            logger.info(
                "conversation_analysis_task_lost_race",
                conversation_id=conversation_id,
                dedup_key=dedup_key,
                task_id=holder,
            )
            return None
        await self.db.commit()
        await self.db.refresh(task)

        # Record provenance in the task history so it reads "Molly (AI Assistant)
        # created this task". Best-effort — a history write must not fail the run.
        try:
            await audit_service.record(
                self.db,
                actor=None,
                actor_name=_AI_ACTOR_NAME,
                action="task.created",
                target_type="task",
                target_id=task.id,
                client_id=carrier_id,
                metadata={
                    "source_conversation_id": conversation_id,
                    "dedup_key": dedup_key or None,
                    "assignee_id": assignee_id,
                    "created_source": TaskCreatedSource.ai_agent.value,
                },
            )
        except Exception:
            logger.warning(
                "conversation_analysis_task_created_audit_failed",
                task_id=task.id,
                exc_info=True,
            )

        for idx, sub in enumerate(proposed.subtasks):
            subtask = Subtask(
                task_id=task.id,
                client_id=carrier_id,
                title=sub.title,
                sort_order=idx,
                created_by=None,
            )
            await subtask.save(self.db)

        for att in proposed.attachments:
            message = message_by_id.get(att.source_message_id)
            if message is None:
                logger.info(
                    "conversation_analysis_attachment_message_missing",
                    task_id=task.id,
                    source_message_id=att.source_message_id,
                )
                continue
            await attach_message_files_to_task(
                self.db,
                task=task,
                carrier_id=carrier_id,
                message=message,
                attachment_ref=att.attachment_ref,
            )

        # Molly picked the owner — without this the assignee has no way of
        # learning the task exists short of opening the board.
        if assignee_id is not None:
            await self._notify_assigned(task, carrier_id, assignee_id)

        return task

    async def _open_ai_task_with_key(
        self, carrier_id: int, dedup_key: str | None
    ) -> int | None:
        """Id of the carrier's open task holding *dedup_key*, if any."""
        if not dedup_key:
            return None
        result = await self.db.exec(
            select(Task.id)
            .where(Task.client_id == carrier_id)
            .where(Task.ai_dedup_key == dedup_key)
            .where(Task.status.in_(_OPEN_STATUSES))  # type: ignore[attr-defined]
        )
        return result.first()

    async def _track_usage(
        self,
        *,
        conversation: UcConversation,
        carrier_id: int,
        driver: Driver | None,
        trigger_message: UcMessage,
        usage: dict,
    ) -> None:
        try:
            await track_conversation_analysis_tokens(
                self.db,
                carrier_id=carrier_id,
                input_tokens=usage["input_tokens"],
                output_tokens=usage["output_tokens"],
                model_spec=usage["model_spec"],
                inbox_id=conversation.inbox_id,
                conversation_id=conversation.id,
                driver_id=driver.id if driver else None,
                message_id=trigger_message.id,
            )
        except Exception:
            logger.warning(
                "conversation_analysis_usage_track_failed",
                conversation_id=conversation.id,
                exc_info=True,
            )

    async def _dispatch_updated(
        self,
        *,
        conversation: UcConversation,
        carrier_id: int,
        driver: Driver | None,
        activity: CandidateActivity | None,
        created_count: int,
        closed_count: int = 0,
        memories_changed: int = 0,
        voice_messages_processed: int = 0,
    ) -> None:
        payload: dict = {
            "carrier_id": carrier_id,
            "conversation_id": conversation.id,
            "event": UcEventType.CONVERSATION_UPDATED.value,
        }
        if activity is not None:
            payload["driver_id"] = driver.id if driver else None
            payload["activity_id"] = activity.id
            payload["summary_added"] = True
        if created_count:
            payload["tasks_created"] = created_count
        if closed_count:
            payload["tasks_closed"] = closed_count
        if memories_changed:
            payload["memories_changed"] = memories_changed
        # What was heard — or that a recording could not be processed — is
        # written onto the messages themselves, so an open thread has to
        # refetch them to show it. Announced here rather than as
        # MESSAGE_UPDATED: that event re-schedules this analysis and the
        # autopilot triage, and neither has anything new to read.
        if voice_messages_processed:
            payload["voice_messages_processed"] = voice_messages_processed
        await self.dispatcher.dispatch(UcEventType.CONVERSATION_UPDATED, payload)
