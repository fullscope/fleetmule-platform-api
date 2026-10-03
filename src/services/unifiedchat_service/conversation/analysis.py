"""Tool-calling LLM helper that analyses a conversation in a single pass.

Pure helper — no DB writes and no event dispatch. Called by
``ConversationAnalysisService`` once it has loaded the conversation's message
history (with attachment markers and voice-call dialogue), the most-recent
prior summary, and the list of tasks already auto-created for the conversation.

It folds together what used to be two separate Gemini calls:

1. A current-status **summary** of a driver/candidate conversation (the model
   decides significance, returning ``is_significant=False`` for greetings,
   acknowledgements, and content already reflected in the prior summary).
2. A list of follow-up **tasks** for concrete, actionable work, with entities
   linked to platform ids. The owning carrier and the conversation's default
   linked driver/candidate are pre-resolved into the prompt (they are small and
   always relevant), but the carrier's full driver and candidate rosters are
   exposed as **tools** (``list_carrier_drivers`` / ``list_carrier_candidates``)
   that the model fetches on demand — so a greeting that needs no entity link
   never pulls the roster. Proposed tasks are de-duplicated against the tasks
   already created for the conversation.

The agent is capped at ``_MAX_AGENT_REQUESTS`` (3) model requests: the model
may fetch the rosters in a single step (both list tools at once) and must then
emit the structured output, with one request left over to send back an output
that said a task was warranted and carried none. This keeps the run short and
predictable — it can never loop through many tool rounds.

The caller supplies the prior summary, the open tasks and those closed or
deleted since the oldest message shown, the small entity context, the
roster-fetching callables (in ``AnalysisDeps``), and the conversation's
messages (incoming and outgoing) since the last summary — or its last few when
there is none, in which case every pass re-reads them.
The caller decides which half of the output to persist: the summary only when
the conversation is driver-linked, the tasks whenever there is an owning
carrier.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date
from typing import Literal

import structlog
from fleetmule_core.models.carrier_memory import CarrierMemoryCategory
from fleetmule_core.models.task import TaskPriority
from fleetmule_core.schemas.task import LinkedEntityType
from fleetmule_core.settings import get_settings
from pydantic import BaseModel, Field, ValidationError
from pydantic_ai import Agent, AgentRunResult, ModelRetry, RunContext, Tool
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import UsageLimits

logger = structlog.get_logger(__name__)


ANALYSIS_MODEL_SPEC = "gemini-2.5-flash"

# Gemini 429 retry configuration (mirrors src/workers/tasks/agent_runner.py).
_GEMINI_MAX_RETRIES = 1
_GEMINI_BACKOFF_BASE = 3

# Hard cap on the number of model requests per analysis run: request 1 may call
# the roster tools (offered on that request only), the next emits the structured
# output, and one more sends back an output that said a task was warranted and
# carried none (_require_warranted_task). That is every request a run needs; a
# model calling a tool it is no longer offered is what could still reach it.
_MAX_AGENT_REQUESTS = 3

# The name pydantic-ai gives the tool a structured output is returned through.
_OUTPUT_TOOL_NAME = "final_result"


@dataclass
class AnalysisDeps:
    """Per-run dependencies the roster tools call back into.

    The caller (``ConversationAnalysisService``) owns the DB session, so it
    supplies two zero-arg async callables that fetch + format the carrier's
    driver and candidate rosters. The agent invokes them lazily via the tools,
    so a conversation that needs no entity link never triggers a roster query.
    """

    list_drivers: Callable[[], Awaitable[str]]
    list_candidates: Callable[[], Awaitable[str]]


class ConversationAnalysisError(RuntimeError):
    """A model call failed during conversation analysis.

    Carries a deliberately compact, log-safe message. A Gemini 4xx echoes the
    ENTIRE request — i.e. the full LLM prompt (transcript, prior summary, known
    entities) — back inside ``ModelHTTPError.body``, and that body is part of
    the exception's message. Logging the raw error (or its traceback) would dump
    the whole prompt into the logs, so we wrap it in this error and never let the
    original surface.
    """


def _sanitize_model_error(exc: Exception) -> str:
    """Return a short, log-safe description of a model error.

    Pulls only the HTTP status and the provider's brief error message, dropping
    the response body/details that echo the full request prompt. Falls back to
    the exception class name — never ``str(exc)``, which includes the body for
    ``ModelHTTPError``.
    """
    parts: list[str] = []
    status = getattr(exc, "status_code", None)
    if status is not None:
        parts.append(f"status_code={status}")

    message: str | None = None
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            message = err.get("message") or err.get("status")
    if message is None:
        message = type(exc).__name__

    parts.append(str(message)[:300])
    return ", ".join(parts)


class ProposedSubtask(BaseModel):
    title: str = Field(description="Short, actionable checklist item.")


class ProposedTaskAttachment(BaseModel):
    source_message_id: int = Field(
        description=(
            "The message id (from the [ATTACHMENTS msg=...] marker in the "
            "transcript) that carries the file to attach."
        )
    )
    attachment_ref: str = Field(
        description=(
            "The exact attachment reference from the transcript marker — the "
            "email attachment_id or the telegram_file_id."
        )
    )


class ProposedTask(BaseModel):
    title: str = Field(description="Concise imperative task title.")
    description: str | None = Field(
        default=None,
        description=(
            "What needs to be done and why, grounded in the conversation. "
            "Name the person involved even if you could not resolve them to a "
            "platform entity."
        ),
    )
    notes: str | None = Field(
        default=None, description="Optional extra context or caveats."
    )
    due_date: date | None = Field(
        default=None,
        description=(
            "ISO 'YYYY-MM-DD'. ALWAYS set a due date. Derive it from explicit or "
            "relative dates in the conversation ('by Friday', 'tomorrow') using "
            "today's date; when the conversation implies no specific date, pick a "
            "sensible near-term default (about 3 business days out). Never leave "
            "this null."
        ),
    )
    priority: TaskPriority = Field(default=TaskPriority.normal)
    linked_entity_type: LinkedEntityType = Field(
        default=None,
        description=(
            "One of 'driver' (a hiring candidate is a driver too), 'carrier' — "
            "the kind of platform entity this task is about. Null if no entity "
            "could be resolved."
        ),
    )
    linked_entity_id: int | None = Field(
        default=None,
        description=(
            "The platform id of the linked entity, resolved via the search "
            "tools. Null if you could not confidently resolve one — never "
            "guess an id."
        ),
    )
    dedup_key: str = Field(
        description=(
            "A short, stable, normalized slug describing the task's intent "
            "(lowercase, hyphen-separated), e.g. 'upload-cdl-andrew-smith' or "
            "'schedule-road-test-jdoe'. Re-use the SAME slug for the same "
            "underlying work so it is never created twice."
        )
    )
    assignee_id: int | None = Field(
        default=None,
        description=(
            "The platform user_id of the conversation MEMBER who should own "
            "this task, chosen from the members list given in the prompt. Match "
            "on the message sender (its name and 'staff user_id=' tag) and the "
            "content to pick the staff person most responsible for the work. "
            "Null when there are no members or you genuinely cannot tell who "
            "should own it — NEVER guess an id, and only ever use a user_id that "
            "appears in the members list. A null assignee is never a reason to "
            "leave the task out."
        ),
    )
    subtasks: list[ProposedSubtask] = Field(default_factory=list)
    attachments: list[ProposedTaskAttachment] = Field(default_factory=list)
    source_message_id: int | None = Field(
        default=None,
        description="The message id that most directly motivates this task.",
    )


class ProposedMemoryOp(BaseModel):
    """One create/update/delete operation on the carrier's durable knowledge.

    Carrier knowledge = external facts about the carrier COMPANY that the
    platform does not already store as structured columns. Each fact is
    identified by a stable ``memory_key`` slug so it can be updated or deleted
    on a later run without knowing any numeric id.
    """

    action: Literal["create", "update", "delete"] = Field(
        description=(
            "'create' a new fact, 'update' the content of an existing fact with "
            "this memory_key, or 'delete' the fact with this memory_key when the "
            "conversation shows it is no longer true."
        )
    )
    memory_key: str = Field(
        description=(
            "A short, stable, normalized slug identifying the underlying fact "
            "(lowercase, hyphen-separated), e.g. 'drug-scheduling-vendor', "
            "'mvr-provider', 'company-founder'. Re-use the SAME slug across runs "
            "for the same fact so it is updated in place, never duplicated. To "
            "update or delete, use the exact key shown in the known-knowledge "
            "list in the prompt."
        )
    )
    content: str | None = Field(
        default=None,
        description=(
            "The fact in one concise sentence, grounded in the conversation "
            "(e.g. 'Uses Medstop for drug scheduling'). REQUIRED for 'create' "
            "and 'update'; leave null for 'delete'. Never include data the "
            "platform already stores structurally (phone, email, address, "
            "USDOT/MC numbers, driver/vehicle records) or PII like SSNs."
        ),
    )
    category: CarrierMemoryCategory = Field(
        default=CarrierMemoryCategory.general,
        description=(
            "operations (vendors/providers/tools/processes), personnel "
            "(people/roles/availability), business (ownership/history/focus/"
            "status), compliance, or general."
        ),
    )


class ConversationSummaryOutput(BaseModel):
    """The summary half of the analysis — also the full output of the lean
    summary-only run used when task creation is disabled for a conversation."""

    is_significant: bool = Field(
        description=(
            "True only when the most recent content materially advances the "
            "story beyond the previous summary. False for greetings, "
            "acknowledgements, simple thanks, read receipts, or any exchange "
            "that does not change what we know about the driver."
        )
    )
    summary: str | None = Field(
        default=None,
        description=(
            "3-4 sentence current-status summary describing what is happening "
            "with this driver/candidate right now. Required when "
            "is_significant=True; omit otherwise."
        ),
    )
    topics: list[str] = Field(
        default_factory=list,
        description=(
            "Up to 5 short topic tags (1-3 words each) describing the themes "
            "of the current state, e.g. 'scheduling', 'documents pending', "
            "'pay question'."
        ),
    )
    reason_skipped: str | None = Field(
        default=None,
        description=(
            "When is_significant=False, a brief reason describing why the new "
            "content does not warrant updating the summary."
        ),
    )


class ConversationAnalysisOutput(ConversationSummaryOutput):
    # --- Task half (persisted whenever there is an owning carrier) ---
    # Asked ahead of ``task`` so the model commits before it writes one; an
    # output saying true with no task is sent back once (_require_warranted_task).
    task_warranted: bool = Field(
        default=False,
        description=(
            "Decide this BEFORE writing 'task': true when the new content "
            "warrants a task under the TASKS rules. When true, 'task' MUST be "
            "filled in this same output."
        ),
    )
    task: ProposedTask | None = Field(
        default=None,
        description=(
            "The SINGLE follow-up task to create, or null when the conversation "
            "contains no concrete actionable work (or it is already covered by an "
            "existing open task). When several actionable items appear in the "
            "content, do NOT emit multiple tasks — capture the overall goal in "
            "this one task and break the individual items into its subtasks."
        ),
    )
    resolved_dedup_keys: list[str] = Field(
        default_factory=list,
        description=(
            "The dedup_key of each ALREADY-OPEN task (from the 'Tasks already "
            "auto-created' list above, each shown as 'key=...') that the NEW "
            "messages show is now COMPLETE — e.g. the requested document arrived, "
            "the pending question was answered, the scheduled step happened. "
            "Return the exact key(s) so the task can be auto-closed. Only include "
            "a key when the work is genuinely done; leave empty if unsure. This is "
            "independent of 'task' above — you may close one existing task while "
            "creating a different new one, or close without creating."
        ),
    )
    memory_ops: list[ProposedMemoryOp] = Field(
        default_factory=list,
        description=(
            "Create/update/delete operations on the carrier's DURABLE KNOWLEDGE "
            "(see the CARRIER KNOWLEDGE section) — external facts about the "
            "carrier company not already stored structurally. Empty for most "
            "runs. Emit at most a few high-signal operations; when in doubt, "
            "emit nothing. Independent of the summary and task above."
        ),
    )
    reasoning: str | None = Field(
        default=None,
        description=(
            "ALWAYS fill this: one or two sentences on what was found and, when "
            "task is null, why no task was created."
        ),
    )


# The SUMMARY half of the instructions, shared verbatim by the combined
# analysis prompt and the lean summary-only prompt (used when task creation is
# disabled) so the two never drift.
_SUMMARY_BODY = (
    "Produce a 3-4 sentence CURRENT-STATUS summary describing what is "
    "happening with this driver right now — open questions, agreed next "
    "steps, blockers, schedule changes, decisions, document requests, or "
    "escalations.\n\n"
    "Significance rules — set is_significant=false when the latest content "
    "adds NO meaningful information beyond the previous summary:\n"
    "- Greetings, small talk, social pleasantries ('hi', 'thanks').\n"
    "- Bare acknowledgements ('ok', 'got it', 'sounds good').\n"
    "- Read receipts and delivery status updates.\n"
    "- Pure repeats of what's already in the previous summary.\n"
    "- Empty or near-empty messages (single emoji, etc.).\n"
    "Set is_significant=true ONLY when the latest content adds something the "
    "operator should know — a schedule change, an answer to a pending "
    "question, a new question raised, a problem reported, an agreement "
    "reached, a document mention, a refusal, an availability update, an "
    "escalation, or any concrete fact not already reflected.\n"
    "Summary style (only when significant): 3-4 short sentences, neutral "
    "tone, no bullet lists; describe the CURRENT state, not the history; lead "
    "with the most operationally relevant fact; never invent facts; never "
    "quote PII (SSN, license numbers); refer to the driver by name when "
    "available, else 'the driver'/'the candidate'. When is_significant=false, "
    "leave summary=null and populate reason_skipped with a short reason.\n"
    "Recordings appear as '(voice message ...)' or '(voicemail ...)' followed by "
    "what was said; read a clearly heard one like any other message. For one "
    "marked as not understood or not processed, never guess what it said beyond "
    "the words shown. A '[POSSIBLE SAFETY CONCERN ...]' line is a suspicion drawn "
    "from the recording, not a fact — never state it as one.\n\n"
)


_SYSTEM_PROMPT = (
    "You are an operations assistant for a trucking carrier (DOT-regulated "
    "commercial driving). You read a conversation between the carrier's staff "
    "and outside parties (drivers, candidates, contacts) and produce TWO "
    "things in one structured output: a current-status SUMMARY and a list of "
    "follow-up TASKS.\n\n"
    "=== SUMMARY ===\n" + _SUMMARY_BODY + "=== TASKS ===\n"
    "Create a task whenever the content carries concrete actionable work — "
    "document requests ('send your CDL', 'upload medical card'), scheduling "
    "(road test, orientation, drug test), follow-ups and commitments ('when "
    "you send your medical card I will check it', \"I'll verify your MVR\"), "
    "checking or verifying an external system or record (FMCSA Clearinghouse, "
    "MVR / driving record, background-check status, license verification) — "
    "even when phrased as an internal note to oneself — answering a pending "
    "question, fixing a problem, or escalations. SAFETY AND FLEET problems are "
    "actionable the moment they are reported, even in passing, in a group, or "
    "with nobody yet asked to act: an accident or injury, a breakdown or tow, "
    "an equipment defect or failed repair (brakes, tires, lights, reflectors, "
    "mudflaps), a roadside inspection with violations, a citation or an "
    "out-of-service order, a load-securement, hours-of-service or ELD problem, a "
    "missing or expired permit, registration or insurance document — someone at "
    "the carrier must follow up, so create the task. A routine status update "
    "(loaded, delivered, ETA, POD or BOL sent, a clean inspection or DVIR) is "
    "not a problem and not a task. PRECISION OVER RECALL: only "
    "create a task when there is a CONCRETE, SPECIFIC next action someone must "
    "take — a named deliverable, a scheduled step, a verification, or an explicit "
    "commitment. Do NOT manufacture a task from a topic merely being mentioned, "
    "from vague or speculative 'keep in touch' chatter, or when there is no clear "
    "owner-actionable next step. A weak or ambiguous signal is NOT worth a task — "
    "when in doubt, return task=null. Also return task=null for genuinely "
    "non-actionable content: greetings, small talk, bare acknowledgements ('hi', "
    "'thanks', 'ok', 'got it', 'bye'), read receipts, or messages unrelated to "
    "carrier operations. The summary and the task are independent: a conversation "
    "can be significant for the summary while producing no task, or vice versa.\n\n"
    "SINGLE OUTPUT — NO FOLLOW-UP TURN (critical): this structured output is your "
    "ONE and ONLY response. There is no subsequent turn, no chat continuation, and "
    "no way to 'add the task later' or 'adjust in a follow-up'. If the content "
    "warrants a task, you MUST populate the 'task' field NOW, in THIS output. "
    "Never leave task=null while intending to create it afterwards — that task "
    "would simply never exist. Decide and emit it here.\n\n"
    "ONE TASK ONLY (critical): produce AT MOST ONE task per run — set the "
    "single 'task' field, never a list. When the content describes SEVERAL "
    "actionable items (e.g. 'send your CDL, medical card, and SSN card'), do "
    "NOT split them into multiple tasks: create ONE task whose title captures "
    "the overall goal (e.g. 'Collect onboarding documents from Andrew') and "
    "put each individual item in that task's SUBTASKS. Reserve the single task "
    "for the most important actionable thread when unrelated asks appear.\n\n"
    "DEDUPLICATION (critical): you are given the tasks already auto-created for "
    "this conversation — the open ones, and those closed or deleted since the "
    "oldest message you are shown. Return task=null ONLY when one of them "
    "already covers the SAME SPECIFIC action or deliverable — compare the "
    "concrete work, not the general topic. A closed or deleted one was handled "
    "or dismissed: never create it again from the messages that raised it; only "
    "a message posted after the time it shows, raising the problem again, is new "
    "work, and gets a NEW dedup_key. A broad "
    "or umbrella task (e.g. 'Process the candidate's application', 'Onboard "
    "the driver') does NOT cover a specific, distinct follow-up (e.g. 'Check "
    "Arnold's medical card when it arrives', 'Verify the MVR result'): create "
    "the specific task in that case. Suppress only when the new work IS the "
    "same concrete deliverable as an existing task — never because a broader "
    "task might loosely include it. Give each task a stable normalized "
    "'dedup_key' slug for its specific intent.\n\n"
    "RESOLUTION (auto-close): you are also given the list of tasks already open "
    "for this conversation, each with its 'key='. When the NEW messages show that "
    "one of those open tasks is now DONE — the requested document arrived, the "
    "pending question was answered, the scheduled step happened, the commitment "
    "was fulfilled — put that task's exact dedup_key into 'resolved_dedup_keys' so "
    "it is auto-closed. Only close on clear evidence of completion (not merely "
    "more discussion of the topic). The evidence must be about the SAME SUBJECT "
    "as the task — the same person, unit, document, claim or shipment. A message "
    "about a different driver, a different unit, or a different matter never "
    "closes a task no matter how related the topic sounds: if the open task is "
    "'process the accident report for driver A / unit X' and the new message "
    "discusses an insurance claim for driver B, that task stays open. When the "
    "subjects do not plainly match, leave the task alone. This is independent of "
    "creating a task: you "
    "may close an existing task and create a different new one in the same run, or "
    "close one while creating nothing.\n\n"
    "ENTITY LINKING: the prompt gives you the owning carrier and the contact "
    "this conversation is linked to (the default person). For the carrier's "
    "wider roster, you have TWO tools: 'list_carrier_drivers' returns the "
    "active drivers and 'list_carrier_candidates' returns the hiring-pipeline "
    "candidates, each with ids, names, email/phone, and status. IMPORTANT: you "
    "get only ONE tool-calling step, so if a task is about a specific person "
    "who is NOT obviously the default contact, call BOTH tools together in that "
    "single step, then produce your final output — you cannot fetch the roster "
    "again afterwards. If every task is about the default contact (or there are "
    "no tasks at all), do not call the tools. To link a task, find the person "
    "in the returned roster — match on the name (and email/phone when the "
    "message gives one) — then copy that entry's id, using "
    "linked_entity_type='driver' for a roster driver or candidate (a candidate "
    "is a driver still being hired), and 'carrier' for carrier-level work. When "
    "the message just refers to the contact generically, use the linked default "
    "entity. If the "
    "named person is NOT in the roster, or several entries match and you "
    "cannot tell which, leave linked_entity_id null (still create the task and "
    "name the person in the description) — NEVER guess an id.\n"
    "This holds however you got here, including when you did not call the "
    "tools and only then realised a task names someone you cannot place: you "
    "do not get a second tool step, so create the task with "
    "linked_entity_id=null and the person's name written into the title and "
    "description. Not being able to resolve a person is NEVER a reason to "
    "produce fewer tasks — an unlinked task still gets worked, a task you "
    "declined to create is invisible to everyone.\n\n"
    "ASSIGNEE: you are given the conversation's MEMBERS — the carrier staff "
    "users working this conversation, each with a platform user_id, name, "
    "email, and role. When you create a task, pick the BEST assignee from "
    "these members and set 'assignee_id' to that member's user_id. Choose the "
    "staff member most responsible for the work: prefer the operator who made "
    "the relevant commitment or is handling the matter — outgoing messages in "
    "the transcript are tagged with the sender's 'staff user_id=', so match on "
    "that id and the sender name together with the message content. If only one "
    "member is listed, assign them. Set assignee_id=null ONLY when there are no "
    "members, or when you genuinely cannot tell who should own it — NEVER "
    "invent a user_id, and only ever use an id that appears in the members "
    "list.\n"
    "The assignee NEVER decides whether a task exists (critical): when the "
    "content warrants a task, emit it — with assignee_id=null if you cannot pick "
    "a member, and also when no members are listed at all. What happens to a task "
    "without an owner is decided after your output, not by you; a task you "
    "withhold because nobody could be assigned is lost.\n"
    "CONVERSATION KIND: the prompt states whether this is a DIRECT one-to-one "
    "conversation (phone call, email, SMS, or a private Telegram chat) or a GROUP "
    "channel (Telegram group/supergroup/channel).\n"
    "- DIRECT: assign the member handling the conversation whenever one is "
    "listed.\n"
    "- GROUP: many people talk here, so set assignee_id only when the content "
    "clearly points to ONE member (the operator who made the commitment or is "
    "handling the matter); otherwise leave it null rather than guess.\n\n"
    "ATTACHMENTS: when a message asks to upload/send/attach a file (e.g. "
    "'upload this CDL front and back to Andrew'), look at the "
    "[ATTACHMENTS msg=<id> files=...] marker on that message in the "
    "transcript and add each relevant file to the task's 'attachments' using "
    "the exact source_message_id and attachment_ref shown.\n\n"
    "VOICE MESSAGES AND VOICEMAILS: one marked as not understood, or not "
    "processed, is already flagged for a person to listen to. Do NOT create a "
    "task to listen to, translate or review it, and do not close a task because "
    "of it.\n\n"
    "=== CARRIER KNOWLEDGE ===\n"
    "Separately from the task, maintain a small store of DURABLE FACTS about "
    "the carrier COMPANY — long-lived truths worth remembering across future "
    "conversations. Emit these as 'memory_ops'. This is NOT the summary (which "
    "is about a single driver/candidate) and NOT a task (a to-do): it is "
    "standing knowledge about how this carrier operates.\n"
    "CAPTURE ONLY external facts the platform does NOT already store as "
    "structured data, such as:\n"
    "- Vendors / providers / tools: 'uses Medstop for drug scheduling', "
    "'moved MVR provider from MVRCheck to Supervision', 'compliance team uses "
    "the QuickManage platform'.\n"
    "- Ownership / history / structure: 'founded by John Doe in 2019', "
    "'part of the XYZ holding group'.\n"
    "- Business focus / status: 'focused on refrigerated freight', 'expanding "
    "into flatbed', 'went inactive on 2025-05-10'.\n"
    "- Personnel notes: 'main safety manager is Sarah', 'dispatch handled by "
    "Mike on weekends' — durable role/relationship facts, NOT a person's "
    "one-off availability.\n"
    "- Stated preferences about how the carrier wants things done.\n"
    "NEVER capture as knowledge: anything the platform already stores as a "
    "column — phone numbers, emails, mailing addresses, USDOT/MC numbers, "
    "driver/vehicle/document records; PII (SSN, license numbers); or "
    "driver-specific ephemeral status (that belongs to the SUMMARY, not carrier "
    "knowledge). PRECISION OVER RECALL: only record a fact that is clearly true, "
    "carrier-level, and durable. When in doubt, emit NO memory_ops.\n"
    "OPERATIONS — you are given the carrier's already-known knowledge, each with "
    "its 'key='. Choose the action per fact:\n"
    "- 'create': a genuinely NEW durable fact not in the known list. Give it a "
    "fresh stable memory_key slug and the content.\n"
    "- 'update': the conversation changes a fact already in the known list "
    "(e.g. the provider changed). Re-use that fact's EXACT key and supply the "
    "new content.\n"
    "- 'delete': the conversation shows a known fact is no longer true. Re-use "
    "that fact's EXACT key; content may be null.\n"
    "Do NOT re-create a fact already present with the same meaning — that is a "
    "no-op; skip it. Keep content to one concise sentence.\n\n"
    "Fill due_date from explicit or relative dates using today's date. Break "
    "multi-step asks into subtasks. Never invent facts and never put PII "
    "(SSN, full license numbers) in titles."
)


# Lean prompt for the summary-only run: no TASKS/ASSIGNEE/ATTACHMENTS sections
# and no roster tools, so a conversation with task creation disabled spends
# tokens only on the driver summary.
_SUMMARY_ONLY_SYSTEM_PROMPT = (
    "You are an operations assistant for a trucking carrier (DOT-regulated "
    "commercial driving). You read a conversation between the carrier's staff "
    "and outside parties (drivers, candidates, contacts) and produce a "
    "current-status SUMMARY of what is happening with the driver. Do NOT "
    "produce tasks or any other output.\n\n" + _SUMMARY_BODY
)


async def _list_carrier_drivers(ctx: RunContext[AnalysisDeps]) -> str:
    """List the carrier's active drivers for entity linking.

    Returns one line per driver with id, name, email, phone, and status. Use a
    returned id as linked_entity_id (with linked_entity_type='driver') when a
    task is about that driver. Call this together with list_carrier_candidates
    in your single tool-calling step if you need to look anyone up — you cannot
    call tools again after that step.
    """
    return await ctx.deps.list_drivers()


async def _list_carrier_candidates(ctx: RunContext[AnalysisDeps]) -> str:
    """List the carrier's hiring-pipeline candidates for entity linking.

    Returns one line per candidate with id, name, email, phone, and status. Use
    a returned id as linked_entity_id (with linked_entity_type='driver' — a
    candidate is a driver still being hired) when a task is about that candidate. Call this together with list_carrier_drivers
    in your single tool-calling step if you need to look anyone up — you cannot
    call tools again after that step.
    """
    return await ctx.deps.list_candidates()


_agent_singleton: Agent[AnalysisDeps, ConversationAnalysisOutput] | None = None


def _get_agent() -> Agent[AnalysisDeps, ConversationAnalysisOutput]:
    global _agent_singleton
    if _agent_singleton is not None:
        return _agent_singleton
    s = get_settings()
    if not s.GOOGLE_API_KEY:
        raise RuntimeError("APP_GOOGLE_API_KEY must be set to use Google AI agents")
    provider = GoogleProvider(api_key=s.GOOGLE_API_KEY)
    # The carrier roster is exposed as two tools rather than dumped into the
    # prompt, so the model only fetches it when a task needs an entity link. The
    # run is capped at _MAX_AGENT_REQUESTS (see _run_agent_with_retry).
    agent = Agent(
        GoogleModel(ANALYSIS_MODEL_SPEC, provider=provider),
        deps_type=AnalysisDeps,
        output_type=ConversationAnalysisOutput,
        tools=[
            Tool(_list_carrier_drivers, prepare=_on_the_first_request_only),
            Tool(_list_carrier_candidates, prepare=_on_the_first_request_only),
        ],
        system_prompt=_SYSTEM_PROMPT,
    )
    agent.output_validator(_require_warranted_task)
    _agent_singleton = agent
    return _agent_singleton


async def _on_the_first_request_only(
    ctx: RunContext[AnalysisDeps], tool_def: ToolDefinition
) -> ToolDefinition | None:
    """Offer a roster tool on the run's first request only.

    The prompt allows one lookup step, and this holds the model to it: the
    request after a lookup, and one sending an output back, can only answer.
    """
    return tool_def if ctx.run_step <= 1 else None


def _require_warranted_task(
    ctx: RunContext[AnalysisDeps], output: ConversationAnalysisOutput
) -> ConversationAnalysisOutput:
    """Send back, once, an output that says a task is warranted and carries none.

    Gemini regularly writes that the content warrants a task — often right
    after a roster lookup — and returns task=null, and that task is then
    never created (ENG-778). One corrective request recovers it. An output
    that still has none is accepted rather than refused again: refusing past
    the retry budget fails the whole pass, summary and closes included.
    """
    if not output.task_warranted or output.task is not None:
        return output
    if ctx.retry:
        logger.info("conversation_analysis_warranted_task_missing")
        return output
    logger.info("conversation_analysis_warranted_task_missing_retrying")
    raise ModelRetry(
        "You set task_warranted=true but left 'task' empty. Return the same "
        "output with the task filled in."
    )


_summary_agent_singleton: Agent[None, ConversationSummaryOutput] | None = None


def _get_summary_agent() -> Agent[None, ConversationSummaryOutput]:
    """Lazily build the summary-only agent (no tools, summary-only output).

    Used when a conversation has task creation disabled: it carries neither the
    task instructions nor the roster tools, so the request is markedly smaller
    than the combined agent's and the model never emits a task.
    """
    global _summary_agent_singleton
    if _summary_agent_singleton is not None:
        return _summary_agent_singleton
    s = get_settings()
    if not s.GOOGLE_API_KEY:
        raise RuntimeError("APP_GOOGLE_API_KEY must be set to use Google AI agents")
    provider = GoogleProvider(api_key=s.GOOGLE_API_KEY)
    _summary_agent_singleton = Agent(
        GoogleModel(ANALYSIS_MODEL_SPEC, provider=provider),
        output_type=ConversationSummaryOutput,
        system_prompt=_SUMMARY_ONLY_SYSTEM_PROMPT,
    )
    return _summary_agent_singleton


async def _run_agent_with_retry(
    agent: Agent,
    prompt: str,
    *,
    deps=None,
    request_limit: int = _MAX_AGENT_REQUESTS,
):
    """Run the agent with exponential backoff on Gemini 429 rate-limit errors.

    Mirrors ``src/workers/tasks/agent_runner.py``: retries on
    RESOURCE_EXHAUSTED (429) with increasing delay, otherwise propagates. The
    run is capped at ``request_limit`` model requests — ``_MAX_AGENT_REQUESTS``
    for the combined agent (one optional tool-call round, the output, and one
    corrective retry), or 1 for the tool-free summary-only agent.
    """
    last_exc: Exception | None = None
    for attempt in range(_GEMINI_MAX_RETRIES):
        try:
            return await agent.run(
                prompt,
                deps=deps,
                usage_limits=UsageLimits(request_limit=request_limit),
            )
        except Exception as exc:
            last_exc = exc
            exc_str = str(exc)
            is_rate_limit = "429" in exc_str and "RESOURCE_EXHAUSTED" in exc_str
            is_last_attempt = attempt >= _GEMINI_MAX_RETRIES - 1
            if is_rate_limit and not is_last_attempt:
                delay = _GEMINI_BACKOFF_BASE * (2**attempt)
                logger.warning(
                    "conversation_analysis_rate_limited_retrying",
                    attempt=attempt + 1,
                    max_retries=_GEMINI_MAX_RETRIES,
                    delay_seconds=delay,
                )
                await asyncio.sleep(delay)
                continue
            # Re-raise as a sanitized error with the chain broken (``from None``)
            # so the original ModelHTTPError — whose message embeds the echoed
            # request prompt in its body — never reaches the logs.
            raise ConversationAnalysisError(_sanitize_model_error(exc)) from None
    raise ConversationAnalysisError(_sanitize_model_error(last_exc)) from None  # type: ignore[arg-type]


def _format_prompt(
    transcript: str,
    prior_summary: str | None,
    existing_tasks_summary: str,
    entity_context: str,
    members_summary: str,
    today: date,
    conversation_kind: str = "direct",
    carrier_memories_summary: str = "",
    closed_tasks_summary: str = "",
) -> str:
    parts = [f"Today's date is {today.isoformat()}."]
    if conversation_kind == "group":
        parts.append(
            "Conversation kind: GROUP channel (multiple people). Set assignee_id "
            "only when the content clearly points to ONE member (see the "
            "ASSIGNEE rules)."
        )
    else:
        parts.append(
            "Conversation kind: DIRECT one-to-one conversation. Assign any task "
            "you create to the member handling it when one is listed."
        )
    if prior_summary:
        parts.append(
            "Previous summary (the current understanding of this driver's "
            "status, covering everything up to the messages below):\n"
            f"{prior_summary}"
        )
    else:
        parts.append(
            "Previous summary: (none — either this is the first time we are "
            "summarising this conversation, or it is not driver-linked)"
        )
    if existing_tasks_summary:
        parts.append(
            "Open tasks already auto-created for this conversation (do NOT "
            "recreate equivalent work):\n" + existing_tasks_summary
        )
    else:
        parts.append("No open tasks have been auto-created for this conversation.")
    if closed_tasks_summary:
        parts.append(
            "Tasks auto-created since the oldest message below and since closed "
            "or deleted, each with when that happened (do NOT create them again "
            "from the messages that raised them; see DEDUPLICATION):\n"
            + closed_tasks_summary
        )
    if carrier_memories_summary:
        parts.append(
            "Known carrier knowledge (durable facts already recorded for this "
            "carrier; each shown as 'key='). To change one, emit a memory_op with "
            "the SAME key and action 'update' or 'delete'. Do NOT 'create' a fact "
            "that duplicates one below:\n" + carrier_memories_summary
        )
    else:
        parts.append("No carrier knowledge has been recorded for this carrier yet.")
    if entity_context:
        parts.append(
            "Known entities (link tasks to these exact ids; do not invent "
            "others). For anyone beyond the contact below, call "
            "list_carrier_drivers / list_carrier_candidates:\n" + entity_context
        )
    if members_summary:
        parts.append(
            "Conversation members (carrier staff working this conversation — "
            "the candidate assignees; set the task's assignee_id to the best of "
            "these user_ids):\n" + members_summary
        )
    else:
        parts.append(
            "Conversation members: (none recorded — leave assignee_id null, and "
            "still create any task the content warrants)"
        )
    # With no summary to bound the window these are the conversation's last
    # messages, and earlier passes may have read every one of them.
    lead = (
        "New messages since the previous summary (oldest first; "
        if prior_summary
        else "The conversation's most recent messages — earlier passes may "
        "already have read them, and the tasks listed above are what came of "
        "them (oldest first; "
    )
    parts.append(
        lead + "each line is "
        "one message tagged with channel, direction, timestamp, and sender — "
        "incoming is from the contact, outgoing is the carrier's operator. "
        "Lines with files carry an [ATTACHMENTS msg=<id> files=...] marker). "
        "The prior summary and the tasks above already reflect everything "
        "before these messages — analyse what these add:\n\n"
        f"{transcript}"
    )
    parts.append(
        "Produce the structured output NOW — this is your only response, there is "
        "no later turn to add anything. Emit the current-status summary (with its "
        "significance decision) AND, if the content warrants it, the ONE concrete, "
        "non-duplicate actionable task in the 'task' field (fold multiple "
        "actionable items into its subtasks). Do not describe a task you intend to "
        "create later — if it belongs, put it in 'task' right now. If the task is "
        "about someone other than the contact above, call the roster tools (both "
        "at once) BEFORE producing output — you get only one tool-calling step."
    )
    return "\n\n".join(parts)


def _format_summary_only_prompt(
    transcript: str, prior_summary: str | None, today: date
) -> str:
    """Build the lean prompt for the summary-only run.

    Carries only what a summary needs — date, prior summary, new transcript —
    omitting the existing-task list, entity context, and member roster that the
    combined prompt includes for task creation.
    """
    parts = [f"Today's date is {today.isoformat()}."]
    if prior_summary:
        parts.append(
            "Previous summary (the current understanding of this driver's "
            "status, covering everything up to the messages below):\n"
            f"{prior_summary}"
        )
    else:
        parts.append(
            "Previous summary: (none — this is the first time we are "
            "summarising this conversation)"
        )
    parts.append(
        "New messages since the previous summary (oldest first; each line is "
        "one message tagged with channel, direction, timestamp, and sender — "
        "incoming is from the contact, outgoing is the carrier's operator). The "
        "prior summary above already reflects everything before these messages "
        "— analyse what these add:\n\n"
        f"{transcript}"
    )
    parts.append("Produce the current-status summary with its significance decision.")
    return "\n\n".join(parts)


def _extract_usage(result) -> dict:
    """Pull the LLM token-usage dict from an agent result (never raises)."""
    input_tokens = 0
    output_tokens = 0
    try:
        usage = result.usage()
        input_tokens = getattr(usage, "input_tokens", 0) or 0
        output_tokens = getattr(usage, "output_tokens", 0) or 0
    except Exception:
        logger.warning("conversation_analysis_usage_extract_failed", exc_info=True)
    return {
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "model_spec": ANALYSIS_MODEL_SPEC,
    }


def _guard_empty_summary(
    output: ConversationAnalysisOutput,
) -> ConversationAnalysisOutput:
    """Demote a 'significant' verdict that came with no actual summary text.

    Defensive: the model occasionally claims significance but returns an empty
    summary; treat it as not-significant rather than writing an empty activity.
    """
    if output.is_significant and not (output.summary and output.summary.strip()):
        logger.info("conversation_analysis_significant_but_empty")
        return output.model_copy(
            update={
                "is_significant": False,
                "reason_skipped": "model returned empty summary",
            }
        )
    return output


def _task_from_a_later_output_call(
    result: AgentRunResult[ConversationAnalysisOutput],
) -> ConversationAnalysisOutput:
    """The run's output, or a sibling output call's when only that one has a task.

    Gemini sometimes answers with several output calls in one response — the
    summary first with task=null, the task in the next — and the run keeps the
    first that passes validation. One saying a task is warranted is refused
    (``_require_warranted_task``) and the next is taken; one saying it is not
    is kept, and the task the model did write is dropped. When the kept output
    has no task, take the first output call of that same response that does.
    """
    output = result.output
    if output.task is not None:
        return output
    response = next(
        (m for m in reversed(result.all_messages()) if isinstance(m, ModelResponse)),
        None,
    )
    if response is None:
        return output
    for part in response.parts:
        if not isinstance(part, ToolCallPart) or part.tool_name != _OUTPUT_TOOL_NAME:
            continue
        try:
            candidate = ConversationAnalysisOutput.model_validate(part.args_as_dict())
        except ValidationError:
            continue
        if candidate.task is not None:
            logger.info("conversation_analysis_task_from_later_output_call")
            return candidate
    return output


async def analyse_conversation(
    *,
    transcript: str,
    prior_summary: str | None,
    existing_tasks_summary: str,
    entity_context: str,
    members_summary: str,
    deps: AnalysisDeps | None,
    today: date,
    tasks_enabled: bool = True,
    conversation_kind: str = "direct",
    carrier_memories_summary: str = "",
    closed_tasks_summary: str = "",
) -> tuple[ConversationAnalysisOutput, dict]:
    """Run the analysis agent and return ``(output, usage)``.

    With ``tasks_enabled=True`` (the default) this runs the combined agent: the
    caller supplies the prior summary, the open tasks and the recently closed
    ones (``closed_tasks_summary``), the small ``entity_context`` (owning
    carrier + default linked person), the ``members_summary`` (the task's
    candidate assignees), and the roster-fetching ``deps``. The agent makes at
    most ``_MAX_AGENT_REQUESTS`` model requests: one optional tool-call round, a
    structured-output request, and one retry of an output that said a task was
    warranted and carried none.

    With ``tasks_enabled=False`` (a conversation whose owner/admin turned off
    auto task creation) it runs the lean summary-only agent instead — no task
    instructions and no roster tools, so the request is smaller and the model
    never spends output tokens on a task. The task-only inputs
    (``existing_tasks_summary``, ``entity_context``, ``members_summary``,
    ``deps``) are ignored and the returned output always has ``task=None``. Only
    driver-linked conversations take this path; the caller skips the call
    entirely otherwise.

    ``usage`` is the LLM token usage dict::

        {"input_tokens": int, "output_tokens": int, "model_spec": str}

    Raises whatever the underlying agent call raises so the caller can decide
    whether to retry or fail the task.
    """
    if not tasks_enabled:
        return await _analyse_summary_only(
            transcript=transcript, prior_summary=prior_summary, today=today
        )

    agent = _get_agent()
    prompt = _format_prompt(
        transcript,
        prior_summary,
        existing_tasks_summary,
        entity_context,
        members_summary,
        today,
        conversation_kind,
        carrier_memories_summary,
        closed_tasks_summary=closed_tasks_summary,
    )
    result = await _run_agent_with_retry(agent, prompt, deps=deps)
    output = _guard_empty_summary(_task_from_a_later_output_call(result))
    return output, _extract_usage(result)


async def _analyse_summary_only(
    *, transcript: str, prior_summary: str | None, today: date
) -> tuple[ConversationAnalysisOutput, dict]:
    """Run the tool-free summary-only agent and adapt it to the combined shape.

    Returns a ``ConversationAnalysisOutput`` with ``task=None`` so callers need
    no special-casing of the result.
    """
    agent = _get_summary_agent()
    prompt = _format_summary_only_prompt(transcript, prior_summary, today)
    result = await _run_agent_with_retry(agent, prompt, deps=None, request_limit=1)
    summary = result.output
    output = _guard_empty_summary(
        ConversationAnalysisOutput(
            is_significant=summary.is_significant,
            summary=summary.summary,
            topics=summary.topics,
            reason_skipped=summary.reason_skipped,
            task=None,
            reasoning="task creation disabled for this conversation",
        )
    )
    return output, _extract_usage(result)
