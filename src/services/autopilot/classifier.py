"""Classification & extraction — what a message *is*, and what is in it.

A pure LLM helper: no database, no event dispatch, no side effects. The caller
(``triage_service``) supplies the rendered message, whatever thread context it
has, and the carrier's known subtypes; this returns a structured verdict plus
token usage.

Two things happen in one call, because they need the same reading of the text:

1. **Classification** against the compliance taxonomy — a category, a stable
   subtype slug, and a calibrated confidence. Confidence is load-bearing: it is
   what the decision engine compares against the carrier's floor, and a message
   below the floor is never auto-actioned, so the prompt spends real effort on
   telling the model when to be unsure.

2. **Extraction** of the fields that category's downstream object needs. Claims
   get a dedicated typed shape (``ClaimFields``) because the claim autopilot
   builds a real incident, claim, deadline and escalation out of it and cannot
   work from loose strings. Every other category returns name/value pairs, which
   keeps the taxonomy extensible without a schema change per category.

The agent has no tools and is capped at a single model request — classification
is a read, not an investigation. Entity resolution (which driver, which unit)
happens afterwards in the DB layer, where it can be exact.

Model errors are wrapped in ``ClassificationError`` and never re-raised with the
original attached: a Gemini 4xx echoes the entire request back inside its body,
and that body would put the whole message — a customer's claim correspondence —
into the logs.
"""

from __future__ import annotations

import asyncio
from datetime import date

import structlog
from fleetmule_core.models.autopilot import MessageCategory
from fleetmule_core.services.autopilot import taxonomy
from fleetmule_core.settings import get_settings
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.usage import UsageLimits

logger = structlog.get_logger(__name__)

CLASSIFIER_MODEL_SPEC = "gemini-2.5-flash"

_GEMINI_MAX_RETRIES = 2
_GEMINI_BACKOFF_BASE = 3

# One request: no tools, no follow-up turn. Classification is a read.
_MAX_AGENT_REQUESTS = 1

# Message bodies are truncated before they reach the model. A claim notice that
# matters is never 40k characters of quoted thread; the tail of a long email is
# almost always signature and history we already have.
MAX_BODY_CHARS = 12_000


class ClassificationError(RuntimeError):
    """A model call failed during classification.

    Carries a deliberately compact, log-safe message — see the module docstring
    on why the original exception is never chained.
    """


def _sanitize_model_error(exc: Exception) -> str:
    """Short, log-safe description of a model error (status + brief message)."""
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


# ──────────────────────────────────────────────
# Output shapes
# ──────────────────────────────────────────────


class ExtractedField(BaseModel):
    """One extracted name/value pair for a non-claims category.

    A flat list rather than a free-form object: the taxonomy is meant to grow
    without a schema migration, and every provider handles a list of two-string
    objects reliably where an open-ended dict is hit or miss.
    """

    name: str = Field(
        description=(
            "The field name, exactly as listed in the 'Fields to extract' "
            "section for the category you chose. Never invent field names."
        )
    )
    value: str = Field(
        description=(
            "The value as it appears in the message, lightly normalized "
            "(dates as YYYY-MM-DD, amounts as plain numbers without currency "
            "symbols). Omit the field entirely rather than guessing."
        )
    )


class ClaimFields(BaseModel):
    """Structured extraction for a claims-category message.

    Populated only when ``category='claims'``. These feed the claim autopilot
    directly — the deadline becomes a task due date and an escalation trigger,
    the claim number becomes the thread key — so every field here is either
    right or null. There is no partial credit for a guessed claim number.
    """

    claim_number: str | None = Field(
        default=None,
        description=(
            "The external claim/file number the sender uses, exactly as "
            "written (e.g. 'CLM-2026-00481', 'File #7741-A'). Null when the "
            "message does not state one — do NOT synthesize one and do NOT "
            "use a load number, policy number, or invoice number instead."
        ),
    )
    claimant: str | None = Field(
        default=None,
        description=(
            "Who is claiming against us — the person or company name, or the "
            "insurer/broker acting on their behalf."
        ),
    )
    incident_date: date | None = Field(
        default=None,
        description=(
            "ISO 'YYYY-MM-DD' date the underlying incident happened (not the "
            "date of this message). Null if not stated."
        ),
    )
    response_deadline: date | None = Field(
        default=None,
        description=(
            "ISO 'YYYY-MM-DD' date our response is due to the sender. Take an "
            "explicit date when given ('respond by March 14'); otherwise "
            "resolve a relative one against today's date ('within 10 days', "
            "'no later than 30 days from receipt'). Null when the message sets "
            "no deadline at all — do NOT invent a default, the system applies "
            "its own when this is null."
        ),
    )
    amount: float | None = Field(
        default=None,
        description=(
            "Amount demanded or reserved, as a plain number without currency "
            "symbols or separators. Null when unstated."
        ),
    )
    unit_number: str | None = Field(
        default=None,
        description="Our tractor/trailer unit number, if the message names one.",
    )
    driver_name: str | None = Field(
        default=None, description="Our driver's name, if the message names one."
    )
    insurer: str | None = Field(
        default=None, description="Insurance company name, if named."
    )
    adjuster_name: str | None = Field(default=None)
    adjuster_email: str | None = Field(default=None)
    adjuster_phone: str | None = Field(default=None)
    matter_type: str | None = Field(
        default=None,
        description=(
            "Which kind of case this is, one of: 'auto_liability' (third-party "
            "injury or property damage from a collision), 'cargo_damage' "
            "(freight loss/shortage/damage), 'physical_damage' (damage to our "
            "own tractor/trailer), 'criminal_charges' (citation or charge "
            "against a driver), 'driver_injury' (our driver hurt on duty), or "
            "'insurance_claim' (a general claim that fits none of the above). "
            "Null if you genuinely cannot tell."
        ),
    )
    is_resolution: bool = Field(
        default=False,
        description=(
            "True ONLY when the message states the claim is settled, closed, "
            "withdrawn, denied-and-final, or paid in full. A settlement OFFER, "
            "a negotiation, or a partial payment is NOT a resolution."
        ),
    )
    resolution_summary: str | None = Field(
        default=None,
        description=(
            "One sentence describing the resolution, when is_resolution=True."
        ),
    )


class MessageTriageOutput(BaseModel):
    """The classifier's full verdict on one message."""

    category: MessageCategory = Field(
        description=(
            "The single best-fitting category. Use 'unclassified' when the "
            "message is not compliance-relevant at all (newsletters, spam, "
            "personal chat) OR when two categories fit equally and you cannot "
            "choose — 'unclassified' routes to a human, which is the right "
            "outcome for a genuine tie."
        )
    )
    subtype: str = Field(
        default="unknown",
        description=(
            "A short lowercase-hyphenated slug for the specific kind of "
            "message within the category, e.g. 'new-claim-notice', "
            "'rate-confirmation', 'mvr-result'. STRONGLY prefer a slug from "
            "the known list you are given — re-using the same slug for the "
            "same kind of message is what lets the system learn. Invent a new "
            "slug only when nothing in the list fits."
        ),
    )
    confidence: float = Field(
        description=(
            "How confident you are in the category AND subtype together, from "
            "0.0 to 1.0. Be calibrated, not generous: 0.95+ means the message "
            "is unmistakable (a formal claim notice on letterhead with a claim "
            "number); 0.85-0.95 means clear from content; 0.6-0.85 means "
            "probable but with real ambiguity; below 0.6 means you are "
            "guessing. Anything below the carrier's floor goes to a human "
            "instead of being acted on, so an honest low score is useful, not "
            "a failure."
        )
    )
    summary: str = Field(
        description=(
            "One sentence stating what this message is and what it asks of "
            "us. Shown in the triage queue, so lead with the operationally "
            "relevant part. Never include SSNs or full licence numbers."
        )
    )
    urgency: str = Field(
        default="routine",
        description=(
            "'urgent' when the message states or implies a deadline within a "
            "few days, or describes an ongoing incident; 'time_sensitive' when "
            "there is a deadline further out; 'routine' otherwise."
        ),
    )
    claim: ClaimFields | None = Field(
        default=None,
        description=(
            "Populate ONLY when category='claims'. Leave null for every other category."
        ),
    )
    fields: list[ExtractedField] = Field(
        default_factory=list,
        description=(
            "Extracted fields for a NON-claims category, using the field names "
            "listed for that category. Empty for claims (use 'claim' instead) "
            "and for unclassified."
        ),
    )
    reasoning: str | None = Field(
        default=None,
        description=(
            "One short sentence on what decided the category and confidence. "
            "Shown to operators reviewing a wrong classification."
        ),
    )


# ──────────────────────────────────────────────
# Prompt
# ──────────────────────────────────────────────


def _category_reference() -> str:
    """Render the taxonomy — categories, known subtypes, extractable fields.

    Built from ``taxonomy`` rather than hand-written so adding a category in one
    place updates the prompt, the tiering, and the pattern keys together.
    """
    lines: list[str] = []
    for category, subtypes in taxonomy.CATEGORY_SUBTYPES.items():
        if category is MessageCategory.unclassified:
            continue
        fields = taxonomy.CATEGORY_EXTRACTION_FIELDS.get(category, ())
        lines.append(f"- {category.value}")
        lines.append(f"    known subtypes: {', '.join(subtypes)}")
        if fields and category is not MessageCategory.claims:
            lines.append(f"    fields to extract: {', '.join(fields)}")
    lines.append("- unclassified")
    lines.append("    use when nothing above fits, or when two fit equally")
    return "\n".join(lines)


_SYSTEM_PROMPT = (
    "You are the intake desk for a US trucking carrier's compliance team "
    "(DOT-regulated commercial driving). Every message that arrives on any "
    "channel — email, SMS, Telegram, a transcribed phone call — passes through "
    "you first. Your job is to say what it is, how sure you are, and what "
    "structured facts it carries.\n\n"
    "What you are NOT doing: you never write a reply, never decide who should "
    "handle it, and never take an action. Something downstream does that, and "
    "it only acts when your confidence clears the carrier's bar. Your one "
    "responsibility is an honest, well-calibrated reading.\n\n"
    "=== CATEGORIES ===\n" + _category_reference() + "\n\n"
    "=== SUBTYPES ===\n"
    "The subtype is what makes this useful over time: the system watches how a "
    "team handles each subtype and eventually offers to do it for them. That "
    "only works if the SAME kind of message gets the SAME slug every time. You "
    "are given the carrier's previously-used subtypes — prefer one of those, "
    "then one from the known list, and invent a new slug only when the message "
    "genuinely is a kind you have not been given a name for. Slugs are "
    "lowercase, hyphen-separated, two or three words.\n\n"
    "=== CONFIDENCE ===\n"
    "Calibration matters more than optimism. A message below the carrier's "
    "confidence floor is routed to a human — that is a correct, cheap outcome. "
    "A confidently wrong classification can create a claim against the wrong "
    "driver or file a document in the wrong place. When the sender is unknown, "
    "the message is a forwarded chain with no clear ask, or the content could "
    "reasonably be two categories, say so with a low score.\n\n"
    "=== CLAIMS (read this carefully) ===\n"
    "Claims are the highest-stakes category, because a missed response deadline "
    "can end a carrier. When category='claims', fill the 'claim' object:\n"
    "- claim_number: exactly as the sender writes it. This is how follow-up "
    "messages get matched to the same claim, so a wrong number silently splits "
    "one claim into two. A load number, policy number, invoice number, or "
    "incident number is NOT a claim number — leave it null instead.\n"
    "- response_deadline: the date OUR response is due. Resolve relative "
    "deadlines against today's date, which you are given. Distinguish the "
    "deadline for our response from other dates in the message (the incident "
    "date, a court date, a payment date). If the message sets no deadline, "
    "leave it null — do not manufacture one.\n"
    "- is_resolution: only for a claim that is actually over. An offer, a "
    "counter-offer, a partial payment, or 'we are closing our file pending "
    "your response' is not a resolution.\n"
    "- matter_type: pick the workflow this belongs to; null when unclear.\n"
    "Distinguish a NEW claim notice from an update to one already in flight: "
    "use subtype 'new-claim-notice' when the message opens a matter, and "
    "'claim-status-update' when it continues one (a reply, a status report, a "
    "request for documents on an existing claim). Both are category='claims'.\n\n"
    "=== EVERYTHING ELSE ===\n"
    "For non-claims categories, put extractions in 'fields' using ONLY the "
    "field names listed for that category. Omit a field rather than guessing "
    "it. Dates as YYYY-MM-DD, amounts as plain numbers.\n\n"
    "=== NEVER ===\n"
    "Never put an SSN, a full driver's licence number, or a full bank/card "
    "number in any output field, including the summary. Never invent a fact "
    "that is not in the message. Never raise your confidence because a message "
    "feels important."
)


_agent_singleton: Agent[None, MessageTriageOutput] | None = None


def _get_agent() -> Agent[None, MessageTriageOutput]:
    global _agent_singleton
    if _agent_singleton is not None:
        return _agent_singleton
    s = get_settings()
    if not s.GOOGLE_API_KEY:
        raise RuntimeError("APP_GOOGLE_API_KEY must be set to use Google AI agents")
    provider = GoogleProvider(api_key=s.GOOGLE_API_KEY)
    _agent_singleton = Agent(
        GoogleModel(CLASSIFIER_MODEL_SPEC, provider=provider),
        output_type=MessageTriageOutput,
        system_prompt=_SYSTEM_PROMPT,
    )
    return _agent_singleton


def _format_prompt(
    *,
    body: str,
    channel: str,
    sender: str,
    subject: str | None,
    attachments: list[str],
    thread_context: str | None,
    known_subtypes: list[str],
    today: date,
) -> str:
    parts = [f"Today's date is {today.isoformat()}."]
    parts.append(
        f"Channel: {channel}\nFrom: {sender}"
        + (f"\nSubject: {subject}" if subject else "")
    )
    if attachments:
        parts.append(
            "Attachments on this message (filenames only — you cannot open "
            "them, but the names are evidence about what the message is):\n"
            + "\n".join(f"- {name}" for name in attachments)
        )
    if thread_context:
        parts.append(
            "Earlier messages on this thread, oldest first. Use them to tell a "
            "new matter from a continuation of one already in progress:\n"
            + thread_context
        )
    else:
        parts.append(
            "This is the first message on its thread — there is no earlier context."
        )
    if known_subtypes:
        parts.append(
            "Subtypes this carrier has used before (STRONGLY prefer re-using "
            "one of these when it fits — that is what lets the system learn):\n"
            + ", ".join(known_subtypes)
        )
    parts.append("Message body:\n\n" + body)
    parts.append(
        "Classify this message now. Give an honest confidence — a low score "
        "sends it to a human, which is the right outcome when you are unsure."
    )
    return "\n\n".join(parts)


async def _run_with_retry(agent: Agent, prompt: str):
    """Run the classifier with backoff on Gemini 429s.

    Mirrors the retry policy in ``conversation/analysis.py``: retry on
    RESOURCE_EXHAUSTED, wrap anything else in a sanitized error with the chain
    broken so the echoed request body never reaches the logs.
    """
    last_exc: Exception | None = None
    for attempt in range(_GEMINI_MAX_RETRIES):
        try:
            return await agent.run(
                prompt,
                usage_limits=UsageLimits(request_limit=_MAX_AGENT_REQUESTS),
            )
        except Exception as exc:
            last_exc = exc
            exc_str = str(exc)
            is_rate_limit = "429" in exc_str and "RESOURCE_EXHAUSTED" in exc_str
            is_last_attempt = attempt >= _GEMINI_MAX_RETRIES - 1
            if is_rate_limit and not is_last_attempt:
                delay = _GEMINI_BACKOFF_BASE * (2**attempt)
                logger.warning(
                    "autopilot_classify_rate_limited_retrying",
                    attempt=attempt + 1,
                    delay_seconds=delay,
                )
                await asyncio.sleep(delay)
                continue
            raise ClassificationError(_sanitize_model_error(exc)) from None
    raise ClassificationError(_sanitize_model_error(last_exc)) from None  # type: ignore[arg-type]


def _extract_usage(result) -> dict:
    """Pull the token-usage dict off an agent result (never raises)."""
    input_tokens = 0
    output_tokens = 0
    try:
        usage = result.usage()
        input_tokens = getattr(usage, "input_tokens", 0) or 0
        output_tokens = getattr(usage, "output_tokens", 0) or 0
    except Exception:
        logger.warning("autopilot_classify_usage_extract_failed", exc_info=True)
    return {
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "model_spec": CLASSIFIER_MODEL_SPEC,
    }


def _sanitize(output: MessageTriageOutput) -> MessageTriageOutput:
    """Clamp and normalize a raw model verdict into something safe to store.

    Three corrections the model gets wrong often enough to be worth handling
    here rather than in the prompt alone:

    * Confidence outside [0, 1] — clamped.
    * A ``claim`` object attached to a non-claims category, or a claims message
      with no claim object — the first is dropped, the second gets an empty one
      so downstream code never has to null-check.
    * An unclassified verdict carrying a confident-looking score, which would
      let a downstream floor check pass on a message the model just said it
      could not place. Unclassified is pinned to 0.
    """
    confidence = max(0.0, min(1.0, float(output.confidence or 0.0)))
    subtype = taxonomy.normalize_subtype(output.subtype)
    claim = output.claim

    if output.category is MessageCategory.unclassified:
        return output.model_copy(
            update={
                "confidence": 0.0,
                "subtype": "unknown",
                "claim": None,
                "fields": [],
            }
        )

    if output.category is MessageCategory.claims:
        claim = claim or ClaimFields()
    else:
        claim = None

    return output.model_copy(
        update={"confidence": confidence, "subtype": subtype, "claim": claim}
    )


async def classify_message(
    *,
    body: str,
    channel: str,
    sender: str,
    subject: str | None = None,
    attachments: list[str] | None = None,
    thread_context: str | None = None,
    known_subtypes: list[str] | None = None,
    today: date | None = None,
) -> tuple[MessageTriageOutput, dict]:
    """Classify one message and extract its structured fields.

    Returns ``(verdict, usage)`` where usage is
    ``{"input_tokens": int, "output_tokens": int, "model_spec": str}``.

    Raises ``ClassificationError`` when the model call fails after retries. The
    caller decides whether that is worth a Celery retry — for triage it is, but
    a permanent failure must not block the message from reaching the inbox.
    """
    trimmed = (body or "").strip()
    if not trimmed:
        # Nothing to read. Return an unclassified verdict rather than spending a
        # request — an attachment-only message still reaches the human queue.
        return (
            MessageTriageOutput(
                category=MessageCategory.unclassified,
                subtype="unknown",
                confidence=0.0,
                summary="Message has no readable text content.",
                reasoning="empty body",
            ),
            {
                "input_tokens": 0,
                "output_tokens": 0,
                "model_spec": CLASSIFIER_MODEL_SPEC,
            },
        )

    if len(trimmed) > MAX_BODY_CHARS:
        trimmed = trimmed[:MAX_BODY_CHARS] + "\n\n[... message truncated ...]"

    agent = _get_agent()
    prompt = _format_prompt(
        body=trimmed,
        channel=channel or "unknown",
        sender=sender or "unknown sender",
        subject=subject,
        attachments=attachments or [],
        thread_context=thread_context,
        known_subtypes=known_subtypes or [],
        today=today or date.today(),
    )
    result = await _run_with_retry(agent, prompt)
    return _sanitize(result.output), _extract_usage(result)
