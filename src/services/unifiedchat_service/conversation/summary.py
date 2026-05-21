"""LLM helper that produces a current-status summary of a conversation.

Pure helper — no DB, no event dispatch. Called by
``ConversationSummaryService`` after it has loaded the conversation's
message history and the most-recent prior summary (if any).

Significance is decided by the model itself: it returns
``is_significant=False`` when the latest content adds nothing meaningful
on top of the previous summary (greetings, "ok thanks", read receipts,
etc.). The caller skips writing an activity row when significance is
false, so trivial pings don't pollute the driver's Activity tab.
"""

from __future__ import annotations

from functools import lru_cache

import structlog
from fleetmule_core.settings import get_settings
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider

logger = structlog.get_logger(__name__)


SUMMARY_MODEL_SPEC = "gemini-2.5-flash"


class ConversationSummaryOutput(BaseModel):
    is_significant: bool = Field(
        description=(
            "True only when the most recent content materially advances the "
            "story beyond the previous summary. False for greetings, "
            "acknowledgements, simple thanks, read receipts, or any "
            "exchange that does not change what we know about the driver."
        )
    )
    summary: str | None = Field(
        default=None,
        description=(
            "3-4 sentence current-status summary describing what is "
            "happening with this driver/candidate right now. Required when "
            "is_significant=True; omit otherwise."
        ),
    )
    topics: list[str] = Field(
        default_factory=list,
        description=(
            "Up to 5 short topic tags (1-3 words each) describing the "
            "themes of the current state, e.g. 'scheduling', "
            "'documents pending', 'pay question'."
        ),
    )
    reason_skipped: str | None = Field(
        default=None,
        description=(
            "When is_significant=False, a brief reason describing why the "
            "new content does not warrant updating the summary."
        ),
    )


_SYSTEM_PROMPT = (
    "You analyse a trucking carrier's conversation with a driver or "
    "candidate (DOT-regulated commercial driving). You produce a 3-4 "
    "sentence CURRENT-STATUS summary describing what is happening with "
    "this driver right now — open questions, agreed next steps, blockers, "
    "schedule changes, decisions, document requests, or escalations.\n\n"
    "Significance rules — set is_significant=false when the latest "
    "content adds NO meaningful information beyond the previous summary:\n"
    "- Greetings, small talk, social pleasantries ('hi', 'hello', "
    "'how are you', 'thanks', 'no problem').\n"
    "- Bare acknowledgements ('ok', 'got it', 'sounds good').\n"
    "- Read receipts and delivery status updates.\n"
    "- Pure repeats of what's already in the previous summary.\n"
    "- Empty or near-empty messages (single emoji, etc.).\n\n"
    "Set is_significant=true ONLY when the latest content adds something "
    "the operator should know — a schedule change, an answer to a pending "
    "question, a new question raised, a problem reported, an agreement "
    "reached, a document mention, a refusal, an availability update, an "
    "escalation, or any concrete fact not already reflected.\n\n"
    "Style for the summary field (only when significant):\n"
    "- 3-4 short sentences, neutral tone, no bullet lists.\n"
    "- Describe the CURRENT state, not the history of every message.\n"
    "- Lead with the most operationally relevant fact.\n"
    "- Never invent facts. Never quote PII (SSN, license numbers).\n"
    "- Refer to the driver by name when available; otherwise 'the driver' "
    "or 'the candidate'.\n\n"
    "When is_significant=false, leave summary=null and populate "
    "reason_skipped with a short reason (e.g. 'only a greeting', "
    "'duplicate of prior summary')."
)


@lru_cache(maxsize=1)
def _create_summary_agent() -> Agent[None, ConversationSummaryOutput]:
    s = get_settings()
    if not s.GOOGLE_API_KEY:
        raise RuntimeError("APP_GOOGLE_API_KEY must be set to use Google AI agents")
    provider = GoogleProvider(api_key=s.GOOGLE_API_KEY)
    return Agent(
        GoogleModel("gemini-2.5-flash", provider=provider),
        output_type=ConversationSummaryOutput,
        system_prompt=_SYSTEM_PROMPT,
    )


class _LazySummaryAgent:
    def __getattr__(self, name: str):
        return getattr(_create_summary_agent(), name)


_summary_agent: Agent[None, ConversationSummaryOutput] = _LazySummaryAgent()  # type: ignore[assignment]


def _format_prompt(prior_summary: str | None, transcript: str) -> str:
    parts: list[str] = []
    if prior_summary:
        parts.append(
            "Previous summary (the current understanding of this driver's "
            "status before the latest activity):\n"
            f"{prior_summary}"
        )
    else:
        parts.append(
            "Previous summary: (none — this is the first time we are "
            "summarising this conversation)"
        )
    parts.append(
        "Conversation transcript (oldest first; each line is one message "
        "tagged with channel, direction, timestamp, and sender):\n\n"
        f"{transcript}"
    )
    parts.append(
        "Produce the structured output. Remember: only mark "
        "is_significant=true if the LATEST content adds something the "
        "operator should know that is not already in the previous summary."
    )
    return "\n\n".join(parts)


async def summarise_conversation(
    prior_summary: str | None,
    transcript: str,
) -> tuple[ConversationSummaryOutput, dict]:
    """Run the summarisation agent and return ``(output, usage)``.

    ``usage`` is the LLM token usage dict::

        {"input_tokens": int, "output_tokens": int, "model_spec": str}

    Raises whatever the underlying agent call raises so the caller can
    decide whether to retry or fail the task.
    """
    prompt = _format_prompt(prior_summary, transcript)
    result = await _summary_agent.run(prompt)
    output = result.output

    input_tokens = 0
    output_tokens = 0
    try:
        usage = result.usage()
        input_tokens = getattr(usage, "input_tokens", 0) or 0
        output_tokens = getattr(usage, "output_tokens", 0) or 0
    except Exception:
        logger.warning("conversation_summary_usage_extract_failed", exc_info=True)

    if output.is_significant and not (output.summary and output.summary.strip()):
        # Defensive: the model claimed significance but produced no
        # summary. Treat it as not-significant rather than writing an
        # empty activity row.
        logger.info("conversation_summary_significant_but_empty")
        output = output.model_copy(
            update={
                "is_significant": False,
                "reason_skipped": "model returned empty summary",
            }
        )

    return output, {
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "model_spec": SUMMARY_MODEL_SPEC,
    }
