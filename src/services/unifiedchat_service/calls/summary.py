"""Helper that summarises a call transcript and suggests follow-up actions.

This is a pure LLM helper — no DB, no event dispatch, no Celery. It is
called by ``CallSummaryService``, which every recorded call reaches once its
transcript lands (see ``queue_summary_for_transcript``).

Suggested actions are constrained to
``fleetmule_core.constants.call_summary_actions.CALL_SUMMARY_ACTIONS`` —
hallucinated codes are filtered out before the dict is returned, so the
caller can persist the result as-is and the UI never has to render an
action it can't act on.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

import structlog
from fleetmule_core.services.llm_models import profile_model
from fleetmule_core.services.usage.llm_usage import (
    LlmUsage,
    llm_usage_from_result,
)
from fleetmule_core.settings import get_settings
from pydantic import BaseModel, Field
from pydantic_ai import Agent

from src.services.unifiedchat_service.calls.summary_actions import (
    CALL_SUMMARY_ACTION_BY_CODE,
    CALL_SUMMARY_ACTION_CODES,
    CALL_SUMMARY_ACTIONS,
)

logger = structlog.get_logger(__name__)


class SuggestedAction(BaseModel):
    code: str = Field(description="Action code from the provided catalog.")
    rationale: str = Field(
        description="One-sentence reason this action follows from the call."
    )
    score: float = Field(
        description=(
            "Confidence score in [0, 1] for how strongly the call motivates "
            "this action. Higher = more directly supported by the dialogue."
        ),
        ge=0.0,
        le=1.0,
    )
    parameters: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Typed parameters for this action. The schema for each action "
            "code is enumerated in the user prompt under 'parameters'. Only "
            "include keys defined for this code; omit (do not invent) fields "
            "you can't extract from the dialogue. The frontend uses these "
            "parameters to prefill the destination form."
        ),
    )


class CallSummaryOutput(BaseModel):
    headline: str = Field(
        description=(
            "What the call was about in 3-7 words, no trailing period — the "
            "label the inbox shows under the call, e.g. 'Road test set for "
            "Monday' or 'Driver asked about home time'."
        )
    )
    summary: str = Field(description="2-4 sentence narrative summary of the call.")
    key_points: list[str] = Field(
        default_factory=list,
        description="Short bullet points covering distinct facts from the call.",
    )
    suggested_actions: list[SuggestedAction] = Field(default_factory=list)


@lru_cache(maxsize=1)
def _create_summary_agent() -> Agent[None, CallSummaryOutput]:
    s = get_settings()
    if not s.GOOGLE_API_KEY:
        raise RuntimeError("APP_GOOGLE_API_KEY must be set to use Google AI agents")
    return Agent(
        profile_model(
            "call_summary", provider_keys={"google_api_key": s.GOOGLE_API_KEY}
        ),
        output_type=CallSummaryOutput,
        system_prompt=(
            "You are an analyst summarising a recorded phone call between a "
            "trucking operator and an outside party (typically a candidate, "
            "driver, or contact). Produce a very short headline, a concise, "
            "neutral summary, the most important factual points raised, and "
            "follow-up actions the operator should take.\n\n"
            "If nothing of substance was said — only a voicemail greeting, "
            "silence, or a line that dropped before anyone spoke — leave "
            "headline, summary and key_points empty rather than describing "
            "the empty call.\n\n"
            "Hard rules for suggested_actions:\n"
            "1. The 'code' field MUST be one of the action codes provided "
            "in the user message. Do NOT invent codes.\n"
            "2. Only suggest actions that the call content directly "
            "motivates — leave the list empty if nothing applies. Do NOT "
            "pad with weakly-justified suggestions.\n"
            "3. Prefer specific actions over generic ones. If the caller "
            "agreed to schedule a road test, suggest 'schedule_road_test', "
            "not 'create_task'.\n"
            "4. Each rationale must quote or paraphrase the part of the "
            "call that motivates it.\n"
            "5. Assign each action a 'score' in [0, 1] reflecting how "
            "directly the dialogue motivates it (1.0 = explicit ask, "
            "0.5 = reasonable inference, <0.3 = weak — drop it).\n"
            "6. Suggest at most 3 actions. Only the top 3 by score will be "
            "kept — do not pad to fill the cap.\n"
            "7. Populate `parameters` using the schema printed for that "
            "action code in the user message. Use exactly the keys shown "
            "(no extras, no renames). Omit keys you cannot extract from "
            "the dialogue rather than guessing. Dates must be ISO "
            "'YYYY-MM-DD'. Enum-typed fields must use one of the listed "
            "values verbatim."
        ),
    )


class _LazySummaryAgent:
    def __getattr__(self, name: str):
        return getattr(_create_summary_agent(), name)


_summary_agent: Agent[None, CallSummaryOutput] = _LazySummaryAgent()  # type: ignore[assignment]


def _format_action_catalog() -> str:
    lines = ["Allowed action codes (pick `code` from this list only):"]
    for action in CALL_SUMMARY_ACTIONS:
        ctx = (
            f" — needs {', '.join(action.required_context)}"
            if action.required_context
            else ""
        )
        lines.append(f"- {action.code} [{action.domain}]: {action.description}{ctx}")
        lines.append(f"    parameters: {action.parameters_schema}")
    return "\n".join(lines)


MAX_SUGGESTED_ACTIONS = 3


def _coerce_actions(actions: list[SuggestedAction]) -> list[dict]:
    """Drop hallucinated codes, keep top N by score, serialise for storage."""
    ranked = sorted(actions, key=lambda a: a.score, reverse=True)
    out: list[dict] = []
    for a in ranked:
        if a.code not in CALL_SUMMARY_ACTION_CODES:
            logger.info("call_summary_dropped_unknown_action", code=a.code)
            continue
        meta = CALL_SUMMARY_ACTION_BY_CODE[a.code]
        out.append(
            {
                "id": uuid.uuid4().hex,
                "code": a.code,
                "label": meta.label,
                "domain": meta.domain,
                "required_context": list(meta.required_context),
                "rationale": a.rationale,
                "score": a.score,
                "parameters": a.parameters,
                "executed_at": None,
                "executed_by_user_id": None,
                "executed_resource_ref": None,
            }
        )
        if len(out) >= MAX_SUGGESTED_ACTIONS:
            break
    return out


SUMMARY_MODEL_SPEC = "gemini-2.5-flash"


async def summarise_dialogue(dialogue: str) -> tuple[dict, dict]:
    """Run the summary LLM on a transcript and return ``(blob, usage)``.

    ``blob`` matches the shape ``CallTranscriptionService`` writes to
    ``content_attributes.data.summary`` so it can be inlined directly:

        {
            "status": "ready",
            "headline": str,
            "summary": str,
            "key_points": list[str],
            "suggested_actions": [{code, label, domain, rationale, score, parameters}],
            "completed_at": iso8601,
        }

    ``usage`` is the token usage from the LLM call so the caller can record
    a ``uc_call_summary`` usage row::

        {"input_tokens": int, "output_tokens": int, "model_spec": str,
        "cost_usd": Decimal | None}

    Raises whatever the underlying agent call raises so the caller can
    decide whether to mark the summary as failed or fail the whole task.
    """
    prompt = (
        f"{_format_action_catalog()}\n\n"
        "Call transcript (each line begins with 'Speaker 1:' or "
        "'Speaker 2:' — speaker identities are not labelled, infer "
        "from context whether they're the operator or the outside "
        "party):\n\n"
        f"{dialogue}"
    )
    result = await _summary_agent.run(prompt)
    output = result.output

    try:
        usage = llm_usage_from_result(result, SUMMARY_MODEL_SPEC)
    except Exception:
        logger.warning("call_summary_usage_extract_failed", exc_info=True)
        usage = LlmUsage(0, 0, SUMMARY_MODEL_SPEC, cost=None)

    blob = {
        "status": "ready",
        "headline": output.headline.strip(),
        "summary": output.summary.strip(),
        "key_points": list(output.key_points),
        "suggested_actions": _coerce_actions(output.suggested_actions),
        "completed_at": datetime.now(UTC).isoformat(),
    }
    return blob, {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        # The leg that answered, not the profile's primary.
        "model_spec": usage.model_spec,
        "cost_usd": usage.cost,
    }
