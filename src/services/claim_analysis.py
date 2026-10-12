"""LLM helper that summarises a claim pipeline's activity timeline and
suggests next steps for the operator.

Mirrors the lightweight pattern used by
``src/services/unifiedchat_service/calls/summary.py``: a single pydantic-ai
Agent with a strict ``output_type`` so the API returns a typed JSON blob
the frontend can render as-is.

No DB, no event dispatch, no Celery — pure LLM call.
"""

from __future__ import annotations

from datetime import UTC, datetime
from functools import lru_cache

import structlog
from fleetmule_core.services.llm_models import profile_model
from fleetmule_core.services.usage.llm_usage import (
    answering_model_spec,
    llm_usage_from_result,
)
from fleetmule_core.settings import get_settings
from pydantic import BaseModel, Field
from pydantic_ai import Agent

logger = structlog.get_logger(__name__)


ANALYSIS_MODEL_SPEC = "gemini-2.5-flash"


class ClaimNextStep(BaseModel):
    action: str = Field(
        description=(
            "Concrete, imperative next step the operator should take — e.g. "
            "'Call the adjuster to confirm liability decision'. One sentence."
        )
    )
    rationale: str = Field(
        description=(
            "One short sentence explaining why this step follows from the "
            "activity timeline. Reference the specific event(s) that motivate "
            "it where possible."
        )
    )
    priority: str = Field(
        description=(
            "Priority bucket: 'high', 'medium', or 'low'. 'high' = blocks "
            "progress or has a deadline; 'medium' = standard follow-through; "
            "'low' = nice-to-have."
        )
    )


class ClaimAnalysisOutput(BaseModel):
    summary: str = Field(
        description=(
            "3-6 sentence narrative summary of where the claim stands. "
            "Cover: current stage, what's been done, who is involved, any "
            "open dollar amounts, and what is blocking progress."
        )
    )
    key_points: list[str] = Field(
        default_factory=list,
        description=(
            "Bullet points of the most important facts from the timeline. "
            "Keep each under 20 words."
        ),
    )
    next_steps: list[ClaimNextStep] = Field(
        default_factory=list,
        description=(
            "Ordered list of next steps. Suggest 2-5. Order high-priority first."
        ),
    )


@lru_cache(maxsize=1)
def _create_analysis_agent() -> Agent[None, ClaimAnalysisOutput]:
    s = get_settings()
    if not s.GOOGLE_API_KEY:
        raise RuntimeError("APP_GOOGLE_API_KEY must be set to use Google AI agents")
    return Agent(
        profile_model(
            "claim_analysis", provider_keys={"google_api_key": s.GOOGLE_API_KEY}
        ),
        output_type=ClaimAnalysisOutput,
        system_prompt=(
            "You are Molly, an AI claims analyst for a trucking insurance "
            "operations team. You are reviewing the activity timeline for a "
            "single claim and helping the operator decide what to do next.\n\n"
            "Hard rules:\n"
            "1. Ground every statement in the timeline you are given. Do not "
            "invent facts, parties, dollar amounts, or dates.\n"
            "2. The summary must be neutral and factual — not advisory. "
            "Recommendations go in next_steps only.\n"
            "3. Next steps must be concrete and actionable — name the party, "
            "the artifact, or the system to update. Avoid generic advice "
            "like 'follow up' or 'review the file'.\n"
            "4. If the timeline is empty or there is nothing meaningful to "
            "say, return a short summary explaining that and leave "
            "next_steps empty.\n"
            "5. Prefer concise bullets over long prose."
        ),
    )


class _LazyAnalysisAgent:
    def __getattr__(self, name: str):
        return getattr(_create_analysis_agent(), name)


_analysis_agent: Agent[None, ClaimAnalysisOutput] = _LazyAnalysisAgent()  # type: ignore[assignment]


def _fmt_event(event: dict) -> str:
    """Render a single timeline event as a single-line bullet for the prompt."""
    occurred_at = event.get("occurred_at") or ""
    if isinstance(occurred_at, datetime):
        occurred_at = occurred_at.isoformat()
    event_type = event.get("event_type", "event")
    actor = event.get("actor_name") or "system"
    body = (event.get("body") or "").strip()
    payload = event.get("payload") or {}

    pieces = [f"[{occurred_at}] {event_type} by {actor}"]
    if body:
        pieces.append(f"— {body}")
    if payload:
        # Render payload keys inline; truncate to avoid bloat.
        payload_str = ", ".join(
            f"{k}={v}" for k, v in payload.items() if v not in (None, "")
        )
        if payload_str:
            pieces.append(f"({payload_str})")
    return " ".join(pieces)


def _format_timeline(events: list[dict]) -> str:
    if not events:
        return "(no events recorded yet)"
    # Show oldest first so the model sees the progression naturally.
    ordered = sorted(events, key=lambda e: e.get("occurred_at") or "")
    return "\n".join(f"- {_fmt_event(e)}" for e in ordered)


def _format_claim_context(
    claim: dict, stakeholders: list[dict], estimates: list[dict]
) -> str:
    lines: list[str] = []
    stage = claim.get("stage")
    claim_number = claim.get("claim_number")
    claim_type = claim.get("claim_type")
    liability = claim.get("liability")
    deductible = claim.get("deductible_amount")
    settlement = claim.get("settlement_amount")

    lines.append(f"Current stage: {stage}")
    if claim_number:
        lines.append(f"Claim number: {claim_number}")
    if claim_type:
        lines.append(f"Claim type: {claim_type}")
    if liability:
        lines.append(f"Liability: {liability}")
    if deductible is not None:
        lines.append(f"Deductible: ${deductible}")
    if settlement is not None:
        lines.append(f"Settlement: ${settlement}")

    if stakeholders:
        lines.append("Stakeholders:")
        for s in stakeholders:
            role = s.get("custom_role") or s.get("role") or "contact"
            name = s.get("name") or "(unnamed)"
            company = s.get("company")
            who = f"{name}" + (f" / {company}" if company else "")
            lines.append(f"  - {role}: {who}")

    if estimates:
        lines.append("Estimates:")
        for e in estimates:
            kind = e.get("kind")
            amount = e.get("amount")
            est_status = e.get("status")
            party = e.get("party")
            tail = f" from {party}" if party else ""
            lines.append(f"  - {kind} ${amount} ({est_status}){tail}")

    return "\n".join(lines)


async def analyze_claim_timeline(
    claim: dict,
    events: list[dict],
    stakeholders: list[dict],
    estimates: list[dict],
    usage_out: dict | None = None,
) -> dict:
    """Run the analysis LLM over a claim's full activity timeline.

    Returns a JSON-serialisable blob:

        {
            "summary": str,
            "key_points": list[str],
            "next_steps": [{action, rationale, priority}],
            "model_spec": str,
            "generated_at": iso8601,
        }

    ``usage_out``, when given, is filled with ``input_tokens``,
    ``output_tokens`` and ``model_spec`` (the model that answered) so the
    caller can record the spend.

    Raises whatever the underlying agent raises so the caller can decide how
    to surface failures to the UI.
    """
    prompt = (
        "Claim context:\n"
        f"{_format_claim_context(claim, stakeholders, estimates)}\n\n"
        "Activity timeline (oldest first):\n"
        f"{_format_timeline(events)}\n\n"
        "Produce: (a) a factual summary of where the claim stands, "
        "(b) bullet-point key facts, and (c) the next 2-5 concrete steps "
        "the operator should take to move the claim forward."
    )

    result = await _analysis_agent.run(prompt)
    output = result.output
    model_spec = answering_model_spec(result, ANALYSIS_MODEL_SPEC)
    if usage_out is not None:
        usage = llm_usage_from_result(result, ANALYSIS_MODEL_SPEC)
        usage_out.update(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            model_spec=usage.model_spec,
            cost_usd=usage.cost,
        )

    return {
        "summary": output.summary,
        "key_points": list(output.key_points),
        "next_steps": [step.model_dump() for step in output.next_steps],
        "model_spec": model_spec,
        "generated_at": datetime.now(UTC).isoformat(),
    }
