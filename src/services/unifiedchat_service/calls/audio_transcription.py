"""Helper that transcribes call-recording audio into speaker-labelled dialogue.

This is a pure LLM helper — no DB, no event dispatch, no Celery — the audio
counterpart to ``summary.summarise_dialogue``. It feeds the recording's audio
bytes to Gemini and returns a ``Speaker: text`` transcript in the same string
shape that ``CallTranscriptCompletedService`` writes for Twilio, so the rest of
the pipeline (the call bubble modal, ``CallSummaryService``) is provider-blind.

Twilio gets its dialogue from Voice Intelligence's per-channel sentences, which
are deterministically labelled by call direction. RingCentral recordings are a
single mixed track with no channel split, so we lean on the model to diarise
two-party calls and pass the known participant labels as hints. The output
degrades to ``Speaker 1`` / ``Speaker 2`` when the model can't tell the parties
apart — the same fallback the summary prompt already tolerates.
"""

from __future__ import annotations

import structlog
from fleetmule_core.services.llm_models import profile_model
from fleetmule_core.services.usage.llm_usage import answering_model_spec
from fleetmule_core.settings import get_settings
from pydantic_ai import Agent, BinaryContent

logger = structlog.get_logger(__name__)

TRANSCRIPTION_MODEL_SPEC = "gemini-2.5-flash"


def _create_transcription_agent() -> Agent[None, str]:
    s = get_settings()
    if not s.GOOGLE_API_KEY:
        raise RuntimeError("APP_GOOGLE_API_KEY must be set to use Google AI agents")
    return Agent(
        profile_model(
            "transcription", provider_keys={"google_api_key": s.GOOGLE_API_KEY}
        ),
        output_type=str,
        system_prompt=(
            "You transcribe a recorded phone call between a trucking operator "
            "and an outside party (typically a candidate, driver, or contact). "
            "Produce a verbatim transcript of the spoken words.\n\n"
            "Hard rules:\n"
            "1. Output ONLY the transcript — no preamble, headings, summary, "
            "or commentary.\n"
            "2. Put each speaker turn on its own line, prefixed with the "
            "speaker label followed by ': '.\n"
            "3. Use the participant labels provided in the user message when "
            "you can confidently tell who is speaking (the trucking operator "
            "vs. the outside party). If you cannot tell two speakers apart, "
            "label them 'Speaker 1' and 'Speaker 2' consistently instead of "
            "guessing.\n"
            "4. Merge consecutive lines from the same speaker into one line.\n"
            "5. Transcribe what is actually said; do not paraphrase, "
            "translate, or invent content. If the audio is silent or "
            "unintelligible, return an empty string."
        ),
    )


class _LazyTranscriptionAgent:
    def __getattr__(self, name: str):
        return getattr(_create_transcription_agent(), name)


_transcription_agent: Agent[None, str] = _LazyTranscriptionAgent()  # type: ignore[assignment]


async def transcribe_audio(
    audio: bytes,
    *,
    media_type: str = "audio/mpeg",
    operator_label: str = "",
    customer_label: str = "",
) -> tuple[str, dict]:
    """Run the transcription LLM on recording audio and return ``(dialogue, usage)``.

    ``dialogue`` is the newline-joined ``<label>: <text>`` transcript (possibly
    empty for silent audio). ``operator_label`` / ``customer_label`` are
    optional speaker hints — typically ``Name (+phone)`` — that the model uses
    to label turns; pass empty strings to let it fall back to ``Speaker N``.

    ``usage`` mirrors ``summarise_dialogue``'s shape so the caller can record a
    ``uc_call_transcription`` usage row::

        {"input_tokens": int, "output_tokens": int, "model_spec": str}

    Raises whatever the underlying agent call raises so the caller can decide
    whether to mark the transcript failed.
    """
    hint_lines = []
    if operator_label:
        hint_lines.append(f"- Trucking operator: {operator_label}")
    if customer_label:
        hint_lines.append(f"- Outside party: {customer_label}")
    hint = (
        (
            "Known participants (use these labels when you can tell who speaks):\n"
            + "\n".join(hint_lines)
            + "\n\n"
        )
        if hint_lines
        else ""
    )
    prompt = f"{hint}Transcribe the attached call recording."

    result = await _transcription_agent.run(
        [prompt, BinaryContent(data=audio, media_type=media_type)]
    )
    dialogue = (result.output or "").strip()

    input_tokens = 0
    output_tokens = 0
    try:
        usage = result.usage
        input_tokens = getattr(usage, "input_tokens", 0) or 0
        output_tokens = getattr(usage, "output_tokens", 0) or 0
    except Exception:
        logger.warning("call_transcription_usage_extract_failed", exc_info=True)

    return dialogue, {
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        # The leg that answered, not the profile's primary.
        "model_spec": answering_model_spec(result, TRANSCRIPTION_MODEL_SPEC),
    }
