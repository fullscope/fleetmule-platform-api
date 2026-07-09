"""Coordinator for chat-file extraction.

``extract_for_chat`` is the single async entrypoint the chat route calls per
attached file. It handles decoding, thread-pool offload of the CPU-bound
extractor, char-budget summarization handoff, and optional live-status
narration back to the user.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Awaitable, Callable

import structlog

from src.utils.extractors.base import (
    ExtractBudget,
    Extracted,
    ExtractOutcome,
    Rejected,
    Summarized,
)
from src.utils.extractors.registry import LEGACY_XLS_MIME, get_extractor

logger = structlog.get_logger(__name__)

# Skip the "Reading…" narration for files smaller than this — tiny files
# finish faster than the browser can render the chip and the noise hurts UX.
_NARRATE_ABOVE_BYTES: int = 64 * 1024

# Cap the question hint before forwarding to the summarizer. Longer prompts
# waste tokens without meaningfully improving relevance.
_QUESTION_HINT_MAX_CHARS: int = 500


ProgressCallback = Callable[[str], Awaitable[None]]


def _format_bytes(n: int) -> str:
    """Format ``n`` bytes as a short user-facing string ("512 KB", "10 MB")."""
    if n >= 1024 * 1024:
        return f"{n // (1024 * 1024)} MB"
    if n >= 1024:
        return f"{n // 1024} KB"
    return f"{n} bytes"


def decode_data_url(url: str) -> bytes:
    """Decode a base64 ``data:`` URL (or plain base64 string) to raw bytes.

    Raises:
        ValueError: URL is not a base64-encoded ``data:`` URL, or the
            payload is not valid base64.
    """
    if url.startswith("data:"):
        if ";base64," not in url:
            raise ValueError("Only base64-encoded data URLs are supported")
        _, encoded = url.split(";base64,", 1)
    else:
        encoded = url
    return base64.b64decode(encoded, validate=True)


async def _fire_progress(on_progress: ProgressCallback | None, message: str) -> None:
    if on_progress is None:
        return
    try:
        await on_progress(message)
    except Exception:
        # A narration failure must never sink the extraction path.
        logger.warning("extractor_progress_callback_failed", exc_info=True)


async def extract_for_chat(
    *,
    url: str,
    mime: str,
    filename: str,
    budget: ExtractBudget,
    question_hint: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> ExtractOutcome:
    """Turn one attached file into an ``ExtractOutcome``.

    Args:
        url: The attachment's ``data:`` URL (base64) from the chat request.
        mime: The MIME type the client declared for the file.
        filename: Display name (used in narration + persisted metadata).
        budget: Char + byte thresholds for this file.
        question_hint: Recent user message forwarded to the summarizer when
            summarization runs — biases the summary toward relevant
            sections. Truncated internally.
        on_progress: Optional async callback that receives short status
            strings like ``"Reading big.xlsx…"``.

    Returns:
        One of ``Extracted`` | ``Summarized`` | ``Rejected``.
    """
    extractor = get_extractor(mime)
    if extractor is None:
        if mime == LEGACY_XLS_MIME:
            return Rejected(
                reason=(
                    "legacy .xls format cannot be read directly. Please save "
                    "as .xlsx (Excel Workbook) and upload again."
                ),
                extractor=None,
            )
        return Rejected(
            reason=f"no extractor registered for MIME type {mime!r}.",
            extractor=None,
        )

    try:
        data = await asyncio.to_thread(decode_data_url, url)
    except ValueError as exc:
        logger.warning(
            "extractor_decode_failed",
            filename=filename,
            mime=mime,
            error=str(exc),
        )
        return Rejected(
            reason="could not be decoded. Please try re-uploading.",
            extractor=extractor.name,
        )

    effective_cap = min(budget.hard_bytes_cap, extractor.max_bytes)
    if len(data) > effective_cap:
        return Rejected(
            reason=(
                f"too large. Maximum supported size is {_format_bytes(effective_cap)}."
            ),
            extractor=extractor.name,
        )

    if len(data) >= _NARRATE_ABOVE_BYTES:
        await _fire_progress(on_progress, f"Reading {filename}…")

    try:
        result = await asyncio.to_thread(extractor.extract, data, filename)
    except Exception:
        logger.warning(
            "extractor_extract_failed",
            filename=filename,
            mime=mime,
            extractor=extractor.name,
            exc_info=True,
        )
        return Rejected(
            reason=("could not be read. Please check the file format and try again."),
            extractor=extractor.name,
        )

    original_chars = len(result.text)
    if original_chars <= budget.char_budget:
        return Extracted(
            text=result.text,
            extractor=result.extractor,
            original_chars=original_chars,
        )

    await _fire_progress(on_progress, f"Summarizing {filename}…")

    # Lazy import avoids pulling pydantic-ai at module load time and lets
    # the extractor package be unit-tested without fleetmule-agents.
    from fleetmule_agents.tools.docs import summarize_document  # noqa: PLC0415

    stripped_hint = question_hint.strip() if question_hint else ""
    trimmed_hint = stripped_hint[:_QUESTION_HINT_MAX_CHARS] or None

    try:
        summary_result = await summarize_document(
            result.text,
            filename=filename,
            target_chars=budget.summary_target_chars,
            question_hint=trimmed_hint,
        )
    except Exception:
        logger.warning(
            "extractor_summarize_failed",
            filename=filename,
            mime=mime,
            original_chars=original_chars,
            exc_info=True,
        )
        return Rejected(
            reason=("too large to summarize. Please attach a smaller version."),
            extractor=result.extractor,
        )

    return Summarized(
        summary=summary_result.summary,
        extractor=result.extractor,
        original_chars=original_chars,
        summary_chars=len(summary_result.summary),
        model=summary_result.model,
    )
