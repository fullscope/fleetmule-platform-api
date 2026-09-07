"""What the autopilot reads as a message's text, whatever channel it came in on.

Every channel ends up as one string the classifier can read, and the rules for
producing that string are not the same per channel:

* **email** — the part that was actually written now. The quoted thread is
  supplied separately as ``thread_context``; leaving it in the body too makes
  the longest matter in the chain outweigh the new one.
* **phone_call** — the transcript, which lives under
  ``content_attributes["data"]`` rather than in ``content``. The message's own
  ``content`` is a placeholder written at ring time ("Incoming call from
  +1555…") and is deliberately *not* a fallback: it says nothing about the call
  and would classify as noise.
* **sms / telegram** — the text as sent.

This lives in its own module because two callers must agree on it, and they sit
in different packages: the triage service renders the body it classifies, and
the event listener asks whether there is anything worth classifying *before*
enqueueing the work. When those two disagree the failure is silent — the
listener schedules a run that the renderer then hands an empty string, which
short-circuits to ``unclassified`` and burns the message's one shot at triage.
"""

from __future__ import annotations

from fleetmule_core.models.uc_message import UcMessage

from src.utils.email_quotes import strip_quoted_reply

__all__ = ["render_message_body", "has_readable_content"]


def render_message_body(message: UcMessage) -> str:
    """The text the classifier reads for this message. May be empty."""
    if message.content_type == "voice_call":
        return _render_call(message)
    return strip_quoted_reply(message.content or "")


def _render_call(message: UcMessage) -> str:
    """A call's content: its transcript, else its summary, else nothing.

    The transcript is preferred; the generated call summary is the fallback for
    a call whose transcription failed, since "the adjuster called about claim X"
    is plenty to classify on. A call that has neither yet renders empty — it is
    a call still ringing, and the transcript arrives minutes later on its own
    ``MESSAGE_UPDATED``.
    """
    data = (message.content_attributes or {}).get("data") or {}
    transcript = data.get("transcript") or {}
    dialogue = (transcript.get("dialogue") or "").strip()
    if dialogue:
        return f"(call transcript)\n{dialogue}"
    # The blob written by ``calls/summary_service`` — its own "summary" key
    # holds the narrative text.
    summary_blob = data.get("summary") or {}
    return str(summary_blob.get("summary") or "").strip()


def has_readable_content(message: UcMessage) -> bool:
    """Is there anything on this message worth spending a classification on?

    Text or files. Files count on their own because an attachment-only message
    is still evidence — a claim notice PDF with an empty covering email is a
    real shape — and the classifier is told the filenames.
    """
    if render_message_body(message).strip():
        return True
    attrs = message.content_attributes or {}
    return bool(attrs.get("attachments") or attrs.get("telegram_file_id"))
