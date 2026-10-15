"""Rules for personal schedules: a user's own Molly runs, not a carrier's.

A personal schedule is a ``ScheduledTask`` with ``scope = "personal"``,
``client_id`` NULL and ``created_by`` the owner. It reuses the ``cron_agent``
task type and the schedule maths in :mod:`src.services.schedule_service`; what
lives here is what is *personal*: the limits, the delivery defaults, the
instructions the run is given, and the plain "remind me to X" shortcut.

The scope value is written as a string, not imported from ``fleetmule-core``:
the member arrives with the core release that carries the column, and this
module is on the start-up import chain (see ``tests/unit/test_src_imports_at_the_pin.py``).
"""

from __future__ import annotations

import re
from typing import Any

#: ``ScheduledTask.scope`` of a personal schedule (core's ``ScheduledTaskScope``).
PERSONAL_SCOPE = "personal"

#: Active personal schedules one user may hold.
MAX_ACTIVE_SCHEDULES = 20

#: Shortest repeat for an ``interval`` personal schedule, in minutes.
MIN_INTERVAL_MINUTES = 60

#: Longest instruction (matches the carrier AI Agent automation).
MAX_PROMPT_CHARS = 2000

#: Channels a personal schedule can deliver to. Both reach the owner only.
ALLOWED_CHANNELS = ("telegram", "in_app")

#: ``PlatformDeps.metadata`` key set on a personal run, for the agents package
#: (D3): confirmation-gated and critical tools must refuse instead of proposing.
PERSONAL_RUN_METADATA_KEY = "personal_schedule"

#: Marker a personal run puts at the top of its report when it skipped a
#: critical action. Stable text: tests and the web tab may look for it.
INCOMPLETE_MARKER = "WORK INCOMPLETE"

#: The phrase that ends a plain reminder's text; see :func:`reminder_text`.
_REMINDER_RE = re.compile(
    r"^\s*(?:please\s+)?remind\s+me\s+(?:to|that|about|of)\s+(?P<text>.+?)\s*[.!]?\s*$",
    re.IGNORECASE | re.DOTALL,
)
#: A reminder that also asks for work ("... and send me the list") is a real
#: task and gets the model.
_WORK_WORDS = re.compile(
    r"\b(and|then|also|after that|send|list|summari[sz]e|report|check (?:all|every)|"
    r"find|show|tell|give|create|update|delete|pull|compile|review all)\b",
    re.IGNORECASE,
)
_REMINDER_MAX_CHARS = 200


def reminder_text(prompt: str | None, schedule_type: Any) -> str | None:
    """The text to deliver when *prompt* is nothing but "remind me to X".

    Only a ``once`` schedule qualifies, and only a short instruction of the form
    ``Remind me to|that|about|of <X>`` (or ``Reminder: <X>``) that asks for no
    work of its own. Anything else returns ``None`` and runs the full model
    turn. A reminder runs without a model call: it costs nothing and cannot be
    slow, and the user wrote the text.
    """
    if not prompt or str(getattr(schedule_type, "value", schedule_type)) != "once":
        return None
    text = prompt.strip()
    if len(text) > _REMINDER_MAX_CHARS or "\n" in text:
        return None
    if text.lower().startswith("reminder:"):
        subject = text[len("reminder:") :].strip()
    else:
        match = _REMINDER_RE.match(text)
        if match is None:
            return None
        subject = match.group("text").strip()
    if not subject or _WORK_WORDS.search(subject):
        return None
    return f"Reminder: {subject}"


def build_personal_instructions(
    *,
    user_name: str,
    user_id: int,
    timezone: str | None,
    carriers: list[tuple[int, str]],
) -> str:
    """The run's ``instructions`` for a personal schedule (plan decision 3).

    Passed to ``Molly.run_unattended`` after the orchestrator's shared prompt.
    """
    if carriers:
        companies = "; ".join(f"{name} (client_id={cid})" for cid, name in carriers)
    else:
        companies = "none (the user has no company memberships)"
    return (
        "UNATTENDED PERSONAL SCHEDULE - you are working for "
        f"{user_name} (user_id={user_id}), who set this schedule up for "
        "themselves. It is not tied to one company, so there is no active "
        "company: reach the user's companies through the company argument of "
        "your delegations or query_records(companies=...). The user's "
        f"companies: {companies}. The user's timezone is {timezone or 'UTC'}. "
        "Nobody is present to answer questions or confirm anything.\n"
        "- NEVER ask a question or request clarification. State any assumption "
        "you make and proceed. If the task cannot be done without an answer, "
        "say exactly what is missing as your final report and stop.\n"
        "- Your final text is delivered to the user, and only to the user, by "
        "the platform. Do NOT use any messaging or delivery tool (Telegram, "
        "email, SMS, notifications) and never contact anyone else.\n"
        "- There are no approvals in this run. Ordinary reads and writes the "
        "instruction asks for go ahead without confirmation.\n"
        "- CRITICAL actions are never done here: deleting anything; money "
        "(paid orders, payments, charges); messages to anyone other than the "
        "user; e-signature sends; changes to workspace-wide connector "
        "settings. Do not do it and do not ask. Finish the rest of the task, "
        f"then start your report with the line '{INCOMPLETE_MARKER}' followed "
        "by which action you did not do and why.\n"
        "- Produce a self-contained final report, not a conversational reply. "
        "Lead with the result. If there is nothing to report, say so briefly.\n\n"
    )
