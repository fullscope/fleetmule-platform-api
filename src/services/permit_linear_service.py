"""File a Linear issue for every permit automation failure.

End users get a sanitised failure modal — a sentence about their permit, a
screenshot, and (when the portal is at fault) an offer to retry later. The
technical half of that same failure has to reach engineering, because a portal
whose markup changed will keep failing silently otherwise. This module is that
second half: one issue per *distinct* failure, carrying everything needed to
reproduce it without asking the customer anything.

"Everything needed" is the bar, and the ticket is the only place it is met.
Named carrier and unit rather than raw ids, the screenshot of the page that
stalled, the portal request trace, and the worker's own log for that run all
go in the body — collected by core's failure-capture scope while the run was
still happening (:mod:`fleetmule_core.integrations.permits.failure_capture`),
because by the time this module is reached the browser is closed and the
portal client is gone. A ticket that only says "the portal did not respond as
expected" costs a developer the hour it takes to reproduce a failure they
cannot reproduce.

"Distinct" is load-bearing. A failing portal does not fail once — it fails on
every retry, every re-click, and every queued job behind it, and a ticket per
occurrence buries the signal it was supposed to raise. So filings carry a
fingerprint (portal, operation, carrier, vehicle, error code) and a repeat
inside the de-duplication window becomes a comment on the issue already open
for it. Issues also carry ``created-by/permits-worker``, so a triager can tell
at a glance that this worker filed them and not one of the other automations
sharing the same Linear API key.

Reporting is best-effort by construction, and the guarantee is enforced here
rather than trusted to callers: :func:`report_permit_failure_to_linear` cannot
raise and cannot block past a fixed budget. A Linear outage, a bad API key, a
renamed team, a hung TLS handshake — none of them may turn a permit failure
into a *worse* permit failure, or make the operator wait longer to be told why
their permit did not come through.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

import structlog
from fleetmule_core.integrations.linear import (
    IssueSource,
    LinearFiling,
    build_fingerprint,
    file_or_bump_issue,
    get_linear_service,
)
from fleetmule_core.integrations.permits.registry import portal_display_name

logger = structlog.get_logger()

# Labels applied to filed issues when the team defines them; unknown names are
# dropped by the Linear client rather than failing the create. The
# ``created-by/permits-worker`` label is not listed here — it comes from
# ``IssueSource.permits_worker`` and is attached to every issue this module
# files, without the caller having to remember it.
#
# "automation" used to be listed and has never existed in the workspace, so it
# only ever resolved to nothing. The source label now says the same thing and
# says it accurately.
_ISSUE_LABELS = ["permits", "bug"]

# Evidence keys that hold long technical text — rendered in a fenced block at
# the bottom of the issue rather than inline in the summary table.
_LONG_EVIDENCE_KEYS = ("raw_error", "portal_message", "body_text")

# Evidence keys rendered by a section of their own. Repeating them inside the
# generic "Evidence" JSON blob would print the same screenshot URL, the same
# log, and the same trace twice on every ticket.
_STRUCTURED_EVIDENCE_KEYS = frozenset(
    {
        "screenshot_url",
        # Read by the reporter to caption the screenshot; the caption says it
        # in words, so repeating the raw boolean here would be noise.
        "screenshot_at_failure",
        "action_log",
        "action_log_url",
        "http_trace",
        "page_url",
    }
)

# How much of the captured worker log goes into the issue body. The *tail* is
# what is kept: the failure is at the end, and everything before it is already
# in the full log the body links to.
_LOG_TAIL_CHARS = 12000

# Same idea for the portal request trace, which is far denser per line.
_TRACE_TAIL_CHARS = 6000

# Overall body cap. Linear accepts far more than this, but a ticket nobody can
# scroll is not a better ticket — and an unbounded body is one runaway portal
# response away from a create that fails outright.
_DESCRIPTION_MAX_CHARS = 60000

# Total wall-clock budget for filing one issue. Linear's client allows 10s per
# HTTP call and filing takes up to three (fingerprint search, team lookup, then
# create or comment), so an unresponsive API could otherwise add ~30s between
# the operator's permit failing and their modal appearing. This caps the damage
# at a few seconds of an already-failed request; a report lost to the timeout
# is a report we can live without.
_REPORT_TIMEOUT_SECONDS = 12.0


def linear_filing_enabled() -> bool:
    """Whether a filed issue would actually reach Linear.

    Public because the reporter asks *before* collecting the evidence a
    ticket would carry: uploading a portal screenshot and a whole worker log
    is only justified by something reading them, and this flag ships false.
    """
    from fleetmule_core.settings import get_settings

    settings = get_settings()
    if not settings.LINEAR_PERMIT_FAILURE_ISSUES:
        return False
    return get_linear_service().is_configured()


def _engineering_team() -> str | None:
    from fleetmule_core.settings import get_settings

    return get_settings().LINEAR_ENGINEERING_TEAM_NAME or None


async def _load_context(
    carrier_id: int | None,
    vehicle_id: int | None,
    *,
    vin: str | None = None,
) -> dict:
    """Resolve who and what the failure was about, for the title and body.

    A ticket that says "carrier #418, vehicle #9027" makes a triager open two
    admin pages before they can even tell whether the failure matters. Naming
    the carrier and the unit is the difference between a ticket that can be
    read and one that has to be investigated first, so this resolves both by
    whatever handle the caller happened to have:

    * ``vehicle_id`` — the direct lookup, and what most call sites carry;
    * ``vin`` — what the inventory-fetch and portal-side paths carry instead,
      because they are iterating units the *portal* listed, not rows we
      selected. Matched **within the carrier and only within the carrier**,
      and the row it finds also back-fills ``vehicle_id``.

    A VIN that matches no row is still reported: a permit failing for a
    vehicle we have no record of is a real (and interesting) case, not a
    reason to print "—". The same goes for a VIN whose carrier is unknown:
    an unattributable failure is reported unattributed, never resolved
    against the whole fleet table.

    Opens its own short-lived session: callers are worker paths that have
    deliberately closed theirs before doing long browser work.
    """
    context: dict = {
        "carrier_name": None,
        "unit_number": None,
        "vin": vin,
        "vehicle_id": vehicle_id,
    }
    try:
        from fleetmule_core.models.carrier import Carrier
        from fleetmule_core.models.driver import Vehicle
        from sqlalchemy import select

        from src.services.permit_vin_match import vin_matches
        from src.workers.async_bridge import get_async_db

        async with get_async_db() as db:
            if carrier_id:
                carrier = await db.get(Carrier, carrier_id)
                if carrier is not None:
                    context["carrier_name"] = carrier.name

            vehicle = None
            if vehicle_id is not None:
                vehicle = await db.get(Vehicle, vehicle_id)
            elif vin and carrier_id:
                # Carrier-scoped, and skipped outright without a carrier: a
                # VIN-only search across every tenant would answer with
                # *someone else's* vehicle and print their unit number into
                # this ticket's body and its title. The failure is worth
                # reporting either way, so the cost of not looking is a "—",
                # which is the correct answer when we cannot say whose unit
                # this is. A global VIN search must not be reachable from
                # here at all — hence the guard rather than a filter that a
                # falsy `carrier_id` slips past.
                #
                # `vin_matches` rather than `==` because nothing normalizes
                # `vehicles.vin` on write, so a hand-entered unit is stored
                # with whatever padding and case it was typed with. Its cost
                # (a sequential filter, no index) is bounded by the
                # carrier-scoped predicate above, which is the pairing that
                # helper documents.
                stmt = (
                    select(Vehicle)
                    .where(Vehicle.client_id == carrier_id)
                    .where(vin_matches(Vehicle.vin, vin))
                )
                vehicle = (await db.execute(stmt.limit(1))).scalars().first()

            if vehicle is not None and carrier_id and vehicle.client_id != carrier_id:
                # Same rule for the id path. Reaching here means a caller
                # paired a vehicle with the wrong carrier, which is a bug
                # worth seeing in the log — but never worth answering by
                # naming the other carrier's unit.
                logger.warning(
                    "permit_linear_context_vehicle_carrier_mismatch",
                    vehicle_id=vehicle.id,
                    carrier_id=carrier_id,
                )
                vehicle = None

            if vehicle is not None:
                context["unit_number"] = vehicle.unit_number
                # The row wins over the caller's hint for the VIN (same value
                # in practice, canonically cased here), but never *erases* a
                # hint the row does not carry.
                context["vin"] = vehicle.vin or vin
                context["vehicle_id"] = vehicle.id
    except Exception as exc:  # noqa: BLE001 — diagnostics must not break the flow
        logger.warning("permit_linear_context_load_failed", error=str(exc))
    return context


def _safe(text: str) -> str:
    """Scrub one rendered value on its way into the issue body. Never raises.

    The log and the request trace arrive already scrubbed: core redacts them
    on the way *into* the capture buffer, because the buffer itself is what
    gets uploaded to S3, and re-doing that work here would put a second copy
    of the deny-list in a second repo.

    ``failure["evidence"]`` is the exception, and the reason this helper
    exists. Portal clients build those dicts by hand and return them, so they
    reach this body without ever passing a recorder — a raw ``page.url``
    mid-SSO, a dumped response envelope under ``raw_error``. Same deny-list,
    applied at the only point those values are visible.
    """
    try:
        from fleetmule_core.integrations.permits.failure_capture import scrub_text

        return scrub_text(text)
    except Exception as exc:  # noqa: BLE001 — an unscrubbable value is dropped
        logger.warning("permit_linear_scrub_failed", error=str(exc))
        return "[redacted]"


def _safe_url(url: str) -> str:
    """:func:`_safe` for a URL, keeping the shape a triager navigates by."""
    try:
        from fleetmule_core.integrations.permits.failure_capture import scrub_url

        return scrub_url(url)
    except Exception as exc:  # noqa: BLE001 — an unscrubbable URL is dropped
        logger.warning("permit_linear_scrub_failed", error=str(exc))
        return "[redacted]"


def _fence(body: str, *, language: str = "") -> list[str]:
    """Render *body* inside a fenced block, as markdown lines."""
    return [f"```{language}", body, "```", ""]


def _tail(text: str, limit: int) -> tuple[str, bool]:
    """The last *limit* characters of *text*, and whether anything was cut.

    Tail rather than head throughout this module: a permit run's log and its
    request trace both build towards the failure, so the end is the part
    worth the space.
    """
    if len(text) <= limit:
        return text, False
    return text[-limit:], True


def _context_rows(
    *,
    portal_label: str,
    operation: str,
    permit_type: str,
    carrier_id: int | None,
    carrier_name: str | None,
    vehicle_id: int | None,
    unit_number: str | None,
    vin: str | None,
    error_code: str,
    failure: dict,
    task_id: str | None,
    user_id: int | None,
    auto_retry: bool,
    page_url: str | None,
) -> list[tuple[str, str]]:
    """The summary table: who, what, where, and whose fault it looks like."""
    if carrier_name and carrier_id:
        carrier_value = f"**{carrier_name}** (id {carrier_id})"
    elif carrier_name:
        carrier_value = f"**{carrier_name}**"
    elif carrier_id:
        carrier_value = f"id {carrier_id} (name not found)"
    else:
        carrier_value = "unknown"

    if unit_number and vehicle_id is not None:
        vehicle_value = f"**Unit {unit_number}** (id {vehicle_id})"
    elif unit_number:
        vehicle_value = f"**Unit {unit_number}**"
    elif vehicle_id is not None:
        vehicle_value = f"id {vehicle_id} (unit number not found)"
    elif vin:
        # A VIN with no row behind it: the portal knows this unit and we do
        # not. Say so rather than printing a bare dash.
        vehicle_value = "not in our fleet records — see VIN"
    else:
        vehicle_value = "— (not a per-vehicle failure)"

    return [
        ("Portal", portal_label),
        ("Operation", operation),
        ("Permit type", f"`{permit_type}`"),
        ("Carrier", carrier_value),
        ("Vehicle", vehicle_value),
        ("VIN", f"`{vin}`" if vin else "—"),
        ("Error code", f"`{error_code}`"),
        ("Failure category", f"`{failure.get('category', 'unknown')}`"),
        (
            "Blamed on",
            "state portal"
            if failure.get("portal_issue")
            else "not classified as portal-side",
        ),
        ("Was an auto-retry", "yes" if auto_retry else "no"),
        ("Portal page at failure", f"`{page_url}`" if page_url else "—"),
        ("Celery task", f"`{task_id}`" if task_id else "—"),
        ("Requested by", f"user id {user_id}" if user_id is not None else "—"),
        ("Occurred at", datetime.now(UTC).isoformat(timespec="seconds")),
    ]


def _screenshot_section(
    screenshot_url: str | None, page_url: str | None, *, at_failure: bool = True
) -> list[str]:
    """The picture of the page that stalled — or an honest note about why not.

    Inline image so it is the first thing a triager sees. The link is
    presigned and expires; the same artifact is attached to the vehicle's
    documents permanently.

    "Within 24h" rather than "in 24h": the presign is signed with the worker's
    task-role credentials, and on ECS that STS session expires on its own
    schedule, taking every URL it signed with it. 24h is the ceiling, not the
    promise — and a dead link a ticket promised would be live is how a triager
    concludes the evidence was never captured.

    ``at_failure=False`` means no failure path managed to photograph anything
    and this is simply the last page the run happened to capture. Still worth
    showing, and captioned differently so nobody reads a mid-run confirmation
    page as the thing that broke.
    """
    heading = (
        "## Screenshot at point of failure"
        if at_failure
        else "## Last portal page captured during this run"
    )
    lines = [heading, ""]
    if screenshot_url:
        alt = "Portal page at failure" if at_failure else "Last portal page captured"
        lines += [
            f"![{alt}]({screenshot_url})",
            "",
            f"[Open screenshot]({screenshot_url}) (presigned link, expires within 24h)",
            "",
        ]
        if not at_failure:
            lines += [
                "_No failure path captured a page for this run — this is the "
                "last page photographed before it ended, not necessarily the "
                "one that broke._",
                "",
            ]
        if page_url:
            lines += [f"Captured on `{page_url}`.", ""]
        return lines

    lines += [
        "_No screenshot was captured for this failure._ That is expected when "
        "the failure happened on an HTTP-only call with no browser page open "
        "(see the request trace below); anywhere else it means the browser "
        "had already been torn down, which is itself worth a look.",
        "",
    ]
    return lines


def _log_section(action_log: str | None, action_log_url: str | None) -> list[str]:
    """Everything the worker logged while this run was happening."""
    if not action_log and not action_log_url:
        return []

    lines = ["## Worker log for this run", ""]
    if action_log_url:
        lines += [
            f"[Download the full log]({action_log_url}) "
            "(presigned link, expires within 24h)",
            "",
        ]
    if action_log:
        body, truncated = _tail(action_log, _LOG_TAIL_CHARS)
        if truncated:
            lines += [
                f"_Showing the last {_LOG_TAIL_CHARS:,} characters — the full "
                "log is linked above._",
                "",
            ]
        lines += _fence(body)
    return lines


def _trace_section(http_trace: str | None) -> list[str]:
    """The portal conversation: which endpoints answered what, in order."""
    if not http_trace:
        return []
    body, truncated = _tail(http_trace, _TRACE_TAIL_CHARS)
    lines = ["## Portal request trace", ""]
    if truncated:
        lines += ["_Showing the most recent requests._", ""]
    lines += _fence(body)
    return lines


def _format_description(
    *,
    portal_label: str,
    operation: str,
    carrier_id: int | None,
    carrier_name: str | None,
    vehicle_id: int | None,
    unit_number: str | None,
    vin: str | None,
    permit_type: str,
    error_code: str,
    user_message: str,
    failure: dict | None,
    screenshot_url: str | None,
    screenshot_at_failure: bool,
    action_log: str | None,
    action_log_url: str | None,
    http_trace: str | None,
    page_url: str | None,
    task_id: str | None,
    user_id: int | None,
    auto_retry: bool,
) -> str:
    """Render the whole issue body.

    Ordered the way a triager reads it: what the operator saw, who it happened
    to, the picture, then the two records that say *why* — the portal request
    trace and the worker log — then the raw evidence underneath for whoever
    needs to go further.
    """
    # Degrade rather than abandon: a failure payload of the wrong shape is
    # itself a bug engineering should hear about, so file the ticket with
    # whatever is left instead of losing the report to an AttributeError.
    failure = failure if isinstance(failure, dict) else {}
    evidence = (
        failure.get("evidence") if isinstance(failure.get("evidence"), dict) else {}
    )
    evidence = evidence or {}

    lines = [
        "## What the operator saw",
        "",
        f"**{failure.get('title') or user_message}**",
        "",
        failure.get("detail") or user_message,
        "",
    ]
    if failure.get("suggested_action"):
        lines += [f"_Suggested action shown:_ {failure['suggested_action']}", ""]

    lines += ["## Context", "", "| Field | Value |", "| --- | --- |"]
    lines += [
        f"| {label} | {value} |"
        for label, value in _context_rows(
            portal_label=portal_label,
            operation=operation,
            permit_type=permit_type,
            carrier_id=carrier_id,
            carrier_name=carrier_name,
            vehicle_id=vehicle_id,
            unit_number=unit_number,
            vin=vin,
            error_code=error_code,
            failure=failure,
            task_id=task_id,
            user_id=user_id,
            auto_retry=auto_retry,
            page_url=page_url,
        )
    ]
    lines.append("")

    lines += _screenshot_section(
        screenshot_url, page_url, at_failure=screenshot_at_failure
    )
    lines += _trace_section(http_trace)
    lines += _log_section(action_log, action_log_url)

    short_evidence = {
        k: v
        for k, v in evidence.items()
        if k not in _LONG_EVIDENCE_KEYS and k not in _STRUCTURED_EVIDENCE_KEYS
    }
    if short_evidence:
        lines += ["## Evidence", ""]
        lines += _fence(
            _safe(json.dumps(short_evidence, indent=2, default=str))[:4000],
            language="json",
        )

    for key in _LONG_EVIDENCE_KEYS:
        value = evidence.get(key)
        if value:
            # `raw_error` and `body_text` are whole portal responses. Scrubbed
            # before the truncation, not after, so a secret cannot survive by
            # sitting in the part that gets cut and re-appear when a longer
            # response moves it back into frame.
            lines += [f"## {key}", ""]
            lines += _fence(_safe(str(value))[:4000])

    lines += [
        "---",
        "",
        "_Filed automatically by the permits worker. Screenshot and full "
        "evidence are also attached to the vehicle as a "
        f'"{portal_label} permit attempt" document._',
    ]

    description = "\n".join(lines)
    if len(description) > _DESCRIPTION_MAX_CHARS:
        description = (
            description[:_DESCRIPTION_MAX_CHARS] + "\n\n_…issue body truncated._"
        )
    return description


def _occurrence_detail(
    *,
    task_id: str | None,
    user_id: int | None,
    auto_retry: bool,
    screenshot_url: str | None,
    action_log_url: str | None,
) -> str:
    """The parts of a repeat occurrence worth recording on the open issue.

    Only fields that vary between occurrences — everything stable is already
    in the issue body, and repeating it would bury the one thing a triager is
    reading the comment for. The screenshot and the log are included because
    each attempt captures its own, and a fresher pair often shows a portal
    that has moved on since the first failure — which is usually the question
    a triager is opening the repeat comment to answer.
    """
    lines = [
        f"- Celery task: `{task_id}`" if task_id else "- Celery task: —",
        (
            f"- Requested by: user id {user_id}"
            if user_id is not None
            else "- Requested by: —"
        ),
        f"- Was an auto-retry: {'yes' if auto_retry else 'no'}",
    ]
    if screenshot_url:
        lines.append(
            f"- [Screenshot from this occurrence]({screenshot_url}) "
            "(presigned link, expires within 24h)"
        )
    if action_log_url:
        lines.append(
            f"- [Worker log from this occurrence]({action_log_url}) "
            "(presigned link, expires within 24h)"
        )
    return "\n".join(lines)


async def report_permit_failure_to_linear(
    *,
    carrier_id: int | None,
    permit_type: str,
    error_code: str,
    user_message: str,
    vehicle_id: int | None = None,
    vin: str | None = None,
    operation: str = "Get permit document",
    failure: dict | None = None,
    screenshot_url: str | None = None,
    screenshot_at_failure: bool = True,
    action_log: str | None = None,
    action_log_url: str | None = None,
    http_trace: str | None = None,
    page_url: str | None = None,
    task_id: str | None = None,
    user_id: int | None = None,
    auto_retry: bool = False,
) -> LinearFiling | None:
    """File one Linear issue describing a permit failure.

    Args:
        carrier_id: Carrier whose permit request failed.
        permit_type: Portal key (``oregon``, ``kentucky``, …).
        error_code: Machine error code the worker settled on.
        user_message: The clean sentence the operator was shown.
        vehicle_id: Vehicle the permit was for, when the failure is per-vehicle.
        vin: VIN of the unit, for paths that iterate what the *portal* listed
            rather than rows we selected (inventory fetch, chiefly) and so
            have no ``vehicle_id``. Used to resolve the unit number, and
            reported as-is when it matches no vehicle of ours.
        operation: What was being attempted, for the issue title.
        failure: The ``PermitFailureSummary.to_dict()`` when one was built.
        screenshot_url: Presigned link to the captured portal page.
        screenshot_at_failure: False when the image is only the last page the
            run happened to capture rather than one taken on a failure path.
            Changes the caption so a mid-run confirmation page is never
            presented as the page that broke.
        action_log: The worker log captured while this run was happening, from
            core's permit failure-capture scope. Its tail goes in the body.
        action_log_url: Presigned link to the same log in full, when it was
            large enough to be worth uploading.
        http_trace: The portal request trace from the same capture scope —
            which endpoints were called, in order, and what they answered.
        page_url: URL the browser was on when the screenshot was taken.
        task_id: Celery task id, so worker logs can be correlated.
        user_id: Operator who triggered the request.
        auto_retry: True when this failure came from a scheduled retry — worth
            knowing, because a portal that fails twice 30 minutes apart is a
            different problem from one that blipped once.

    Returns:
        The full :class:`~fleetmule_core.integrations.linear.LinearFiling` —
        of the newly filed issue, or of the open issue this occurrence was
        recorded on — so callers can read ``.identifier`` (e.g. ``ENG-214``)
        *and* ``.url`` (needed downstream to put a clickable Linear link into
        Slack/Telegram alerts). ``None`` when the integration is disabled,
        timed out, failed for any reason, or deliberately suppressed the
        occurrence because a concurrent filer was already creating the issue
        for it.

    Never raises, and never blocks for longer than
    :data:`_REPORT_TIMEOUT_SECONDS`. Both guarantees live here rather than in
    the callers: this runs inline in the permit task, between the operator's
    request failing and them being told why, so a Linear outage must cost
    them neither the result nor a visible wait.
    """
    try:
        return await asyncio.wait_for(
            _file_issue(
                carrier_id=carrier_id,
                permit_type=permit_type,
                error_code=error_code,
                user_message=user_message,
                vehicle_id=vehicle_id,
                vin=vin,
                operation=operation,
                failure=failure,
                screenshot_url=screenshot_url,
                screenshot_at_failure=screenshot_at_failure,
                action_log=action_log,
                action_log_url=action_log_url,
                http_trace=http_trace,
                page_url=page_url,
                task_id=task_id,
                user_id=user_id,
                auto_retry=auto_retry,
            ),
            timeout=_REPORT_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        logger.warning(
            "permit_failure_linear_report_timed_out",
            carrier_id=carrier_id,
            vehicle_id=vehicle_id,
            permit_type=permit_type,
            timeout_seconds=_REPORT_TIMEOUT_SECONDS,
        )
        return None
    except Exception as exc:  # noqa: BLE001 — reporting must never break permits
        logger.warning(
            "permit_failure_linear_report_failed",
            carrier_id=carrier_id,
            vehicle_id=vehicle_id,
            permit_type=permit_type,
            error=str(exc),
            exc_info=True,
        )
        return None


def _title_for(
    *,
    portal_label: str,
    operation: str,
    error_code: str,
    context: dict,
    vehicle_id: int | None,
) -> str:
    """The one line a triager scans a Linear list by.

    Names the unit and the carrier when they are known, because "Unit 214 @
    Bison Transport" tells a reader whether they care and "vehicle #9027 @
    carrier #418" does not. Falls back through unit number → VIN → raw id →
    "carrier-wide" for a failure that was not about one vehicle at all.
    """
    if context["unit_number"]:
        unit_label = f"Unit {context['unit_number']}"
    elif context["vin"]:
        unit_label = f"VIN {context['vin']}"
    elif vehicle_id is not None:
        unit_label = f"vehicle #{vehicle_id}"
    else:
        unit_label = "carrier-wide"

    carrier_label = context["carrier_name"] or "unknown carrier"
    return (
        f"[Permits] {portal_label} {operation.lower()} failed "
        f"({error_code}) — {unit_label} @ {carrier_label}"
    )


async def _file_issue(
    *,
    carrier_id: int | None,
    permit_type: str,
    error_code: str,
    user_message: str,
    vehicle_id: int | None,
    vin: str | None,
    operation: str,
    failure: dict | None,
    screenshot_url: str | None,
    screenshot_at_failure: bool,
    action_log: str | None,
    action_log_url: str | None,
    http_trace: str | None,
    page_url: str | None,
    task_id: str | None,
    user_id: int | None,
    auto_retry: bool,
) -> LinearFiling | None:
    """Build and file the issue. May raise — the caller is the safety net."""
    if not linear_filing_enabled():
        return None

    # The reporter falls back to `evidence["page_url"]` when the capture scope
    # holds none, and that value is a raw `page.url` a portal client stashed —
    # for an SSO hop, the continuation URL whose query *is* the session. The
    # scope's own copy is already scrubbed; scrubbing again here is cheap and
    # idempotent, and means neither source can reach the body unscrubbed.
    page_url = _safe_url(page_url) if page_url else None

    portal_label = portal_display_name(permit_type)
    context = await _load_context(carrier_id, vehicle_id, vin=vin)
    # A VIN lookup can name a vehicle the caller only knew by VIN. That
    # resolved id is used for *display* only — the fingerprint below keeps
    # using what the caller passed, so a lookup that succeeds on one
    # occurrence and misses on the next cannot split one failure across two
    # issues.
    display_vehicle_id = context["vehicle_id"]

    title = _title_for(
        portal_label=portal_label,
        operation=operation,
        error_code=error_code,
        context=context,
        vehicle_id=display_vehicle_id,
    )

    description = _format_description(
        portal_label=portal_label,
        operation=operation,
        carrier_id=carrier_id,
        carrier_name=context["carrier_name"],
        vehicle_id=display_vehicle_id,
        unit_number=context["unit_number"],
        vin=context["vin"],
        permit_type=permit_type,
        error_code=error_code,
        user_message=user_message,
        failure=failure,
        screenshot_url=screenshot_url,
        screenshot_at_failure=screenshot_at_failure,
        action_log=action_log,
        action_log_url=action_log_url,
        http_trace=http_trace,
        page_url=page_url,
        task_id=task_id,
        user_id=user_id,
        auto_retry=auto_retry,
    )

    # What makes two permit failures "the same" for de-duplication. Portal,
    # operation, carrier, vehicle and error code together describe one broken
    # thing; a retry, a double-click, or a second worker picking up the same
    # job all reproduce them exactly. Everything else about the failure —
    # timestamp, task id, screenshot — varies between occurrences and is
    # deliberately left out, or nothing would ever match.
    fingerprint = build_fingerprint(
        IssueSource.permits_worker,
        portal=permit_type,
        operation=operation,
        carrier_id=carrier_id,
        vehicle_id=vehicle_id,
        error_code=error_code,
    )

    filing = await file_or_bump_issue(
        title=title[:255],
        description=description,
        source=IssueSource.permits_worker,
        fingerprint=fingerprint,
        team_name=_engineering_team(),
        labels=_ISSUE_LABELS,
        occurrence_detail=_occurrence_detail(
            task_id=task_id,
            user_id=user_id,
            auto_retry=auto_retry,
            screenshot_url=screenshot_url,
            action_log_url=action_log_url,
        ),
    )
    if filing is None:
        return None

    logger.info(
        "permit_failure_linear_issue_filed",
        carrier_id=carrier_id,
        vehicle_id=vehicle_id,
        permit_type=permit_type,
        error_code=error_code,
        has_screenshot=bool(screenshot_url),
        has_action_log=bool(action_log),
        action=filing.action,
        occurrences=filing.occurrences,
        fingerprint=fingerprint,
        issue=filing.identifier,
        url=filing.url,
    )
    return filing
