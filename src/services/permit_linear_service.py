"""File a Linear issue for every permit automation failure.

End users get a sanitised failure modal — a sentence about their permit, a
screenshot, and (when the portal is at fault) an offer to retry later. The
technical half of that same failure has to reach engineering, because a portal
whose markup changed will keep failing silently otherwise. This module is that
second half: one issue per *distinct* failure, carrying everything needed to
reproduce it without asking the customer anything.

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

# Total wall-clock budget for filing one issue. Linear's client allows 10s per
# HTTP call and filing takes up to three (fingerprint search, team lookup, then
# create or comment), so an unresponsive API could otherwise add ~30s between
# the operator's permit failing and their modal appearing. This caps the damage
# at a few seconds of an already-failed request; a report lost to the timeout
# is a report we can live without.
_REPORT_TIMEOUT_SECONDS = 12.0


def _linear_enabled() -> bool:
    from fleetmule_core.settings import get_settings

    settings = get_settings()
    if not settings.LINEAR_PERMIT_FAILURE_ISSUES:
        return False
    return get_linear_service().is_configured()


def _engineering_team() -> str | None:
    from fleetmule_core.settings import get_settings

    return get_settings().LINEAR_ENGINEERING_TEAM_NAME or None


async def _load_context(carrier_id: int, vehicle_id: int | None) -> dict:
    """Resolve carrier + vehicle names for the issue body.

    Opens its own short-lived session: callers are worker paths that have
    deliberately closed theirs before doing long browser work.
    """
    context: dict = {"carrier_name": None, "unit_number": None, "vin": None}
    try:
        from fleetmule_core.models.carrier import Carrier
        from fleetmule_core.models.driver import Vehicle

        from src.workers.async_bridge import get_async_db

        async with get_async_db() as db:
            carrier = await db.get(Carrier, carrier_id)
            if carrier is not None:
                context["carrier_name"] = carrier.name
            if vehicle_id is not None:
                vehicle = await db.get(Vehicle, vehicle_id)
                if vehicle is not None:
                    context["unit_number"] = vehicle.unit_number
                    context["vin"] = vehicle.vin
    except Exception as exc:  # noqa: BLE001 — diagnostics must not break the flow
        logger.warning("permit_linear_context_load_failed", error=str(exc))
    return context


def _format_description(
    *,
    portal_label: str,
    operation: str,
    carrier_id: int,
    carrier_name: str | None,
    vehicle_id: int | None,
    unit_number: str | None,
    vin: str | None,
    permit_type: str,
    error_code: str,
    user_message: str,
    failure: dict | None,
    screenshot_url: str | None,
    task_id: str | None,
    user_id: int | None,
    auto_retry: bool,
) -> str:
    # Degrade rather than abandon: a failure payload of the wrong shape is
    # itself a bug engineering should hear about, so file the ticket with
    # whatever is left instead of losing the report to an AttributeError.
    failure = failure if isinstance(failure, dict) else {}
    evidence = (
        failure.get("evidence") if isinstance(failure.get("evidence"), dict) else {}
    )
    evidence = evidence or {}

    rows = [
        ("Portal", portal_label),
        ("Operation", operation),
        ("Permit type", permit_type),
        (
            "Carrier",
            f"{carrier_name} (id {carrier_id})" if carrier_name else f"id {carrier_id}",
        ),
        (
            "Vehicle",
            f"Unit {unit_number} (id {vehicle_id})"
            if unit_number
            else (f"id {vehicle_id}" if vehicle_id is not None else "—"),
        ),
        ("VIN", vin or "—"),
        ("Error code", f"`{error_code}`"),
        ("Failure category", f"`{failure.get('category', 'unknown')}`"),
        (
            "Blamed on",
            "state portal"
            if failure.get("portal_issue")
            else "not classified as portal-side",
        ),
        ("Was an auto-retry", "yes" if auto_retry else "no"),
        ("Celery task", f"`{task_id}`" if task_id else "—"),
        ("Requested by", f"user id {user_id}" if user_id is not None else "—"),
        ("Occurred at", datetime.now(UTC).isoformat(timespec="seconds")),
    ]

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
    lines += [f"| {label} | {value} |" for label, value in rows]
    lines.append("")

    if screenshot_url:
        # Inline image so the page the portal stalled on is the first thing a
        # triager sees. The link is presigned and expires — the same artifact
        # is attached to the vehicle's documents permanently.
        lines += [
            "## Screenshot at point of failure",
            "",
            f"![Portal page at failure]({screenshot_url})",
            "",
            f"[Open screenshot]({screenshot_url}) (presigned link, expires in 24h)",
            "",
        ]
    else:
        lines += [
            "## Screenshot at point of failure",
            "",
            "_No screenshot was captured for this failure._",
            "",
        ]

    short_evidence = {
        k: v
        for k, v in evidence.items()
        if k not in _LONG_EVIDENCE_KEYS and k != "screenshot_url"
    }
    if short_evidence:
        lines += [
            "## Evidence",
            "",
            "```json",
            json.dumps(short_evidence, indent=2, default=str)[:4000],
            "```",
            "",
        ]

    for key in _LONG_EVIDENCE_KEYS:
        value = evidence.get(key)
        if value:
            lines += [f"## {key}", "", "```", str(value)[:4000], "```", ""]

    lines += [
        "---",
        "",
        "_Filed automatically by the permits worker. Screenshot and full "
        "evidence are also attached to the vehicle as a "
        f'"{portal_label} permit attempt" document._',
    ]
    return "\n".join(lines)


def _occurrence_detail(
    *,
    task_id: str | None,
    user_id: int | None,
    auto_retry: bool,
    screenshot_url: str | None,
) -> str:
    """The parts of a repeat occurrence worth recording on the open issue.

    Only fields that vary between occurrences — everything stable is already
    in the issue body, and repeating it would bury the one thing a triager is
    reading the comment for. The screenshot is included because each attempt
    captures its own, and a fresher one often shows a portal that has moved on
    since the first failure.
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
            "(presigned link, expires in 24h)"
        )
    return "\n".join(lines)


async def report_permit_failure_to_linear(
    *,
    carrier_id: int,
    permit_type: str,
    error_code: str,
    user_message: str,
    vehicle_id: int | None = None,
    operation: str = "Get permit document",
    failure: dict | None = None,
    screenshot_url: str | None = None,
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
        operation: What was being attempted, for the issue title.
        failure: The ``PermitFailureSummary.to_dict()`` when one was built.
        screenshot_url: Presigned link to the captured portal page.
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
                operation=operation,
                failure=failure,
                screenshot_url=screenshot_url,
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


async def _file_issue(
    *,
    carrier_id: int,
    permit_type: str,
    error_code: str,
    user_message: str,
    vehicle_id: int | None,
    operation: str,
    failure: dict | None,
    screenshot_url: str | None,
    task_id: str | None,
    user_id: int | None,
    auto_retry: bool,
) -> LinearFiling | None:
    """Build and file the issue. May raise — the caller is the safety net."""
    if not _linear_enabled():
        return None

    portal_label = portal_display_name(permit_type)
    context = await _load_context(carrier_id, vehicle_id)

    unit_label = (
        f"Unit {context['unit_number']}"
        if context["unit_number"]
        else (f"vehicle #{vehicle_id}" if vehicle_id is not None else "carrier-wide")
    )
    carrier_label = context["carrier_name"] or f"carrier #{carrier_id}"
    title = (
        f"[Permits] {portal_label} {operation.lower()} failed "
        f"({error_code}) — {unit_label} @ {carrier_label}"
    )

    description = _format_description(
        portal_label=portal_label,
        operation=operation,
        carrier_id=carrier_id,
        carrier_name=context["carrier_name"],
        vehicle_id=vehicle_id,
        unit_number=context["unit_number"],
        vin=context["vin"],
        permit_type=permit_type,
        error_code=error_code,
        user_message=user_message,
        failure=failure,
        screenshot_url=screenshot_url,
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
        action=filing.action,
        occurrences=filing.occurrences,
        fingerprint=fingerprint,
        issue=filing.identifier,
        url=filing.url,
    )
    return filing
