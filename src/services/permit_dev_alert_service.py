"""Ping developers when a production permit failure happens.

There is no exception tracking on this platform (no Sentry). Before this
module existed, a permit automation failure left exactly two traces: a
structlog line in CloudWatch and an ops ``Task`` row the *carrier* sees —
nobody on the engineering side was paged. Failures were typically discovered
when a customer asked why their permit never arrived, often hours or days
later.

This module closes that gap. It is the single choke point every permit
failure path funnels through: it files (or bumps) the Linear issue via
:mod:`~src.services.permit_linear_service` — so there is exactly one place in
the codebase that calls ``report_permit_failure_to_linear`` — and then fans
the same failure out to Slack ``#fleetmule-infra`` and the existing infra
Telegram group, with the Linear issue URL in both messages.

Two guarantees make this safe to call inline from a permit task, between the
operator's request failing and them being shown why:

* :func:`report_permit_failure` **never raises**. Every internal step is
  wrapped so a bad payload, a dead webhook, or an exploding Telegram client
  costs nothing but a swallowed exception and a ``permit_dev_alert_send_failed``
  log line.
* The whole call is bounded to a ~20s wall-clock budget (Linear's own filer is
  already capped at 12s; each of the two fan-out sends gets its own 5s
  timeout and they run concurrently via ``asyncio.gather``).

``PERMIT_DEV_ALERTS_ENABLED`` gates only the *new* half of this module — the
Slack/Telegram fan-out. Linear filing is deliberately **not** behind that
flag: it already runs in production (gated by the pre-existing
``LINEAR_PERMIT_FAILURE_ISSUES`` setting), and this ticket must not silently
turn it off by shipping dark. So when the master flag is false, this function
still files/bumps the Linear issue (and still writes the URL into
``evidence["linear_issue_url"]``) but skips the two network sends.
"""

from __future__ import annotations

import asyncio
import html
from typing import Any

import httpx
import structlog
from fleetmule_core.integrations.linear import LinearFiling
from fleetmule_core.integrations.permits.http_base import PermitFailureSummary
from fleetmule_core.integrations.permits.registry import portal_display_name

logger = structlog.get_logger()

_TELEGRAM_API_BASE = "https://api.telegram.org"

# Each channel send is bounded separately so a hung Slack webhook cannot cost
# the Telegram send its own chance to go out (they run concurrently) — and so
# neither can eat into the Linear filer's own 12s budget enough to blow the
# ~20s total this function promises its callers.
_CHANNEL_TIMEOUT_SECONDS = 5.0

# Hard backstop on the whole call, on top of the per-channel timeouts above
# and the Linear filer's own internal 12s cap. Belt and braces: this is what
# actually enforces "never blocks a permit task longer than ~20s" even if a
# future change to this module's internals adds an unbounded await somewhere.
_TOTAL_BUDGET_SECONDS = 20.0

# Human-readable operation label per failure source, used only in the Linear
# issue (title/body/fingerprint) built by report_permit_failure_to_linear.
# Deliberately coarse — the exact signature this service exposes does not
# carry the finer-grained `operation` string the old direct call sites used,
# so failures reported through here get a slightly different (but still
# source-specific and still stable) fingerprint than they did before this
# service existed. That is an acceptable one-time discontinuity: a handful of
# already-open issues may get a sibling filed once, then dedup normally.
_OPERATION_LABELS: dict[str, str] = {
    "automation": "Get permit document",
    "inventory_fetch": "Fetch inventory",
    "credential_verify": "Verify credentials",
}


def _summary_dict(summary: PermitFailureSummary | dict | None) -> dict:
    """Normalise *summary* to the plain dict shape Linear filing expects."""
    if summary is None:
        return {}
    if isinstance(summary, PermitFailureSummary):
        return summary.to_dict()
    if isinstance(summary, dict):
        return summary
    return {}


def _evidence_of(summary: PermitFailureSummary | dict | None) -> dict | None:
    """Return the mutable ``evidence`` dict backing *summary*, if any.

    Both accepted shapes of ``summary`` own an ``evidence`` dict, and it is
    the *same object* the caller already holds a reference to (the failure
    payload attached to the permit/fetch row, or the dict a Linear-filing
    call site built inline). Writing the issue reference into it here — in
    place — is how ``evidence["linear_issue"]``/``["linear_issue_url"]`` stay
    populated without this function returning anything for the caller to
    assign back; the mutation *is* the write, matching the pre-existing
    behaviour at the call sites this replaces.

    Also doubles as the vehicle/task/user context channel: callers that know
    ``vehicle_id``, ``task_id``, ``user_id`` or ``auto_retry`` (richer than
    this service's fixed public signature carries) can stash them under
    ``evidence`` before calling, and they flow through to the Linear filing
    call unchanged.
    """
    if isinstance(summary, PermitFailureSummary):
        return summary.evidence
    if isinstance(summary, dict):
        evidence = summary.get("evidence")
        if evidence is None:
            evidence = {}
            summary["evidence"] = evidence
        return evidence if isinstance(evidence, dict) else None
    return None


def _presign_screenshot(s3_key: str) -> str | None:
    """Best-effort presigned link for a screenshot S3 key. Never raises."""
    try:
        from fleetmule_core.integrations.s3 import get_s3_service

        return get_s3_service().get_presigned_download_url(s3_key, expiration=86400)
    except Exception as exc:  # noqa: BLE001 — a broken presign must not block alerting
        logger.warning("permit_dev_alert_screenshot_presign_failed", error=str(exc))
        return None


def _resolve_screenshot_url(
    evidence: dict | None, screenshot_s3_key: str | None
) -> str | None:
    """Reuse an already-presigned URL when the caller has one, else derive one.

    ``_save_failure_proof``/``_finalize_permit_result`` already compute a
    presigned ``evidence["screenshot_url"]`` before reaching here — reusing it
    avoids a second S3 round trip. Callers that only have a raw key pass it as
    ``screenshot_s3_key``; a bare URL passed through that same parameter (some
    call sites do not distinguish) is used as-is rather than re-presigned.
    """
    if evidence and isinstance(evidence.get("screenshot_url"), str):
        return evidence["screenshot_url"]
    if not screenshot_s3_key:
        return None
    if screenshot_s3_key.startswith("http://") or screenshot_s3_key.startswith(
        "https://"
    ):
        return screenshot_s3_key
    return _presign_screenshot(screenshot_s3_key)


def _build_message(
    *,
    is_health_check: bool,
    portal_label: str,
    category: str,
    carrier_id: int | None,
    error_message: str,
    filing: LinearFiling | None,
    permit_id: int | None,
    fetch_id: int | None,
    screenshot_ref: str | None,
) -> str:
    """One message body used for both Slack and Telegram.

    On a repeat (``filing.action == "bumped"``) the message is deliberately
    shorter — the full context is already on the open Linear issue, and the
    thing worth a developer's attention is "this is still happening", not a
    re-statement of everything they saw the first time.
    """
    prefix = "[HEALTH CHECK]" if is_health_check else "[PERMIT FAILURE]"
    carrier_label = f"carrier #{carrier_id}" if carrier_id is not None else "unknown"

    if filing is not None and filing.url:
        linear_line = f"Linear: {filing.url}"
    else:
        linear_line = "Linear: filing failed — check LINEAR_* config / logs"

    if filing is not None and filing.action == "bumped":
        lines = [
            f"{prefix} {portal_label} — recurring failure ({filing.occurrences}x)",
            f"Carrier: {carrier_label}",
            linear_line,
        ]
        return "\n".join(lines)

    lines = [
        f"{prefix} {portal_label} failure",
        f"Category: {category}",
        f"Carrier: {carrier_label}",
        f"Error: {error_message}",
    ]
    if permit_id is not None:
        lines.append(f"Permit ID: {permit_id}")
    if fetch_id is not None:
        lines.append(f"Fetch ID: {fetch_id}")
    if screenshot_ref:
        lines.append(f"Screenshot: {screenshot_ref}")
    lines.append(linear_line)
    return "\n".join(lines)


async def _send_slack(message: str) -> None:
    """POST *message* to the #fleetmule-infra incoming webhook.

    No-ops silently (no log line) when the webhook URL is not configured —
    that is a deployment choice, not a failure. Any other problem — a 4xx/5xx
    response, a timeout, a connection error — is logged as
    ``permit_dev_alert_send_failed`` and swallowed.
    """
    from src.settings import get_settings

    webhook = get_settings().SLACK_INFRA_WEBHOOK_URL
    url = webhook.get_secret_value() if webhook else ""
    if not url:
        return

    try:
        async with asyncio.timeout(_CHANNEL_TIMEOUT_SECONDS):
            async with httpx.AsyncClient(timeout=_CHANNEL_TIMEOUT_SECONDS) as http:
                response = await http.post(url, json={"text": message})
        if response.status_code >= 400:
            logger.warning(
                "permit_dev_alert_send_failed",
                channel="slack",
                status_code=response.status_code,
                response_body=response.text[:200],
            )
            return
        logger.info("permit_dev_alert_sent", channel="slack")
    except Exception as exc:  # noqa: BLE001 — a Slack outage must not block Telegram
        logger.warning("permit_dev_alert_send_failed", channel="slack", error=str(exc))


async def _send_telegram(message: str) -> None:
    """POST *message* to the infra Telegram group via the bot API.

    No-ops silently when the bot token or chat id is not configured. Text is
    HTML-escaped (this module never builds any actual markup — the escaping
    exists purely so a portal error message or carrier name that happens to
    contain ``<``/``&`` cannot break Telegram's HTML parser).
    """
    from src.settings import get_settings

    settings = get_settings()
    token_secret = settings.DEV_ALERT_TELEGRAM_BOT_TOKEN
    token = token_secret.get_secret_value() if token_secret else ""
    chat_id = settings.DEV_ALERT_TELEGRAM_CHAT_ID or ""
    if not token or not chat_id:
        return

    url = f"{_TELEGRAM_API_BASE}/bot{token}/sendMessage"
    payload: dict[str, Any] = {
        "chat_id": chat_id,
        "text": html.escape(message),
        "parse_mode": "HTML",
    }

    try:
        async with asyncio.timeout(_CHANNEL_TIMEOUT_SECONDS):
            async with httpx.AsyncClient(timeout=_CHANNEL_TIMEOUT_SECONDS) as http:
                response = await http.post(url, json=payload)
        ok = response.status_code == 200 and response.json().get("ok")
        if not ok:
            logger.warning(
                "permit_dev_alert_send_failed",
                channel="telegram",
                status_code=response.status_code,
                response_body=response.text[:200],
            )
            return
        logger.info("permit_dev_alert_sent", channel="telegram")
    except Exception as exc:  # noqa: BLE001 — a Telegram outage must not block Slack
        logger.warning(
            "permit_dev_alert_send_failed", channel="telegram", error=str(exc)
        )


async def _report_permit_failure_impl(
    db,
    *,
    source: str,
    portal: str,
    carrier_id: int | None,
    error_message: str,
    summary: PermitFailureSummary | dict | None,
    screenshot_s3_key: str | None,
    permit_id: int | None,
    fetch_id: int | None,
    is_health_check: bool,
) -> None:
    failure = _summary_dict(summary)
    evidence = _evidence_of(summary)

    if evidence is not None and "linear_issue" in evidence:
        # This exact failure object has already been through this function —
        # e.g. `_save_failure_proof` files it, then `_finalize_permit_result`
        # is called on the same failure dict for the overall run. Filing (and
        # pinging) a second time for one failure would double-file the Linear
        # issue and double-ping every channel. Checked by *key presence*, not
        # truthiness: even a failed/disabled/suppressed first attempt (where
        # the value is ``None``) still counts as "already attempted" — that
        # matches the pre-existing behaviour at the call sites this replaces,
        # and prevents a retry storm from hammering a Linear outage once per
        # failure stage instead of once per failure.
        logger.info(
            "permit_dev_alert_skipped",
            reason="already_reported",
            source=source,
            portal=portal,
            carrier_id=carrier_id,
        )
        return

    vehicle_id = evidence.get("vehicle_id") if evidence else None
    task_id = evidence.get("task_id") if evidence else None
    user_id = evidence.get("user_id") if evidence else None
    auto_retry = bool(evidence.get("auto_retry")) if evidence else False

    # A caller with finer-grained knowledge than `source` (e.g. "Pay past-due
    # CTC fee" vs. a plain document fetch, both reported with
    # source="automation") can stash it as evidence["operation"] to keep the
    # Linear fingerprint distinguishing them; falls back to the coarse
    # per-source label otherwise.
    operation = (evidence or {}).get("operation") or _OPERATION_LABELS.get(
        source, source
    )
    if is_health_check:
        # Distinct operation value ⇒ distinct fingerprint (build_fingerprint
        # hashes portal/operation/carrier/vehicle/error_code together), so a
        # synthetic health-check failure can never dedupe onto — or bump — a
        # real customer failure's Linear issue, and vice versa.
        operation = f"health:{operation}"

    screenshot_url = _resolve_screenshot_url(evidence, screenshot_s3_key)

    filing: LinearFiling | None = None
    try:
        from src.services.permit_linear_service import (
            report_permit_failure_to_linear,
        )

        filing = await report_permit_failure_to_linear(
            carrier_id=carrier_id or 0,
            vehicle_id=vehicle_id,
            permit_type=portal,
            operation=operation,
            error_code=str(failure.get("category") or "unknown"),
            user_message=error_message,
            failure=failure,
            screenshot_url=screenshot_url,
            task_id=task_id,
            user_id=user_id,
            auto_retry=auto_retry,
        )
    except Exception as exc:  # noqa: BLE001 — filing must never block the fan-out
        logger.warning("permit_dev_alert_linear_filing_failed", error=str(exc))
        filing = None

    if evidence is not None:
        # Same two keys the pre-existing direct call sites wrote, so nothing
        # downstream that already reads `evidence["linear_issue"]` /
        # `["linear_issue_url"]` needs to change.
        evidence["linear_issue"] = filing.identifier if filing else None
        evidence["linear_issue_url"] = filing.url if filing else None

    if not get_dev_alerts_enabled():
        logger.info(
            "permit_dev_alert_skipped",
            reason="disabled",
            source=source,
            portal=portal,
            carrier_id=carrier_id,
        )
        return

    portal_label = portal_display_name(portal)
    message = _build_message(
        is_health_check=is_health_check,
        portal_label=portal_label,
        category=str(failure.get("category") or "unknown"),
        carrier_id=carrier_id,
        error_message=error_message,
        filing=filing,
        permit_id=permit_id,
        fetch_id=fetch_id,
        screenshot_ref=screenshot_url or screenshot_s3_key,
    )

    await asyncio.gather(
        _send_slack(message), _send_telegram(message), return_exceptions=True
    )


def get_dev_alerts_enabled() -> bool:
    """Read the master flag through a seam tests can monkeypatch cleanly."""
    from src.settings import get_settings

    return get_settings().PERMIT_DEV_ALERTS_ENABLED


async def report_permit_failure(
    db,
    *,
    source: str,
    portal: str,
    carrier_id: int | None,
    error_message: str,
    summary: PermitFailureSummary | dict | None = None,
    screenshot_s3_key: str | None = None,
    permit_id: int | None = None,
    fetch_id: int | None = None,
    is_health_check: bool = False,
) -> None:
    """File/bump a Linear issue for a permit failure, then alert developers.

    Args:
        db: DB session/connection handle. Accepted for parity with the other
            permit-failure hooks and for future use (e.g. persisting health
            check rows in the R2 health-check work) — this function does not
            itself need to query through it today.
        source: Where the failure came from — ``"automation"``,
            ``"inventory_fetch"``, or ``"credential_verify"`` today. Feeds
            the Linear issue's ``operation`` field (and therefore its
            de-dup fingerprint).
        portal: Portal key (``"oregon"``, ``"kentucky"``, …). Rendered via
            core's ``portal_display_name()`` in every message — never shown
            as the raw enum value.
        carrier_id: Carrier the failure happened for.
        error_message: The clean, user-facing sentence describing what went
            wrong (the same text the operator's failure modal shows).
        summary: The structured failure — a ``PermitFailureSummary`` or its
            ``.to_dict()`` — when one was built. Its ``evidence`` dict is
            mutated in place with ``linear_issue``/``linear_issue_url`` once
            filing completes (see :func:`_evidence_of`), and may itself carry
            ``vehicle_id``/``task_id``/``user_id``/``auto_retry`` for richer
            Linear context.
        screenshot_s3_key: S3 key (or, if the caller already has one, a
            presigned URL) for a captured screenshot of the failure.
        permit_id: The ``VehiclePermit`` this failure is for, when relevant.
        fetch_id: The ``PermitInventoryFetch`` this failure is for, when
            relevant.
        is_health_check: True for a synthetic health-check failure (R2).
            Prefixes fan-out messages with ``[HEALTH CHECK]`` instead of
            ``[PERMIT FAILURE]`` and prefixes the Linear dedup fingerprint's
            operation field with ``health:`` so synthetic failures never
            merge with real customer failures.

    Never raises. Total wall-clock budget is bounded to roughly 20s (Linear
    filing is separately capped at 12s; the two fan-out sends run
    concurrently with a 5s timeout each). Safe to ``await`` inline in a permit
    Celery task between the failure happening and the operator being told
    about it.
    """
    try:
        await asyncio.wait_for(
            _report_permit_failure_impl(
                db,
                source=source,
                portal=portal,
                carrier_id=carrier_id,
                error_message=error_message,
                summary=summary,
                screenshot_s3_key=screenshot_s3_key,
                permit_id=permit_id,
                fetch_id=fetch_id,
                is_health_check=is_health_check,
            ),
            timeout=_TOTAL_BUDGET_SECONDS,
        )
    except Exception as exc:  # noqa: BLE001 — this function must never raise
        logger.warning(
            "permit_dev_alert_send_failed",
            channel="orchestration",
            source=source,
            portal=portal,
            error=str(exc),
        )
    return None
