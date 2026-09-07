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
* The whole call is bounded to a ~25s wall-clock budget (uploading the
  captured screenshot/log is capped at 5s, Linear's own filer at 12s, and
  each of the two fan-out sends gets its own 5s timeout while running
  concurrently via ``asyncio.gather``).

``PERMIT_DEV_ALERTS_ENABLED`` gates only the *new* half of this module — the
Slack/Telegram fan-out. Linear filing is deliberately **not** behind that
flag: it already runs in production (gated by the pre-existing
``LINEAR_PERMIT_FAILURE_ISSUES`` setting), and this ticket must not silently
turn it off by shipping dark. So when the master flag is false, this function
still files/bumps the Linear issue (and still writes the URL into
``evidence["linear_issue_url"]``) but skips the two network sends.

What the *evidence collection* is behind is both flags together: a screenshot
of an authenticated portal session and a full worker log are written to S3
only when one of the two consumers will actually read them. Neither is free to
keep — see :func:`_collect_captured_evidence` — and with both readers off a
dark launch would otherwise still leave a permanent artifact behind every
production permit failure.

This also skips *both* Linear and the fan-out entirely for failures that are
clearly the operator's own fault (wrong portal password, being the dominant
case) rather than the portal's — see :func:`_looks_like_operator_error`. A
carrier mistyping their own credentials must not page engineering.
"""

from __future__ import annotations

import asyncio
import contextlib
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
# ~25s total this function promises its callers.
_CHANNEL_TIMEOUT_SECONDS = 5.0

# Uploading the captured screenshot and worker log to S3 is signing plus one
# PUT each — normally a few hundred milliseconds. Bounded anyway, and bounded
# tightly, because it sits in front of the Linear filing: an S3 that has gone
# slow must cost the ticket its attachments, never the ticket itself.
_ARTIFACT_UPLOAD_TIMEOUT_SECONDS = 5.0

# Hard backstop on the whole call, on top of the per-channel timeouts above,
# the artifact upload budget, and the Linear filer's own internal 12s cap.
# Belt and braces: this is what actually enforces "never blocks a permit task
# longer than ~25s" even if a future change to this module's internals adds an
# unbounded await somewhere.
_TOTAL_BUDGET_SECONDS = 25.0

# Where captured diagnostics land when the failure path has no document of its
# own to attach them to (inventory fetch, health check, credential verify).
# Deliberately *not* under the vehicle's documents: these are engineering
# artifacts for a Linear ticket, and a carrier browsing their vehicle should
# not find a worker log filed against it.
_DIAGNOSTICS_PREFIX = "permit-diagnostics"

# Content types served with an inline disposition. An allow-list rather than an
# ``image/`` prefix test, because ``image/svg+xml`` is script-bearing and this
# value is chosen by the portal client that took the screenshot, not here.
_INLINE_CONTENT_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})

# Telegram hard-caps a message body at 4096 UTF-16 code units — a send over
# that limit is rejected outright rather than truncated, which would turn a
# long portal error into total silence. Capped well under the real limit so
# there's headroom for the HTML-escaping in `_send_telegram` (escaping can
# only grow the string).
_MESSAGE_MAX_CHARS = 3500

# `error_message` is one field inside the assembled message, not the whole
# thing — capped separately (and tighter) so a runaway raw string can't crowd
# out the category/carrier/Linear-link context before the overall message cap
# even applies.
_ERROR_MESSAGE_MAX_CHARS = 800

# Human-readable operation label per failure source, used only in the Linear
# issue (title/body/fingerprint) built by report_permit_failure_to_linear.
# Overridable per call via the `operation` kwarg (or, for backward
# compatibility, `evidence["operation"]`) when a caller has finer-grained
# knowledge — e.g. "Pay past-due CTC fee" vs. a plain document fetch, both
# reported with source="automation".
_OPERATION_LABELS: dict[str, str] = {
    "automation": "Get permit document",
    "inventory_fetch": "Fetch inventory",
    "credential_verify": "Verify credentials",
    "add_vehicle": "Add vehicle to portal",
    "remove_vehicle": "Remove vehicle from portal",
    "list_vehicles": "List portal vehicles",
    "sync_inventory": "Sync permit inventory",
}

# Failure categories core's portal clients use for "the operator's own
# credentials or submitted data are wrong" — never a portal problem. Combined
# with `portal_issue` being falsy (core's own discriminator) rather than used
# alone: several categories that *should* still page engineering —
# `portal_layout_changed` chief among them, the #1 cause of instability in
# this feature — also leave `portal_issue` unset on some portal clients, so a
# blanket "portal_issue is falsy ⇒ skip" rule would silence real bugs. This
# set is deliberately narrow and reviewed against what core's portal clients
# actually emit (see `fleetmule_core.integrations.permits.*`); extend
# carefully.
_OPERATOR_ERROR_CATEGORIES: frozenset[str] = frozenset(
    {
        "invalid_credentials",
        "credentials_invalid",  # defensive alias — not currently emitted
        "login_failed",
        "account_locked",
        "kyid_setup_required",
        "validation_error",
        "invalid_registered_state",
    }
)


def _looks_like_operator_error(failure: dict, *, is_health_check: bool = False) -> bool:
    """True when a *structured* summary blames the operator, not the portal.

    Conservative by construction: a missing/empty summary (an unclassified
    crash — the dominant shape for the browser-automation credential-verify
    path, which has no ``PermitFailureSummary`` at all) is never treated as
    an operator error, so an unexpected failure always still reaches
    engineering. Only a summary that explicitly says "not the portal's fault"
    (``portal_issue`` falsy) *and* names a credential/validation category is
    suppressed.

    ``is_health_check=True`` additionally disables the suppression entirely
    for credential/lockout-class categories. A health check runs against a
    credential the carrier already verified once — if it now fails to log in
    with ``invalid_credentials``/``account_locked``/etc., that is not a typo,
    it is exactly the credential drift or portal-side lockout this feature
    exists to catch, and it must page engineering rather than vanish the way
    a real operator's mistyped password rightly does on the ordinary
    (non-health-check) path.
    """
    if not failure:
        return False
    if failure.get("portal_issue"):
        return False
    if is_health_check:
        return False
    category = str(failure.get("category") or "")
    return category in _OPERATOR_ERROR_CATEGORIES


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

    Kept as a *fallback* read channel too, for callers that predate the
    explicit ``vehicle_id``/``task_id``/``user_id``/``auto_retry``/
    ``operation`` kwargs on :func:`report_permit_failure` and still stash
    that context under ``evidence`` instead. New call sites should prefer the
    explicit kwargs; ``evidence`` is meant to carry the linear_issue
    write-back going forward.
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


def _presign_screenshot_sync(s3_key: str) -> str | None:
    """Best-effort presigned link for a screenshot S3 key. Never raises.

    Blocking (boto3 has no async client) — always run this via
    ``asyncio.to_thread`` from async code, never awaited directly, or it
    defeats every timeout this module promises its callers.
    """
    try:
        from fleetmule_core.integrations.s3 import get_s3_service

        return get_s3_service().get_presigned_download_url(s3_key, expiration=86400)
    except Exception as exc:  # noqa: BLE001 — a broken presign must not block alerting
        logger.warning("permit_dev_alert_screenshot_presign_failed", error=str(exc))
        return None


async def _resolve_screenshot_url(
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
    # boto3's presign call is a blocking (CPU/local-signing, no real network
    # I/O, but synchronous) call — run it off the event loop so it can't
    # silently stall this async path past the timeouts guarding it.
    return await asyncio.to_thread(_presign_screenshot_sync, screenshot_s3_key)


def _upload_diagnostic_sync(
    *,
    data: bytes,
    key: str,
    content_type: str,
    filename: str,
    disposition: str,
) -> str | None:
    """Upload one diagnostic artifact and return a presigned link. Never raises.

    Blocking (boto3 has no async client) — always run this via
    ``asyncio.to_thread`` from async code, never awaited directly, or it
    defeats every timeout this module promises its callers.
    """
    try:
        from fleetmule_core.integrations.s3 import get_s3_service

        service = get_s3_service()
        if not service.upload_file(
            file_content=data, object_name=key, content_type=content_type
        ):
            logger.warning("permit_dev_alert_diagnostic_upload_failed", s3_key=key)
            return None
        return service.get_presigned_download_url(
            key,
            expiration=86400,
            filename=filename,
            content_type=content_type,
            disposition=disposition,
        )
    except Exception as exc:  # noqa: BLE001 — diagnostics must not block alerting
        logger.warning("permit_dev_alert_diagnostic_upload_failed", error=str(exc))
        return None


def _diagnostic_key(*, portal: str, carrier_id: int | None, name: str) -> str:
    """S3 key for one diagnostic artifact, unique per run.

    ``uuid4`` rather than a timestamp: two workers can fail the same portal
    for the same carrier in the same second, and a collision would have the
    second one's ticket linking the first one's screenshot.
    """
    import uuid

    carrier = carrier_id if carrier_id is not None else "unknown"
    return f"{_DIAGNOSTICS_PREFIX}/{carrier}/{portal}/{uuid.uuid4().hex}/{name}"


async def _upload_captured_screenshot(
    evidence, *, portal: str, carrier_id: int | None
) -> str | None:
    """Upload the screenshot the capture scope collected, if there is one.

    The automation path already uploads its own (``_save_failure_proof`` files
    it against the vehicle so the *operator* can see it too) and passes the
    URL down. This covers everyone else — inventory fetch, health check,
    credential verify — which had no upload step at all and therefore filed
    every ticket without a picture.
    """
    if evidence is None or not evidence.screenshot:
        return None
    content_type = evidence.screenshot_content_type or "image/png"
    ext = "png" if "png" in content_type else "jpg" if "jpeg" in content_type else "bin"
    filename = f"portal_failure.{ext}"
    return await asyncio.to_thread(
        _upload_diagnostic_sync,
        data=evidence.screenshot,
        key=_diagnostic_key(portal=portal, carrier_id=carrier_id, name=filename),
        content_type=content_type,
        filename=filename,
        # Inline so the presigned link opens the image in a browser tab rather
        # than downloading it — a triager following it from Linear wants to
        # look, not to save a file. Only for a type a browser renders as an
        # image, though: this content type is whatever the capturing portal
        # client set, and serving an arbitrary caller-chosen type inline off a
        # bucket domain is how a diagnostic link becomes a delivery mechanism.
        disposition="inline" if content_type in _INLINE_CONTENT_TYPES else "attachment",
    )


async def _upload_action_log(
    log_text: str, *, portal: str, carrier_id: int | None
) -> str | None:
    """Upload the full captured worker log and return a presigned link."""
    if not log_text:
        return None
    return await asyncio.to_thread(
        _upload_diagnostic_sync,
        data=log_text.encode("utf-8", errors="replace"),
        key=_diagnostic_key(
            portal=portal, carrier_id=carrier_id, name="worker_log.txt"
        ),
        content_type="text/plain; charset=utf-8",
        filename="worker_log.txt",
        disposition="inline",
    )


def _linear_filing_enabled() -> bool:
    """Whether the Linear half of this report will run. Never raises.

    Its answer only decides how much evidence is worth collecting, so an
    unreadable setting must not cost the report — but it must not silently
    turn *on* the S3 writes it gates either, so the safe answer is "no".
    """
    try:
        from src.services.permit_linear_service import linear_filing_enabled

        return linear_filing_enabled()
    except Exception as exc:  # noqa: BLE001 — a flag read must not break alerting
        logger.warning("permit_dev_alert_linear_flag_unreadable", error=str(exc))
        return False


async def _collect_captured_evidence(
    *,
    portal: str,
    carrier_id: int | None,
    have_screenshot: bool,
    screenshot_at_failure: bool | None = None,
    want_screenshot: bool = True,
    want_log: bool = True,
) -> dict:
    """Read core's failure-capture scope and turn it into ticket material.

    Returns the four things the Linear body renders — screenshot URL, log
    text, log URL, request trace — plus the page URL the screenshot came
    from. Every key is present and may be ``None``; there is no scope open on
    a caller that never wrapped its run, and that is a normal, silent case
    rather than an error.

    Bounded as a whole rather than per-upload: the two uploads run
    concurrently, and if the pair overruns the budget the ticket is filed
    without them. Losing the attachments beats delaying the report.

    ``want_screenshot``/``want_log`` say whether anything downstream will
    actually read each artifact, and gate the S3 writes on the same flags its
    only two consumers are behind. Nothing here is free to collect: the
    screenshot is a photograph of an authenticated portal session and the log
    is the whole run. Writing either into the documents bucket for a reader
    that is switched off would be a permanent cost for no benefit — which is
    exactly what happens on merge, with both flags shipping dark.

    Nothing in here can raise. The precedence is the same all the way down —
    the permit result outranks the ticket, and the ticket outranks its
    attachments — so a broken evidence object costs the log, a broken S3
    costs the links, and neither costs the report.
    """
    # A caller-supplied screenshot normally comes from a failure path, so True
    # is the fallback. It is only a *fallback*: `_save_failure_proof` now sources
    # its image from the capture scope when its own branch dropped one, and that
    # image may be a mid-run page. When it is, the caller says so explicitly
    # through `screenshot_at_failure` and that answer wins over the assumption.
    caller_at_failure = (
        True if screenshot_at_failure is None else bool(screenshot_at_failure)
    )
    blank = {
        "screenshot_url": None,
        "screenshot_at_failure": caller_at_failure,
        "action_log": None,
        "action_log_url": None,
        "http_trace": None,
        "page_url": None,
    }
    if not want_screenshot and not want_log:
        # Both consumers switched off. Reading the scope would be harmless, but
        # the uploads below are not, and there is nothing left to report to.
        return blank
    try:
        from fleetmule_core.integrations.permits.failure_capture import current_run

        run = current_run()
    except Exception as exc:  # noqa: BLE001 — capture is a diagnostic, not a feature
        logger.warning("permit_dev_alert_capture_unavailable", error=str(exc))
        return blank
    if run is None:
        return blank

    try:
        log_text = run.log_text() if want_log else ""
        result = {
            **blank,
            "action_log": log_text or None,
            "http_trace": (run.http_text() or None) if want_log else None,
            "page_url": run.page_url,
            # Only the scope's own screenshot is described by the scope's own
            # flag; a caller-supplied one is described by what the caller said.
            "screenshot_at_failure": (
                caller_at_failure if have_screenshot else run.screenshot_at_failure
            ),
        }
    except Exception as exc:  # noqa: BLE001 — a bad buffer costs the log, not the report
        logger.warning("permit_dev_alert_capture_read_failed", error=str(exc))
        return blank

    # Skip the screenshot upload when the caller already has one — the
    # automation path uploads its own against the vehicle, and a second copy
    # under the diagnostics prefix would be the same image at a worse URL.
    async def screenshot() -> str | None:
        if have_screenshot or not want_screenshot:
            return None
        return await _upload_captured_screenshot(
            run, portal=portal, carrier_id=carrier_id
        )

    try:
        async with asyncio.timeout(_ARTIFACT_UPLOAD_TIMEOUT_SECONDS):
            shot_url, log_url = await asyncio.gather(
                screenshot(),
                _upload_action_log(log_text, portal=portal, carrier_id=carrier_id),
                return_exceptions=True,
            )
        result["screenshot_url"] = shot_url if isinstance(shot_url, str) else None
        result["action_log_url"] = log_url if isinstance(log_url, str) else None
    except Exception as exc:  # noqa: BLE001 — attachments are never worth the report
        logger.warning("permit_dev_alert_diagnostic_upload_timeout", error=str(exc))

    with contextlib.suppress(Exception):
        logger.info(
            "permit_dev_alert_evidence_captured",
            portal=portal,
            carrier_id=carrier_id,
            log_lines=len(run.log_lines),
            http_lines=len(run.http_lines),
            has_screenshot=bool(have_screenshot or result["screenshot_url"]),
        )
    return result


def _escape_slack_text(text: str) -> str:
    """Escape Slack's three mrkdwn special characters.

    Order matters: ``&`` must be escaped first, or escaping ``<``/``>``
    afterwards would double-escape the ampersands just introduced.
    """
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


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
        return "\n".join(lines)[:_MESSAGE_MAX_CHARS]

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
    return "\n".join(lines)[:_MESSAGE_MAX_CHARS]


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
                response = await http.post(
                    url, json={"text": _escape_slack_text(message)}
                )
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
    vehicle_id: int | None,
    vin: str | None,
    task_id: str | None,
    user_id: int | None,
    auto_retry: bool,
    operation: str | None,
    error_code: str | None,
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

    if _looks_like_operator_error(failure, is_health_check=is_health_check):
        # Wrong portal password (and its siblings — locked account, KYID
        # setup, validation errors) is the dominant failure mode on the
        # credential-verify path, and it is the *operator's* problem, not
        # engineering's. Filing a bug-labelled Linear issue and paging Slack/
        # Telegram for every mistyped password would drown the signal this
        # module exists to raise.
        logger.info(
            "permit_dev_alert_skipped_operator_error",
            source=source,
            portal=portal,
            carrier_id=carrier_id,
            category=failure.get("category"),
        )
        return

    # Explicit kwargs win; `evidence` is read only as a fallback for callers
    # that predate them (see `_evidence_of`).
    vehicle_id = (
        vehicle_id
        if vehicle_id is not None
        else (evidence.get("vehicle_id") if evidence else None)
    )
    task_id = (
        task_id
        if task_id is not None
        else (evidence.get("task_id") if evidence else None)
    )
    user_id = (
        user_id
        if user_id is not None
        else (evidence.get("user_id") if evidence else None)
    )
    auto_retry = auto_retry or bool(evidence.get("auto_retry") if evidence else False)

    resolved_operation = (
        operation
        or (evidence.get("operation") if evidence else None)
        or _OPERATION_LABELS.get(source, source)
    )
    if is_health_check:
        # Distinct operation value ⇒ distinct fingerprint (build_fingerprint
        # hashes portal/operation/carrier/vehicle/error_code together), so a
        # synthetic health-check failure can never dedupe onto — or bump — a
        # real customer failure's Linear issue, and vice versa.
        resolved_operation = f"health:{resolved_operation}"

    error_message = (error_message or "")[:_ERROR_MESSAGE_MAX_CHARS]

    screenshot_url = await _resolve_screenshot_url(evidence, screenshot_s3_key)

    # Asked before any evidence is collected, because collecting it writes an
    # authenticated-portal screenshot and the full worker log into S3. Both of
    # this module's consumers are flagged and both currently ship dark, so
    # without this the "dark" launch would still leave a permanent trail of
    # diagnostics behind every production permit failure.
    file_to_linear = _linear_filing_enabled()
    fan_out = get_dev_alerts_enabled()
    captured = await _collect_captured_evidence(
        portal=portal,
        carrier_id=carrier_id,
        have_screenshot=bool(screenshot_url),
        screenshot_at_failure=(
            evidence.get("screenshot_at_failure") if evidence else None
        ),
        # The log and the trace are rendered into the issue body and nowhere
        # else; the screenshot is also linked from the Slack/Telegram message.
        want_log=file_to_linear,
        want_screenshot=file_to_linear or fan_out,
    )
    screenshot_url = screenshot_url or captured["screenshot_url"]
    if evidence is not None and screenshot_url:
        # So the operator's failure modal and the vehicle's failure record can
        # link the same image the ticket shows, on the paths that captured one
        # without going through `_save_failure_proof`.
        evidence.setdefault("screenshot_url", screenshot_url)

    filing: LinearFiling | None = None
    try:
        try:
            from src.services.permit_linear_service import (
                report_permit_failure_to_linear,
            )

            filing = await report_permit_failure_to_linear(
                carrier_id=carrier_id,
                vehicle_id=vehicle_id,
                vin=vin or (evidence.get("vin") if evidence else None),
                permit_type=portal,
                operation=resolved_operation,
                error_code=error_code or str(failure.get("category") or "unknown"),
                user_message=error_message,
                failure=failure,
                screenshot_url=screenshot_url,
                screenshot_at_failure=captured["screenshot_at_failure"],
                action_log=captured["action_log"],
                action_log_url=captured["action_log_url"],
                http_trace=captured["http_trace"],
                page_url=captured["page_url"]
                or (evidence.get("page_url") if evidence else None),
                task_id=task_id,
                user_id=user_id,
                auto_retry=auto_retry,
            )
        except Exception as exc:  # noqa: BLE001 — filing must never block the fan-out
            logger.warning("permit_dev_alert_linear_filing_failed", error=str(exc))
            filing = None

        if not fan_out:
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
    finally:
        # In a `finally` (not right after the filing call) so that even an
        # outer-timeout cancellation landing anywhere in this block — mid
        # fan-out, say — still records whatever filing outcome was reached
        # before the caller's evidence dict is abandoned. Without this, a
        # cancelled-but-actually-filed attempt would leave no
        # `linear_issue` key behind, and a subsequent call for the same
        # failure would file a second Linear issue.
        if evidence is not None:
            evidence["linear_issue"] = filing.identifier if filing else None
            evidence["linear_issue_url"] = filing.url if filing else None


async def report_permit_recovery(*, portal: str, carrier_id: int | None) -> None:
    """Ping developers that a health-checked portal recovered.

    Called by the R2 health-check task when a portal that had previously
    alerted (``degraded``/``failed``) comes back ``ok``. Deliberately does
    **not** touch Linear — a recovery is not an incident, and filing one here
    would leave every quiet, well-behaved portal with a permanent trail of
    closed tickets. Reuses the same Slack/Telegram senders
    :func:`report_permit_failure` uses (so it respects
    ``PERMIT_DEV_ALERTS_ENABLED`` and each channel's own no-op-if-unconfigured
    behaviour) and never raises, mirroring that function's contract.
    """
    try:
        if not get_dev_alerts_enabled():
            return
        portal_label = portal_display_name(portal)
        carrier_label = (
            f"carrier #{carrier_id}" if carrier_id is not None else "unknown"
        )
        message = f"[HEALTH CHECK] {portal_label} recovered — carrier: {carrier_label}"
        async with asyncio.timeout(_TOTAL_BUDGET_SECONDS):
            await asyncio.gather(
                _send_slack(message), _send_telegram(message), return_exceptions=True
            )
    except Exception as exc:  # noqa: BLE001 — this function must never raise
        logger.warning(
            "permit_dev_alert_send_failed",
            channel="orchestration",
            source="health_check_recovery",
            portal=portal,
            error=str(exc),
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
    vehicle_id: int | None = None,
    vin: str | None = None,
    task_id: str | None = None,
    user_id: int | None = None,
    auto_retry: bool = False,
    operation: str | None = None,
    error_code: str | None = None,
) -> None:
    """File/bump a Linear issue for a permit failure, then alert developers.

    Args:
        db: DB session/connection handle. Accepted for parity with the other
            permit-failure hooks and for future use (e.g. persisting health
            check rows in the R2 health-check work) — this function does not
            itself need to query through it today. Callers that would
            otherwise open a session solely to satisfy this parameter should
            pass ``None`` instead.
        source: Where the failure came from — ``"automation"``,
            ``"inventory_fetch"``, or ``"credential_verify"`` today. Used as
            the fallback Linear ``operation`` label when *operation* is not
            given.
        portal: Portal key (``"oregon"``, ``"kentucky"``, …). Rendered via
            core's ``portal_display_name()`` in every message — never shown
            as the raw enum value.
        carrier_id: Carrier the failure happened for.
        error_message: The clean, user-facing sentence describing what went
            wrong (the same text the operator's failure modal shows).
            Truncated to a few hundred characters before use.
        summary: The structured failure — a ``PermitFailureSummary`` or its
            ``.to_dict()`` — when one was built. Its ``evidence`` dict is
            mutated in place with ``linear_issue``/``linear_issue_url`` once
            filing completes (see :func:`_evidence_of`). A summary whose
            ``portal_issue`` is falsy and whose ``category`` names a
            credential/validation failure (wrong password, chiefly) skips
            both Linear filing and the fan-out entirely — that is the
            operator's problem, not engineering's.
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
        vehicle_id: Vehicle the failure is for, when per-vehicle. Falls back
            to ``summary``'s ``evidence["vehicle_id"]`` when not given.
        vin: VIN of the unit, for paths that only know the vehicle by what the
            portal listed. Used to name the unit on the Linear issue (and to
            resolve its ``vehicle_id``); falls back to ``evidence["vin"]``.
        task_id: Celery task id, for correlating with worker logs. Falls back
            to ``evidence["task_id"]``.
        user_id: Operator who triggered the request, when known. Falls back
            to ``evidence["user_id"]``.
        auto_retry: True when this failure came from a scheduled retry rather
            than the operator's own click. Falls back to
            ``evidence["auto_retry"]``.
        operation: Finer-grained Linear operation label than *source* alone
            gives (e.g. ``"Pay past-due CTC fee"``), feeding the Linear
            issue's title and de-dup fingerprint. Falls back to
            ``evidence["operation"]``, then to a coarse per-*source* label.
        error_code: Machine error code for the Linear issue. Falls back to
            ``summary``'s ``category``.

    Never raises. Total wall-clock budget is bounded to roughly 25s (uploading
    captured diagnostics is capped at 5s, Linear filing separately at 12s, and
    the two fan-out sends run concurrently with a 5s timeout each). Safe to
    ``await`` inline in a permit Celery task between the failure happening and
    the operator being told about it.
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
                vehicle_id=vehicle_id,
                vin=vin,
                task_id=task_id,
                user_id=user_id,
                auto_retry=auto_retry,
                operation=operation,
                error_code=error_code,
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
