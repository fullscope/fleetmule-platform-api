"""The one shape a permit failure/success is allowed to take once it leaves
this process — to the web app, to the AI agent (Molly), or to anything else
that reads a `/permits/**` or clearinghouse response.

This is a **self-contained port** of the shared contract in
``docs/tickets/PERM-LEAK-00-shared-contract.md`` (catalogue + banned
vocabulary). It is intentionally NOT imported from ``fleetmule_core`` —
fm-api is pinned to a fleetmule-core tag that predates the core-side port,
and bumping that pin is a separate, deliberate release step (see
PERM-LEAK-01). Keep this file's catalogue and banned-term list in sync with
the shared contract by hand until the pin moves.

## Why this exists (see docs/audits/2026-09-09-permits-agent-internals-leak.md)

Portal failure summaries (``PermitFailureSummary``, built in fleetmule-core's
portal clients) carry engineering text ("selectors need updating", "automated
session", "CaptchaSonic API key", "report this to engineering"), raw
``evidence`` (page URLs, DOM errors, raw Playwright exceptions), presigned S3
screenshot URLs with AWS STS tokens, ``s3_key``s, and Linear issue URLs/ids.
None of that may ever reach a user or a model — Molly repeats whatever a tool
result says almost verbatim, and a presigned URL in tool context is a live
AWS credential handed to a third-party LLM.

## The one rule

A user/agent-facing failure payload is EXACTLY this shape, nothing more::

    {
        "title": "<safe headline>",
        "category": "<stable code, unchanged>",
        "portal_issue": "<safe banner or null>",
        "portal_name": "New Mexico TAP",
        "retry_eligible": true,
        "can_proceed_payment": false,
        "user_message": "<safe sentence(s) from the catalogue below>",
    }

``can_proceed_payment`` is the one addition beyond the original contract: the
California CTC ``non_compliant`` outcome needs it to keep the web dialog's
"Pay the past-due fee" action working now that ``evidence`` (where it used to
live) is gone. It defaults to ``false`` for every other category.

Dropped everywhere (API responses, agent tool results, web props): ``detail``,
``suggested_action``, ``evidence``, ``screenshot_url``, ``screenshot_at_failure``,
``linear_issue``, ``linear_issue_url``, ``raw_error``, ``page_url``,
``dom_errors``, ``captcha_resolved``, ``portal_message``, ``s3_key``, bucket
names, Celery task names, stack traces, exception text, and — for
``non_compliant`` — a bare ``reasons`` key (the state's reasons are folded
into ``user_message`` instead, each individually dropped if it fails the
banned-vocabulary check).

A success payload keeps only: ``success``, ``action``, ``document_id``,
``filename``, ``proof_document_id``, ``records_updated``, ``message`` (itself
scrubbed) — never ``s3_key``, a bucket name, or a presigned URL.

Internal channels (``permit_dev_alert_service``, ``permit_linear_service``,
structlog) are explicitly NOT in scope here and must keep receiving the full
internal summary — this module only guards the boundary a user or a model can
read.
"""

from __future__ import annotations

import re
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

# ── Banned vocabulary ───────────────────────────────────────────────────────
# Case-insensitive, word-boundary. Kept in one flat list (rather than split by
# "phrase" vs "word") so `contains_banned_term` can build one compiled regex.
# Mirrors docs/tickets/PERM-LEAK-00-shared-contract.md verbatim — do not
# add/remove an entry here without updating that doc (and the sibling ports in
# fleetmule-core, fleetmule-agents, fleetmule-web).
BANNED_USER_FACING_TERMS: tuple[str, ...] = (
    "selector",
    "selectors",
    "automation",
    "automated",
    "headless",
    "playwright",
    "chromium",
    "browser",
    "scrape",
    "scraper",
    "scraping",
    "crawler",
    "bot",
    "anti-bot",
    "captcha",
    "recaptcha",
    "hcaptcha",
    "turnstile",
    "cloudflare",
    "captchasonic",
    "capsolver",
    "locator",
    "dom",
    "markup",
    "html",
    "xpath",
    "iframe",
    "toggle",
    "wizard",
    "click",
    "clicked",
    "risk check",
    "engineering",
    "our engineers",
    "support engineers",
    "report this to",
    "selenium",
    "session",
    "celery",
    "worker",
    "task name",
    "traceback",
    "stack trace",
    "exception",
    "timeout(ms)",
    "waiting for",
    "goto",
    "net::",
    "err_",
)

# Word-boundary matching breaks down for a few punctuation-heavy entries
# ("net::", "err_", "timeout(ms)") — `\b` does not sit next to `:`, `_` is a
# word character so `\berr_\b` never matches "err_connection_refused", and the
# parens in "timeout(ms)" are regex metacharacters. Those are matched as plain
# (escaped) substrings instead; every other entry keeps `\b...\b` so "session"
# does not flag "expression" but does flag "automated session".
_SUBSTRING_TERMS = {"net::", "err_", "timeout(ms)"}
_WORD_TERMS = [t for t in BANNED_USER_FACING_TERMS if t not in _SUBSTRING_TERMS]

_WORD_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in _WORD_TERMS) + r")\b",
    re.IGNORECASE,
)
_SUBSTRING_PATTERN = re.compile(
    "|".join(re.escape(t) for t in _SUBSTRING_TERMS),
    re.IGNORECASE,
)

# Allowed even though they might look adjacent to banned wording: portal,
# state portal, sign-in, credentials, payment card, VIN, plate, retry,
# "our team has been notified", "Fleetmule support". None of these collide
# with the patterns above, so no explicit allowlist regex is needed — this is
# just documentation of intent.


def contains_banned_term(text: str | None) -> bool:
    """True if *text* contains any banned engineering/automation vocabulary."""
    if not text:
        return False
    return bool(_WORD_PATTERN.search(text) or _SUBSTRING_PATTERN.search(text))


# ── Category → user_message catalogue ───────────────────────────────────────
# Single source of truth for user/agent-facing copy. `{portal}` is substituted
# with the resolved portal display name (falls back to a generic phrase when
# unknown). Keep in sync with docs/tickets/PERM-LEAK-00-shared-contract.md.

_GENERIC_PORTAL_NAME = "The permit portal"

_GENERIC_ENTRY = {
    "title": "{portal} request could not be completed",
    "user_message": (
        "{portal} isn't responding the way we expect right now. Our team has "
        "been notified and is looking into it. Please try again later."
    ),
    "portal_issue": "{portal} is having issues right now",
}

# Every category `PermitFailureSummary.category` can carry that shares the
# generic "portal isn't responding" copy.
_GENERIC_CATEGORIES = (
    "portal_layout_changed",
    "portal_unavailable",
    "portal_error",
    "captcha_failed",
    "sso_incomplete",
    "automation_error",
    "unknown",
    "session_expired",
)

# Used by `_opaque_task_failure` for the one scenario that is not built from
# a `PermitFailureSummary` at all: a task that died without ever classifying
# itself, while cancelling a permit. `"cancel_failed"` is the same category
# key the PERM-LEAK-00 shared contract's later revision has core itself
# start emitting for this scenario (see `_unknown_cancellation_outcome` in
# `src/workers/tasks/permit_sync.py`, which still emits `"automation_error"`
# pending that core-side change) — kept in sync here so the two never drift
# once the core pin moves.
CANCELLATION_UNKNOWN_CATEGORY = "cancel_failed"

USER_MESSAGE_CATALOGUE: dict[str, dict[str, str | None]] = {
    **{c: dict(_GENERIC_ENTRY) for c in _GENERIC_CATEGORIES},
    "invalid_credentials": {
        "title": "{portal} sign-in details were rejected",
        "user_message": (
            "The saved sign-in details for {portal} were rejected. Update "
            "them in Settings → Credentials, then try again."
        ),
        "portal_issue": None,
    },
    "account_locked": {
        "title": "{portal} account appears locked",
        "user_message": (
            "The {portal} account appears to be locked after repeated "
            "sign-in attempts. Unlock it on the state's website, then try "
            "again."
        ),
        "portal_issue": None,
    },
    "kyid_setup_required": {
        "title": "Kentucky KYID account needs one-time setup",
        "user_message": (
            "The Kentucky KYID account needs a one-time setup on the "
            "state's website (email verification and account recovery) "
            "before permits can be requested."
        ),
        "portal_issue": None,
    },
    "validation_error": {
        "title": "{portal} rejected the vehicle details",
        "user_message": "{portal} rejected the vehicle details.",
        "portal_issue": None,
    },
    "govhub_validation_error": {
        "title": "{portal} rejected the vehicle details",
        "user_message": "{portal} rejected the vehicle details.",
        "portal_issue": None,
    },
    "invalid_vin": {
        "title": "{portal} rejected the vehicle details",
        "user_message": "{portal} rejected the vehicle details.",
        "portal_issue": None,
    },
    "duplicate_enrollment": {
        "title": "Vehicle is already enrolled on {portal}",
        "user_message": (
            "This vehicle is already enrolled on {portal}. No action "
            "needed — the existing permit will be used."
        ),
        "portal_issue": None,
    },
    "duplicate_vin": {
        "title": "Vehicle is already enrolled on {portal}",
        "user_message": (
            "This vehicle is already enrolled on {portal}. No action "
            "needed — the existing permit will be used."
        ),
        "portal_issue": None,
    },
    "no_payment_card": {
        "title": "No payment card on file",
        "user_message": (
            "No active payment card is set for {portal}. Add one in "
            "Settings → Permit Cards, then try again."
        ),
        "portal_issue": None,
    },
    "payment_declined": {
        "title": "Payment card was declined",
        "user_message": (
            "The payment card was declined for the {portal} fee. Use a "
            "different card or contact the card issuer, then try again."
        ),
        "portal_issue": None,
    },
    "fee_not_found": {
        "title": "No outstanding fee found",
        "user_message": (
            "No outstanding {portal} fee was found for this vehicle. It "
            "may already be compliant."
        ),
        "portal_issue": None,
    },
    "ambiguous_response": {
        "title": "Couldn't confirm the {portal} result",
        "user_message": (
            "We couldn't confirm whether the {portal} request went "
            "through. Check this vehicle on the state portal before "
            "requesting again, to avoid a duplicate charge."
        ),
        "portal_issue": "{portal} is having issues right now",
    },
    CANCELLATION_UNKNOWN_CATEGORY: {
        "title": "Cancellation outcome unknown",
        "user_message": (
            "This cancellation stopped partway through and its outcome is "
            "unknown. Check the vehicle on the state portal before trying "
            "again."
        ),
        "portal_issue": None,
    },
    # What `remove_vehicle_from_portal` carries today for KY/OR/NY when the
    # portal itself says the vehicle isn't enrolled there.
    "vehicle_not_found": {
        "title": "Vehicle not found on {portal}",
        "user_message": (
            "This vehicle isn't on the {portal} enrollment list, so there "
            "is nothing to cancel there. It may already have been removed "
            "or was never enrolled."
        ),
        "portal_issue": None,
    },
    # Alias of `vehicle_not_found` — some portal clients report this outcome
    # under this category name instead.
    "not_found_on_portal": {
        "title": "Vehicle not found on {portal}",
        "user_message": (
            "This vehicle isn't on the {portal} enrollment list, so there "
            "is nothing to cancel there. It may already have been removed "
            "or was never enrolled."
        ),
        "portal_issue": None,
    },
    "cancel_must_wait": {
        "title": "{portal} needs more time",
        "user_message": (
            "{portal} processes changes overnight. Try this cancellation "
            "again after the next business day."
        ),
        "portal_issue": None,
    },
    "cancel_vehicle_mismatch": {
        "title": "Vehicle details don't match {portal}",
        "user_message": (
            "The vehicle on file with {portal} doesn't match this "
            "vehicle's VIN or unit number, so nothing was cancelled. Check "
            "the vehicle details and try again."
        ),
        "portal_issue": None,
    },
    # Not a failure of ours — the state portal itself reports the vehicle as
    # non-compliant. `user_message` here is a static fallback only; the real
    # text is built dynamically in `public_failure_view` (it needs the
    # state's own reasons and `can_proceed_payment`, neither of which a
    # static template can hold), but this entry still has to exist so the
    # catalogue-wide banned-vocabulary self-test has something to check.
    "non_compliant": {
        "title": "California CTC reports this vehicle as non-compliant",
        "user_message": (
            "California DMV CTC reports this vehicle as non-compliant. "
            "Check the vehicle on the CTC Fees & Payments page."
        ),
        "portal_issue": None,
    },
}

# Categories whose user_message may append the portal's own validation
# sentence (from `failure["detail"]`), when that sentence itself passes the
# banned-vocabulary check.
_VALIDATION_CATEGORIES = frozenset(
    {"validation_error", "govhub_validation_error", "invalid_vin"}
)

# California CTC's "vehicle is non-compliant" outcome: the state's own reasons
# and the "can a past-due fee be paid from here" flag both live in the raw
# failure's `evidence` today (see permit_automation.py's get-document task).
_NON_COMPLIANT_CATEGORY = "non_compliant"

_UNKNOWN_ENTRY = USER_MESSAGE_CATALOGUE["unknown"]


# This category is CA CTC-specific — the only source of a "non_compliant"
# outcome is `CTCDocumentResult` — so its portal name is a fixed literal
# rather than a `{portal}`-templated lookup (the registry's own display name,
# "California CTC", does not match the contract's canonical "California DMV
# CTC").
_NON_COMPLIANT_PORTAL_NAME = "California DMV CTC"

# The state's own compliance reasons are free text, so an unusually long one
# is truncated rather than dropped outright — a reason a human wrote is
# ordinary business text, not the kind of thing worth losing entirely over
# length alone.
_NON_COMPLIANT_REASON_MAX_LEN = 120


def _non_compliant_user_message(*, can_proceed_payment: bool, reasons: list) -> str:
    """Build the ``non_compliant`` category's user_message.

    Each reason is dropped individually when it fails the banned-vocabulary
    check, rather than discarding the whole list — the state's own
    compliance reasons are ordinary business text ("registration lapsed",
    "insurance on file expired") and one contaminated entry must not hide the
    rest. The reasons are folded into the sentence itself; they are never
    returned as their own ``reasons`` key.
    """
    safe_reasons = []
    for r in reasons:
        if not isinstance(r, str):
            continue
        r = r.strip()
        if not r or contains_banned_term(r):
            continue
        if len(r) > _NON_COMPLIANT_REASON_MAX_LEN:
            r = r[: _NON_COMPLIANT_REASON_MAX_LEN - 1].rstrip() + "…"
        safe_reasons.append(r)
    suffix = f": {'; '.join(safe_reasons)}" if safe_reasons else ""
    base = (
        f"{_NON_COMPLIANT_PORTAL_NAME} reports this vehicle as non-compliant{suffix}."
    )
    if can_proceed_payment:
        return f"{base} A past-due fee can be paid from here."
    return f"{base} Check the vehicle on the CTC Fees & Payments page."


def _resolve_portal_display_name(permit_type: Any | None) -> str | None:
    """Best-effort portal display name lookup from the permits registry.

    Never raises: an unrecognised or malformed `permit_type` (a Celery task's
    `args` are not schema-validated) falls back to ``None`` rather than
    taking down a response over a cosmetic name.
    """
    if not permit_type:
        return None
    try:
        from fleetmule_core.integrations.permits.registry import (
            portal_display_name,
        )

        return portal_display_name(permit_type)
    except Exception:  # noqa: BLE001 — cosmetic lookup only
        return None


def scrub_message(text: str, *, category: str | None = None) -> str:
    """Return *text* unchanged, unless it trips the banned-vocabulary check.

    Defense in depth: every string in the public view has already been built
    from the catalogue above, so this should never fire in practice — it
    exists for the string that reaches here some other way (a portal's own
    validation sentence, an ``op_result.message`` built outside this module).

    On a hit, the whole string is replaced by the catalogue's generic
    "unknown" text (never a redacted/partial version of the original — a
    partially-redacted sentence is still a hint), and a warning is logged
    with the *category* only, never the offending text.
    """
    if not contains_banned_term(text):
        return text
    logger.warning(
        "permit_failure_public_scrub_hit",
        category=category or "unknown",
    )
    return _UNKNOWN_ENTRY["user_message"].format(portal=_GENERIC_PORTAL_NAME)


# The exact key set `public_failure_view` returns — used to detect a dict
# that has already been through this function once (see the passthrough
# branch below).
_PUBLIC_VIEW_KEYS = frozenset(
    {
        "title",
        "category",
        "portal_issue",
        "portal_name",
        "retry_eligible",
        "can_proceed_payment",
        "user_message",
    }
)


def _passthrough_public_view(failure: dict) -> dict:
    """Re-validate an already-public failure view rather than re-deriving it.

    Still runs every string through :func:`scrub_message` (cheap and a no-op
    on text that already passed) so this stays defense-in-depth rather than
    a bare passthrough.
    """
    category = failure.get("category")
    if not isinstance(category, str):
        category = "unknown"
    portal_issue = failure.get("portal_issue")
    return {
        "title": scrub_message(str(failure.get("title") or ""), category=category),
        "category": category,
        "portal_issue": (
            scrub_message(str(portal_issue), category=category)
            if portal_issue is not None
            else None
        ),
        "portal_name": failure.get("portal_name") or _GENERIC_PORTAL_NAME,
        "retry_eligible": bool(failure.get("retry_eligible")),
        "can_proceed_payment": bool(failure.get("can_proceed_payment")),
        "user_message": scrub_message(
            str(failure.get("user_message") or ""), category=category
        ),
    }


def public_failure_view(
    failure: dict | None,
    *,
    portal_name: str | None = None,
    permit_type: Any | None = None,
) -> dict | None:
    """Project a raw ``PermitFailureSummary``-shaped dict to the public view.

    Returns ``None`` when *failure* is ``None`` (a successful result has no
    failure to show). Anything not on the allowlist below —
    ``suggested_action``, ``evidence``, ``detail``, or any other key a caller
    might have left on the dict — is dropped by construction: this function
    only ever reads ``category``, ``portal_name``, ``retry_eligible``,
    ``can_proceed_payment``/``reasons`` (or their ``evidence``-nested form,
    for the CA CTC ``non_compliant`` category only) and (for the handful of
    validation categories) ``detail`` off the input, and builds every other
    field itself from the catalogue.
    """
    if failure is None:
        return None
    if not isinstance(failure, dict):
        failure = {}

    if set(failure.keys()) == _PUBLIC_VIEW_KEYS:
        # Already the public view — a worker task now builds its Celery
        # result through this same function (PERM-LEAK-02 worker hardening),
        # so the API layer's own sanitization pass sees an already-sanitized
        # dict on the common path, not a raw `PermitFailureSummary.to_dict()`.
        # Re-deriving from `category` here would lose content that only
        # survives in the already-built `user_message` — `non_compliant`'s
        # per-run reasons, a validation category's appended portal
        # sentence — since neither is kept as a separate key in this shape.
        # A raw summary's key set (`title`/`detail`/`category`/
        # `suggested_action`/`portal_issue`/`portal_name`/`retry_eligible`/
        # `evidence`) never collides with this one, so the check is safe.
        return _passthrough_public_view(failure)

    category = failure.get("category")
    if not isinstance(category, str) or category not in USER_MESSAGE_CATALOGUE:
        category = "unknown"

    if category == _NON_COMPLIANT_CATEGORY:
        # Fixed literal, not a `{portal}`-templated lookup — see
        # `_NON_COMPLIANT_PORTAL_NAME`'s docstring.
        resolved_portal = _NON_COMPLIANT_PORTAL_NAME
    else:
        resolved_portal = (
            portal_name
            or failure.get("portal_name")
            or _resolve_portal_display_name(permit_type)
            or _GENERIC_PORTAL_NAME
        )

    # `can_proceed_payment`/`reasons` were written into `evidence` by the
    # worker (see permit_automation.py's CA CTC get-document task) before
    # this module existed — read from there when not present at the top
    # level, rather than requiring every producer to be rewritten first.
    raw_evidence = failure.get("evidence")
    raw_evidence = raw_evidence if isinstance(raw_evidence, dict) else {}
    can_proceed_payment = bool(
        failure.get("can_proceed_payment", raw_evidence.get("can_proceed_payment"))
    )

    entry = USER_MESSAGE_CATALOGUE[category]
    portal_issue = entry["portal_issue"]

    if category == _NON_COMPLIANT_CATEGORY:
        # Dynamic: needs the state's own reasons and can_proceed_payment,
        # neither of which a static `{portal}` template can hold.
        title = str(entry["title"])
        raw_reasons = failure.get("reasons", raw_evidence.get("reasons")) or []
        user_message = _non_compliant_user_message(
            can_proceed_payment=can_proceed_payment, reasons=raw_reasons
        )
    else:
        title = str(entry["title"]).format(portal=resolved_portal)
        user_message = str(entry["user_message"]).format(portal=resolved_portal)
        if portal_issue is not None:
            portal_issue = str(portal_issue).format(portal=resolved_portal)

        if category in _VALIDATION_CATEGORIES:
            portal_detail = failure.get("detail")
            if isinstance(portal_detail, str):
                portal_detail = portal_detail.strip()
                if portal_detail and not contains_banned_term(portal_detail):
                    user_message = f"{user_message} {portal_detail}"

    retry_eligible = bool(failure.get("retry_eligible"))

    return {
        "title": scrub_message(title, category=category),
        "category": category,
        "portal_issue": (
            scrub_message(portal_issue, category=category)
            if portal_issue is not None
            else None
        ),
        "portal_name": resolved_portal,
        "retry_eligible": retry_eligible,
        "can_proceed_payment": can_proceed_payment,
        "user_message": scrub_message(user_message, category=category),
    }


# ── Success payloads ─────────────────────────────────────────────────────────

_SUCCESS_ALLOWED_KEYS = (
    "success",
    "action",
    "document_id",
    "filename",
    "proof_document_id",
    "records_updated",
    "message",
)


def public_task_result(
    result: Any,
    *,
    task_name: str | None = None,
    permit_type: Any | None = None,
) -> dict:
    """Project a Celery permit task's raw result dict to the public shape.

    Keeps only the allowlisted success keys (``success``, ``action``,
    ``document_id``, ``filename``, ``proof_document_id``, ``records_updated``,
    ``message``) plus ``failure`` = :func:`public_failure_view`. Never
    forwards ``s3_key``, a bucket name, a presigned URL, ``evidence``, or
    ``suggested_action`` — those simply are not on the allowlist, so a caller
    handing this function a dict carrying them gets a clean result regardless.
    """
    if not isinstance(result, dict):
        # An unstructured / non-dict result — nothing safe to say about it.
        failure_view = public_failure_view(
            {"category": "unknown"}, permit_type=permit_type
        )
        return {"success": False, "failure": failure_view}

    view: dict[str, Any] = {}
    for key in _SUCCESS_ALLOWED_KEYS:
        if key in result:
            view[key] = result[key]

    if isinstance(view.get("message"), str):
        view["message"] = scrub_message(view["message"])

    raw_failure = result.get("failure")
    failure_portal_name = (
        raw_failure.get("portal_name") if isinstance(raw_failure, dict) else None
    )
    view["failure"] = public_failure_view(
        raw_failure,
        portal_name=failure_portal_name,
        permit_type=permit_type,
    )

    if "success" not in view:
        view["success"] = result.get("success", view["failure"] is None) is not False

    return view
