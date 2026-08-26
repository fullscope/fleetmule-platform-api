"""Celery tasks for synthetic permit-portal health checks (R2).

Deliverable R2 from the permit stability-monitoring program: every 6 hours,
exercise each *live* state permit portal with **read-only** operations
(reachability, login, and — behind a flag, Kentucky only — a
``list_vehicles`` sanity check) using a real, previously-verified carrier
credential, persist the outcome, and alert through
``permit_dev_alert_service`` when something structural breaks. The point is
to catch portal selector/DOM churn — the single biggest cause of permit
breakage — before a customer does.

Two-tier design:

- :func:`run_permit_health_checks` (orchestrator) — routed to the default
  ``celery`` queue (the sweeper pattern) so it still runs even when the
  ``permits`` queue's dedicated ``--pool=solo`` browser worker is wedged or
  dead. Derives the live portal list from core's ``PORTAL_REGISTRY``, picks
  one carrier credential per portal, and dispatches
  :func:`check_portal_health` staggered 3 minutes apart so the solo-pool
  worker is never asked to run two browsers at once.
- :func:`check_portal_health` (per-portal) — the ``permits`` queue.
  ``max_retries=0`` like every other browser-touching permit task in this
  codebase: retrying can double-enroll or double-charge a real credit card
  elsewhere in this feature, and while health checks never enroll or pay,
  the queue-wide convention is "no automatic retries on this queue" and this
  task follows it.

Everything here is **strictly read-only**. Never add, remove, sync, enroll,
or pay — see the module docstring on ``permit_sync.py`` for why that
constraint exists at all.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import structlog
from fleetmule_core.integrations.permits.failure_capture import capture_permit_run
from fleetmule_core.integrations.permits.registry import (
    PORTAL_REGISTRY,
    PortalCapability,
)

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)

# ── Tunables ─────────────────────────────────────────────────────────────────

_REACHABILITY_TIMEOUT_SECONDS = 10.0
_STAGGER_SECONDS = 180  # 3 minutes between per-portal dispatches
_PRUNE_AFTER_DAYS = 90
_RECENT_OK_WINDOW_HOURS = 1
_QUARANTINE_HOURS = 24

# Failure categories a login/verify attempt can return that mean "this
# credential is locked out or wrong" rather than "the portal's UI changed".
# A subset of `permit_dev_alert_service._OPERATOR_ERROR_CATEGORIES` — health
# checks only ever hit the login/verify path, never validation-heavy
# add-vehicle flows, so `validation_error`/`invalid_registered_state` are
# deliberately excluded here (they can't occur on a pure login attempt).
_LOCKOUT_CATEGORIES: frozenset[str] = frozenset(
    {
        "invalid_credentials",
        "account_locked",
        "login_failed",
        "kyid_setup_required",
    }
)

# Categories treated as "portal blipped" — silent on the first occurrence,
# alerted only on two consecutive failures. Everything NOT in this set
# (including an unrecognised/missing category) is treated as structural:
# consistent with the rest of this codebase's "an unclassified failure is
# never assumed harmless" stance (see `_looks_like_operator_error`).
_TRANSIENT_CATEGORIES: frozenset[str] = frozenset(
    {
        "portal_unavailable",
        "captcha_failed",
        "portal_error",
        "ambiguous_response",
        "automation_interrupted",
    }
)

# Statuses a health-check row can carry (mirrors `PermitPortalHealthCheck` —
# plain strings, not a DB enum).
_STATUS_OK = "ok"
_STATUS_DEGRADED = "degraded"
_STATUS_FAILED = "failed"
_STATUS_SKIPPED = "skipped"

# A "previous failure" for the 2-consecutive-transient-failures rule.
_ALREADY_FAILING_STATUSES = (_STATUS_DEGRADED, _STATUS_FAILED)


def _portal_login_urls() -> dict[str, str]:
    """Per-portal login/base URLs used for the plain-``httpx`` reachability GET.

    Sourced from each portal's own constants module where one exists.  New
    Mexico has no ``new_mexico_constants.py`` — its SPA URL lives as a
    module-private ``_NM_SPA_URL`` inside ``new_mexico_login.py`` (not meant
    for external import), so it is pinned here directly from that same
    value / the module's own docstring instead of importing the private name.
    """
    from fleetmule_core.integrations.permits import (
        california_ctc_constants,
        kentucky_constants,
        new_york_constants,
        oregon_constants,
    )

    return {
        "oregon": oregon_constants.OR_BASE_URL,
        "kentucky": kentucky_constants.KY_BASE_URL,
        "new_york": new_york_constants.NY_PORTAL_URL,
        "california_ctc": california_ctc_constants.CA_CTC_BASE_URL,
        "new_mexico": "https://tap.state.nm.us/TAP/_/",
    }


def _live_portals() -> list[str]:
    """Portal keys whose registry entry supports AUTHENTICATE.

    This automatically excludes the lease/IRP-only entries — they have no
    login to check.
    """
    return [
        pt.value
        for pt, info in PORTAL_REGISTRY.items()
        if PortalCapability.AUTHENTICATE in info.capabilities
    ]


def _classify_category(category: str) -> str:
    """Return ``"transient"`` or ``"structural"`` for *category*."""
    return "transient" if category in _TRANSIENT_CATEGORIES else "structural"


# ── Orchestrator ─────────────────────────────────────────────────────────────


@app.task(
    name="src.workers.tasks.permit_health.run_permit_health_checks",
    queue="celery",
)
def run_permit_health_checks() -> dict:
    """Beat entry point (see `PERMIT_HEALTH_CHECK_ENABLED` gate in celery_app.py).

    Derives the live portal list, honours the `PERMIT_HEALTH_CHECK_PORTALS`
    CSV allowlist, picks one carrier credential per portal, and dispatches
    `check_portal_health` staggered 180s apart. Prunes rows older than 90
    days. Always emits `permit_health_check_run_completed` — ticket 8's
    staleness CloudWatch alarm matches on that exact event name.
    """
    return run_async(_run_permit_health_checks())


async def _run_permit_health_checks() -> dict:
    from fleetmule_core.models.permit_health import PermitPortalHealthCheck

    from src.settings import get_settings

    settings = get_settings()

    live_portals = _live_portals()
    allowlist = {
        p.strip()
        for p in (settings.PERMIT_HEALTH_CHECK_PORTALS or "").split(",")
        if p.strip()
    }
    if allowlist:
        live_portals = [p for p in live_portals if p in allowlist]

    dispatched = 0
    skipped_no_credential = 0
    stagger_index = 0

    async with get_async_db() as db:
        for portal in live_portals:
            carrier_id = await _select_credential_carrier(db, portal)
            if carrier_id is None:
                # A data state, not an incident — never alerted.
                row = PermitPortalHealthCheck(
                    portal=portal,
                    status=_STATUS_SKIPPED,
                    checks={"skip_reason": "no_candidate_credential"},
                    carrier_id=None,
                    checked_at=datetime.now(UTC),
                )
                await row.save(db)
                skipped_no_credential += 1
                logger.info(
                    "permit_health_check_skipped",
                    portal=portal,
                    carrier_id=None,
                    reason="no_candidate_credential",
                )
                continue

            check_portal_health.apply_async(
                args=[portal, carrier_id],
                countdown=stagger_index * _STAGGER_SECONDS,
            )
            stagger_index += 1
            dispatched += 1

        pruned = await _prune_old_rows(db)

    logger.info(
        "permit_health_check_run_completed",
        live_portals=live_portals,
        dispatched=dispatched,
        skipped_no_credential=skipped_no_credential,
        pruned=pruned,
    )
    return {
        "portals": live_portals,
        "dispatched": dispatched,
        "skipped_no_credential": skipped_no_credential,
        "pruned": pruned,
    }


async def _select_credential_carrier(db, portal: str) -> int | None:
    """Pick one carrier, deterministically, to run *portal*'s health check as.

    Filters ``is_active AND credential_verified AND credential_id IS NOT
    NULL``; prefers ``last_sync_status == "success"``; tiebreaks on the
    lowest id. Determinism matters — it keeps the Linear dedup fingerprint
    stable across runs instead of hopping between carriers each cycle.
    """
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from sqlmodel import select

    stmt = select(CarrierPermitConfig).where(
        CarrierPermitConfig.permit_type == portal,
        CarrierPermitConfig.is_active == True,  # noqa: E712
        CarrierPermitConfig.credential_verified == True,  # noqa: E712
        CarrierPermitConfig.credential_id.is_not(None),  # type: ignore[union-attr]
    )
    result = await db.execute(stmt)
    configs = list(result.scalars().all())
    if not configs:
        return None

    configs.sort(key=lambda c: (0 if c.last_sync_status == "success" else 1, c.id or 0))
    return configs[0].client_id


async def _prune_old_rows(db) -> int:
    """Delete health-check rows older than 90 days. Runs every orchestrator pass."""
    from fleetmule_core.models.permit_health import PermitPortalHealthCheck
    from sqlalchemy import delete

    cutoff = datetime.now(UTC) - timedelta(days=_PRUNE_AFTER_DAYS)
    stmt = (
        delete(PermitPortalHealthCheck)
        .where(PermitPortalHealthCheck.checked_at < cutoff)
        # Plain DELETE, no in-Python session sync: SQLite (unlike Postgres)
        # hands ``DateTime(timezone=True)`` values back tz-naive, so the ORM's
        # default "evaluate" sync strategy would compare an aware `cutoff`
        # against naive in-memory attributes and raise. Nothing in this
        # process holds a reference to a pruned row afterwards anyway.
        .execution_options(synchronize_session=False)
    )
    result = await db.execute(stmt)
    await db.commit()
    return result.rowcount or 0


# ── Per-portal check ─────────────────────────────────────────────────────────


@app.task(
    name="src.workers.tasks.permit_health.check_portal_health",
    bind=True,
    queue="permits",
    max_retries=0,
    soft_time_limit=420,
    time_limit=480,
)
def check_portal_health(self, portal: str, carrier_id: int) -> dict:
    """Exercise one portal read-only using *carrier_id*'s verified credential.

    Never adds, removes, syncs, enrolls, or pays. See the module docstring.
    """
    # Opened in the synchronous task body so the screenshot, request trace and
    # worker log collected inside reach `_alert_health_failure`'s Linear
    # filing — see `capture_permit_run` for why the placement matters.
    with capture_permit_run():
        try:
            return run_async(_check_portal_health(portal, carrier_id))
        except Exception as exc:  # noqa: BLE001 — a health check must never crash the worker
            logger.error(
                "permit_health_check_task_error",
                portal=portal,
                carrier_id=carrier_id,
                error=str(exc),
                exc_info=True,
            )
            return {"status": "error", "error": str(exc)}


async def _check_portal_health(portal: str, carrier_id: int) -> dict:
    from fleetmule_core.models.permit_health import PermitPortalHealthCheck

    from src.settings import get_settings

    started = time.monotonic()

    async with get_async_db() as db:
        skip_reason = await _skip_reason(db, portal, carrier_id)
        if skip_reason:
            row = PermitPortalHealthCheck(
                portal=portal,
                status=_STATUS_SKIPPED,
                checks={"skip_reason": skip_reason},
                carrier_id=carrier_id,
                checked_at=datetime.now(UTC),
            )
            await row.save(db)
            logger.info(
                "permit_health_check_skipped",
                portal=portal,
                carrier_id=carrier_id,
                reason=skip_reason,
            )
            return {"status": _STATUS_SKIPPED, "reason": skip_reason}

        previous = await _last_non_skipped_check(db, portal)

    # ── Reachability — plain httpx GET, no session/credential involved ──────
    checks: dict[str, Any] = {"reachability": await _check_reachability(portal)}

    # ── Login — reuses permit_sync._verify_credentials() verbatim ───────────
    login_result = await _run_login_check(carrier_id, portal)
    checks["login"] = login_result["checks"]

    deep_result: dict | None = None
    settings = get_settings()
    if (
        settings.PERMIT_HEALTH_CHECK_DEEP
        and portal == "kentucky"
        and login_result["class_"] == "ok"
    ):
        deep_result = await _run_deep_check(carrier_id, portal)
        checks["list_vehicles"] = deep_result["checks"]

    duration_ms = int((time.monotonic() - started) * 1000)

    overall_status, alert_needed, category, failure_summary = _compute_outcome(
        login_result, deep_result, previous
    )

    checked_at = datetime.now(UTC)
    async with get_async_db() as db:
        row = PermitPortalHealthCheck(
            portal=portal,
            status=overall_status,
            checks=checks,
            failure_summary=failure_summary,
            duration_ms=duration_ms,
            carrier_id=carrier_id,
            checked_at=checked_at,
        )
        await row.save(db)

    if overall_status == _STATUS_OK:
        if previous is not None and previous.status in _ALREADY_FAILING_STATUSES:
            await _send_recovery_ping(portal, carrier_id)
        logger.info(
            "permit_health_check_ok",
            portal=portal,
            carrier_id=carrier_id,
            duration_ms=duration_ms,
        )
        return {"status": overall_status, "duration_ms": duration_ms}

    if alert_needed:
        await _alert_health_failure(
            portal=portal,
            carrier_id=carrier_id,
            category=category,
            summary=failure_summary,
        )

    logger.info(
        "permit_health_check_failed",
        portal=portal,
        carrier_id=carrier_id,
        status=overall_status,
        category=category,
        alerted=alert_needed,
        duration_ms=duration_ms,
    )
    return {
        "status": overall_status,
        "category": category,
        "alerted": alert_needed,
        "duration_ms": duration_ms,
    }


def _compute_outcome(
    login_result: dict, deep_result: dict | None, previous
) -> tuple[str, bool, str | None, dict | None]:
    """Return ``(status, alert_needed, category, failure_summary)``.

    - All phases ok → ``ok`` (recovery handled separately by the caller).
    - Structural failure (selector/page-changed, credential/lockout-class,
      or anything unclassified) → ``failed`` + alert immediately.
    - Transient failure (network/timeout/5xx/CAPTCHA) → ``degraded`` silently
      on the first occurrence; ``failed`` + alert on 2 consecutive failures
      (``previous`` was itself ``degraded``/``failed``).
    """
    login_ok = login_result["class_"] == "ok"
    deep_ok = deep_result is None or deep_result["class_"] == "ok"
    if login_ok and deep_ok:
        return _STATUS_OK, False, None, None

    if not login_ok:
        fail_class = login_result["class_"]
        category = login_result["category"]
        failure_summary = login_result["summary"]
    else:
        fail_class = deep_result["class_"]  # type: ignore[index]
        category = deep_result["category"]  # type: ignore[index]
        failure_summary = deep_result["summary"]  # type: ignore[index]

    if fail_class == "structural":
        return _STATUS_FAILED, True, category, failure_summary

    # Transient.
    if previous is not None and previous.status in _ALREADY_FAILING_STATUSES:
        return _STATUS_FAILED, True, category, failure_summary
    return _STATUS_DEGRADED, False, category, failure_summary


# ── Phase implementations ───────────────────────────────────────────────────


async def _check_reachability(portal: str) -> dict:
    """Plain ``httpx`` GET of the portal's login URL, 10s timeout.

    Separated from the login phase so the health-check row can distinguish
    "the portal is down" from "our selectors are broken" — the distinction
    that makes the resulting alert actionable.
    """
    url = _portal_login_urls().get(portal)
    if not url:
        return {"ok": False, "status_code": None, "elapsed_ms": None, "error": "no_url"}

    started = time.monotonic()
    try:
        async with httpx.AsyncClient(
            timeout=_REACHABILITY_TIMEOUT_SECONDS, follow_redirects=True
        ) as client:
            response = await client.get(url)
        elapsed_ms = int((time.monotonic() - started) * 1000)
        return {
            "ok": response.status_code < 500,
            "status_code": response.status_code,
            "elapsed_ms": elapsed_ms,
        }
    except Exception as exc:  # noqa: BLE001 — reachability must never raise
        elapsed_ms = int((time.monotonic() - started) * 1000)
        return {
            "ok": False,
            "status_code": None,
            "elapsed_ms": elapsed_ms,
            "error": str(exc)[:200],
        }


async def _run_login_check(carrier_id: int, portal: str) -> dict:
    """Run the login phase via ``permit_sync._verify_credentials`` verbatim.

    Returns ``{"class_": "ok"|"transient"|"structural", "category": str|None,
    "summary": dict|None, "checks": dict}``.

    ``suppress_dev_alert=True`` stops ``_verify_credentials`` from firing its
    own inline, non-health-check alert on failure — this task applies its own
    ``is_health_check=True`` alert policy (2-consecutive-transient-failures,
    the ``health:``-prefixed Linear fingerprint) just below instead. See
    ``_alert_credential_verify_failure``'s docstring in ``permit_sync.py``.
    """
    from src.workers.tasks.permit_sync import _verify_credentials

    try:
        result = await _verify_credentials(
            carrier_id, portal, None, suppress_dev_alert=True
        )
    except Exception as exc:  # noqa: BLE001 — never let this escape the health check
        logger.warning(
            "permit_health_check_login_exception",
            portal=portal,
            carrier_id=carrier_id,
            error=str(exc),
        )
        summary = {
            "category": "unexpected_error",
            "detail": str(exc)[:500],
            "portal_issue": None,
        }
        return {
            "class_": "structural",
            "category": "unexpected_error",
            "summary": summary,
            "checks": {"ok": False, "error": str(exc)[:200]},
        }

    if result.get("success"):
        return {
            "class_": "ok",
            "category": None,
            "summary": None,
            "checks": {"ok": True, "message": result.get("message")},
        }

    failure = result.get("failure") or {}
    category = str(failure.get("category") or result.get("error") or "unknown")
    summary = failure or {
        "category": category,
        "detail": result.get("error"),
        "portal_issue": None,
    }
    return {
        "class_": _classify_category(category),
        "category": category,
        "summary": summary,
        "checks": {
            "ok": False,
            "category": category,
            "error": result.get("error"),
        },
    }


async def _run_deep_check(carrier_id: int, portal: str) -> dict:
    """Kentucky-only ``list_vehicles`` sanity check, behind ``PERMIT_HEALTH_CHECK_DEEP``.

    Reuses the just-established KY session (cookie cache, same as
    ``_verify_credentials`` uses) so this does not cost a second login
    attempt against the portal.
    """
    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from sqlmodel import select

    from src.services.permit_credential_service import resolve_permit_credential
    from src.workers.tasks.permit_sync import (
        _get_cookie_cache,
        _get_portal_client,
        _release_db,
    )

    cache = None
    try:
        async with get_async_db() as db:
            stmt = select(CarrierPermitConfig).where(
                CarrierPermitConfig.client_id == carrier_id,
                CarrierPermitConfig.permit_type == portal,
                CarrierPermitConfig.is_active == True,  # noqa: E712
            )
            config = (await db.execute(stmt)).scalars().first()
            credential = await resolve_permit_credential(db, carrier_id, portal)
            if not config or not credential:
                return {
                    "class_": "ok",  # not a check failure — nothing to run
                    "category": None,
                    "summary": None,
                    "checks": {"skipped": True, "reason": "no_credential"},
                }

            client_ = _get_portal_client(portal, credential, config)
            cache = await _get_cookie_cache()
            await _release_db(db)

        await client_.ensure_session(
            cookie_cache=cache, carrier_id=carrier_id, portal_name=portal
        )
        vehicles = await client_.list_vehicles()
        return {
            "class_": "ok",
            "category": None,
            "summary": None,
            "checks": {"ok": True, "vehicle_count": len(vehicles)},
        }
    except Exception as exc:  # noqa: BLE001 — deep check must never raise
        logger.warning(
            "permit_health_check_deep_exception",
            portal=portal,
            carrier_id=carrier_id,
            error=str(exc),
        )
        summary = {
            "category": "unexpected_error",
            "detail": str(exc)[:500],
            "portal_issue": None,
        }
        return {
            "class_": "structural",
            "category": "unexpected_error",
            "summary": summary,
            "checks": {"ok": False, "error": str(exc)[:200]},
        }
    finally:
        if cache:
            import contextlib

            with contextlib.suppress(Exception):
                await cache._redis.aclose()


# ── Skip guards + quarantine ─────────────────────────────────────────────────


async def _skip_reason(db, portal: str, carrier_id: int) -> str | None:
    """Return a skip reason, or None to proceed.

    Checked, in order: an active fetch/permit run for this portal+carrier,
    a recent (< 1h) ``ok`` check, then a 24h lockout quarantine.
    """
    from fleetmule_core.models.permit import (
        PermitFetchStatus,
        PermitInventoryFetch,
        PermitStatus,
        VehiclePermit,
    )
    from sqlmodel import select

    fetch_stmt = (
        select(PermitInventoryFetch.id)
        .where(
            PermitInventoryFetch.client_id == carrier_id,
            PermitInventoryFetch.permit_type == portal,
            PermitInventoryFetch.status.in_(
                [PermitFetchStatus.pending, PermitFetchStatus.in_progress]
            ),
        )
        .limit(1)
    )
    if (await db.execute(fetch_stmt)).first():
        return "active_inventory_fetch"

    permit_stmt = (
        select(VehiclePermit.id)
        .where(
            VehiclePermit.client_id == carrier_id,
            VehiclePermit.permit_type == portal,
            VehiclePermit.status.in_(
                [PermitStatus.in_progress, PermitStatus.triggered]
            ),
        )
        .limit(1)
    )
    if (await db.execute(permit_stmt)).first():
        return "active_permit_run"

    last_ok = await _last_ok_check(db, portal, carrier_id)
    if last_ok is not None:
        # SQLite (unlike Postgres) hands DateTime(timezone=True) values back
        # tz-naive; assume UTC (the only thing this column is ever written
        # as) rather than let a naive/aware subtraction raise.
        if last_ok.tzinfo is None:
            last_ok = last_ok.replace(tzinfo=UTC)
        age = datetime.now(UTC) - last_ok
        if age < timedelta(hours=_RECENT_OK_WINDOW_HOURS):
            return "recent_ok"

    if await _is_quarantined(db, portal):
        return "quarantined"

    return None


async def _last_ok_check(db, portal: str, carrier_id: int) -> datetime | None:
    from fleetmule_core.models.permit_health import PermitPortalHealthCheck
    from sqlmodel import select

    stmt = (
        select(PermitPortalHealthCheck.checked_at)
        .where(
            PermitPortalHealthCheck.portal == portal,
            PermitPortalHealthCheck.carrier_id == carrier_id,
            PermitPortalHealthCheck.status == _STATUS_OK,
        )
        .order_by(PermitPortalHealthCheck.checked_at.desc())
        .limit(1)
    )
    return (await db.execute(stmt)).scalars().first()


async def _last_non_skipped_check(db, portal: str):
    """Most recent non-``skipped`` row for *portal*, across any carrier.

    Keyed on portal alone, deliberately — not portal+carrier.
    :func:`_select_credential_carrier` can pick a *different* carrier from
    one run to the next (a real sync flips ``last_sync_status`` under it), so
    scoping this by carrier would silently reset the transient-failure
    streak every time the chosen carrier changes: portal health is a
    property of the *portal*, not of whichever carrier happened to be
    borrowed to check it this cycle.
    """
    from fleetmule_core.models.permit_health import PermitPortalHealthCheck
    from sqlmodel import select

    stmt = (
        select(PermitPortalHealthCheck)
        .where(
            PermitPortalHealthCheck.portal == portal,
            PermitPortalHealthCheck.status != _STATUS_SKIPPED,
        )
        .order_by(PermitPortalHealthCheck.checked_at.desc())
        .limit(1)
    )
    return (await db.execute(stmt)).scalars().first()


async def _is_quarantined(db, portal: str) -> bool:
    """True when a lockout-class failure landed for this portal within the
    last 24 hours.

    Keyed on portal alone, deliberately — not portal+carrier; see
    :func:`_last_non_skipped_check` for why. Scoping by carrier would let a
    later credential-selection swap to a different carrier silently drop an
    active quarantine — exactly the real-credential lockout risk this guard
    exists to prevent.

    Implemented statelessly — no separate quarantine table — by scanning
    ``failed`` rows in the lookback window for a lockout-class category in
    either ``failure_summary`` or the raw ``checks["login"]`` payload (the
    login phase always writes ``category`` to both). Any matching row within
    the window, not just the most recent ``failed`` row, keeps the
    quarantine active — a later *different* kind of failure (say, a
    transient reachability blip) must not accidentally lift a still-active
    lockout.
    """
    from fleetmule_core.models.permit_health import PermitPortalHealthCheck
    from sqlmodel import select

    cutoff = datetime.now(UTC) - timedelta(hours=_QUARANTINE_HOURS)
    stmt = select(PermitPortalHealthCheck).where(
        PermitPortalHealthCheck.portal == portal,
        PermitPortalHealthCheck.status == _STATUS_FAILED,
        PermitPortalHealthCheck.checked_at >= cutoff,
    )
    rows = (await db.execute(stmt)).scalars().all()
    for row in rows:
        category = (row.failure_summary or {}).get("category") or (
            (row.checks or {}).get("login", {}).get("category")
        )
        if category in _LOCKOUT_CATEGORIES:
            return True
    return False


# ── Alerting ─────────────────────────────────────────────────────────────────


async def _alert_health_failure(
    *,
    portal: str,
    carrier_id: int,
    category: str | None,
    summary: dict | None,
) -> None:
    from src.services.permit_dev_alert_service import report_permit_failure

    error_message = (summary or {}).get("detail") or category or "Health check failed"
    try:
        await report_permit_failure(
            db=None,
            source="health_check",
            portal=portal,
            carrier_id=carrier_id,
            error_message=error_message,
            summary=summary,
            is_health_check=True,
            operation="health_check",
            error_code=category,
        )
    except Exception as exc:  # noqa: BLE001 — alerting must never break the check
        logger.warning(
            "permit_health_check_alert_failed",
            portal=portal,
            carrier_id=carrier_id,
            error=str(exc),
        )


async def _send_recovery_ping(portal: str, carrier_id: int) -> None:
    from src.services.permit_dev_alert_service import report_permit_recovery

    try:
        await report_permit_recovery(portal=portal, carrier_id=carrier_id)
    except Exception as exc:  # noqa: BLE001 — never break the check over a ping
        logger.warning(
            "permit_health_check_recovery_ping_failed",
            portal=portal,
            carrier_id=carrier_id,
            error=str(exc),
        )
