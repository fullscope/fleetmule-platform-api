"""AccuSource drug tests: where the order stands, and how it ended.

A drug-only AccuSource profile reports through several webhooks, and none of
them alone says how the test ended (confirmed with AccuSource, 2026-10-15):

- ``order_status_change`` — each order's status, numeric (``status_id``: 32
  Pending Submission, 50 Ordered, 39 In Progress, 66 On Hold, 40 Review,
  5 Completed, 33 Cancelled). Sent on creation too.
- ``drug_order_updates`` — the drug vendor's own registration, collection, lab
  and MRO events, passed through. It has **no** ``type`` field and names the
  profile ``profileID``; the endpoint recognises it by shape.
- ``drug_report_ready`` — every drug order is Completed **or Cancelled**. The
  payload does not say which: a cancelled no-show sends it too, with a report
  URL for a mostly empty report.
- ``profile_complete`` then ``final_report_ready`` — the whole profile is done.

So "is the result in?" is answered from the drug orders' own statuses, read
live with ``GET /api/v2/profile/{id}`` where it matters. That endpoint returns
order statuses as *text* (``completed`` / ``cancelled``, other states as the
numeric id in string form) and marks drug orders ``serviceTypeAlias == "drug"``.

Everything learned is kept in ``drug_test_notes["accusource_tracking"]``,
stamped with the profile it describes, so a re-ordered test (new profile id)
starts a clean history without anyone having to clear the old one. The block
feeds the tracking card (:func:`build_snapshot`) and the decision
(:func:`reconcile`), which the webhooks, the poller
(``src/workers/tasks/accusource_drug_poll.py``) and the refresh route share, so
the three cannot disagree about what a status means.

``drug_test_status`` keeps its meaning: ``results_ready`` is "the report is
here, a person records pass/fail". A cancelled order does not move it — there
is no ``cancelled`` drug status — it is recorded as the tracking outcome, the
carrier is told once, and the card offers the reset, as MedStop's does.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import structlog
from fleetmule_core.models.driver import Driver

logger = structlog.get_logger(__name__)

TRACKING_KEY = "accusource_tracking"

#: Oldest events are dropped past this; the vendor pass-through can be chatty.
MAX_EVENTS = 60

#: How far ahead of our clock a vendor event time may be and still be believed.
_CLOCK_SKEW = timedelta(minutes=5)

DRUG_PRE_RESULT = frozenset({None, "scheduled", "pending"})

OrderState = Literal[
    "pending_submission",
    "ordered",
    "pending",
    "in_progress",
    "on_hold",
    "review",
    "completed",
    "cancelled",
    "unknown",
]

# Webhook ``status_id`` values, as AccuSource listed them.
_ORDER_STATUS_IDS: dict[int, OrderState] = {
    32: "pending_submission",
    50: "ordered",
    39: "in_progress",
    66: "on_hold",
    40: "review",
    5: "completed",
    33: "cancelled",
}

# Text forms: the webhook's ``status`` and the profile read's ``statusId``.
# Note the two spellings of cancelled — orders say ``cancelled``, profiles
# ``canceled``.
_ORDER_STATUS_TEXT: dict[str, OrderState] = {
    "pending submission": "pending_submission",
    "new": "ordered",
    "ordered": "ordered",
    "pending": "pending",
    "in progress": "in_progress",
    "in-progress": "in_progress",
    "on hold": "on_hold",
    "review": "review",
    "completed": "completed",
    "complete": "completed",
    "cancelled": "cancelled",
    "canceled": "cancelled",
}

FINAL_ORDER_STATES = frozenset({"completed", "cancelled"})

ORDER_STATE_LABELS: dict[str, str] = {
    "pending_submission": "Pending submission",
    "ordered": "Ordered",
    "pending": "Pending",
    "in_progress": "In progress",
    "on_hold": "On hold",
    "review": "In review",
    "completed": "Completed",
    "cancelled": "Cancelled",
    "unknown": "Unknown",
}

Milestone = Literal["registered", "collected", "at_lab", "mro_review"]

# The vendor's vocabulary is its own and unpublished, so its events are read
# for a milestone by keyword, most advanced first. A miss costs nothing: the
# event still shows verbatim in the timeline, and how the test *ended* is never
# read from here — only from the order statuses.
_MILESTONE_PATTERNS: tuple[tuple[Milestone, re.Pattern[str]], ...] = (
    ("mro_review", re.compile(r"\bmro\b|medical review", re.I)),
    ("at_lab", re.compile(r"\blab\b|laborator|accession", re.I)),
    (
        "registered",
        re.compile(r"collection site|schedul|regist|donor pass|authori[sz]", re.I),
    ),
    ("collected", re.compile(r"\bcollected\b|specimen|collection complete", re.I)),
)

TrackingStage = Literal[
    "ordered",
    "registered",
    "collected",
    "at_lab",
    "mro_review",
    "report_ready",
    "cancelled",
]

STEP_ORDER: tuple[TrackingStage, ...] = (
    "ordered",
    "registered",
    "collected",
    "at_lab",
    "mro_review",
    "report_ready",
)

STEP_LABELS: dict[str, str] = {
    "ordered": "Ordered",
    "registered": "Scheduled",
    "collected": "Collected",
    "at_lab": "At lab",
    "mro_review": "MRO review",
    "report_ready": "Report ready",
    "cancelled": "Cancelled",
}


# ── Reading AccuSource's values ──────────────────────────────────────────────


def normalize_order_state(status_id: Any, status_text: Any = None) -> OrderState:
    """One state for a webhook ``status_id``/``status`` or a profile ``statusId``."""
    for raw in (status_id, status_text):
        if raw is None or isinstance(raw, bool):
            continue
        if isinstance(raw, int):
            if raw in _ORDER_STATUS_IDS:
                return _ORDER_STATUS_IDS[raw]
            continue
        text = str(raw).strip().lower()
        if not text:
            continue
        if text.isdigit():
            if int(text) in _ORDER_STATUS_IDS:
                return _ORDER_STATUS_IDS[int(text)]
            continue
        if text in _ORDER_STATUS_TEXT:
            return _ORDER_STATUS_TEXT[text]
    return "unknown"


def vendor_milestone(*texts: Any) -> Milestone | None:
    """The collection milestone a vendor event's wording names, if any."""
    joined = " ".join(str(t) for t in texts if t)
    if not joined.strip():
        return None
    for milestone, pattern in _MILESTONE_PATTERNS:
        if pattern.search(joined):
            return milestone
    return None


def is_drug_order_update(payload: dict) -> bool:
    """A ``drug_order_updates`` delivery, which carries no ``type`` field."""
    return "reg_id" in payload or (
        "profileID" in payload and "profile_id" not in payload
    )


def webhook_profile_id(payload: dict) -> Any:
    return payload.get("profile_id", payload.get("profileID"))


def webhook_client_id(payload: dict) -> Any:
    return payload.get("client_id", payload.get("clientId"))


def drug_orders_from_profile(data: Any) -> list[dict] | None:
    """The drug orders in a ``GET /profile/{id}`` response.

    ``None`` when the response lists no orders at all (so nothing can be
    concluded). Orders are told apart by ``serviceTypeAlias``; a profile whose
    orders carry none is one we created drug-only, so every order is the drug
    screen.
    """
    orders = _find_orders(data)
    if orders is None:
        return None
    if any(str(o.get("serviceTypeAlias") or "").strip() for o in orders):
        return [
            o
            for o in orders
            if str(o.get("serviceTypeAlias") or "").strip().lower() == "drug"
        ]
    return orders


def _find_orders(node: Any, depth: int = 0) -> list[dict] | None:
    if depth > 6:
        return None
    if isinstance(node, dict):
        orders = node.get("orders")
        if isinstance(orders, list):
            return [o for o in orders if isinstance(o, dict)]
        for value in node.values():
            found = _find_orders(value, depth + 1)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _find_orders(item, depth + 1)
            if found is not None:
                return found
    return None


def parse_instant(value: Any) -> datetime | None:
    """An ISO-ish timestamp as an aware UTC datetime; naive is read as UTC."""
    if not value:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        try:
            dt = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


# ── The tracking block ───────────────────────────────────────────────────────


def tracking_block(notes: dict) -> dict:
    """A copy of the tracking block for the profile *notes* names now."""
    pid = str(notes.get("profile_id") or "")
    block = notes.get(TRACKING_KEY)
    if not isinstance(block, dict) or str(block.get("profile_id") or "") != pid:
        return {"profile_id": pid, "orders": {}, "events": []}
    return {
        **block,
        "orders": {k: dict(v) for k, v in (block.get("orders") or {}).items()},
        "events": list(block.get("events") or []),
    }


def _with_block(notes: dict, block: dict) -> dict:
    out = dict(notes)
    out[TRACKING_KEY] = block
    return out


def _append_event(block: dict, event: dict) -> None:
    """Add *event* unless the same one is already there (a redelivery)."""
    key = (event.get("kind"), event.get("title"), event.get("detail"), event.get("at"))
    for existing in block["events"]:
        if (
            existing.get("kind"),
            existing.get("title"),
            existing.get("detail"),
            existing.get("at"),
        ) == key:
            return
    block["events"].append(event)
    overflow = len(block["events"]) - MAX_EVENTS
    if overflow > 0:
        del block["events"][:overflow]


def _event(
    kind: str,
    title: str,
    *,
    at: datetime,
    detail: str = "",
    status: str = "",
    milestone: str | None = None,
) -> dict:
    event: dict[str, Any] = {
        "kind": kind,
        "title": title,
        "detail": detail,
        "status": status,
        "at": at.isoformat(),
    }
    if milestone:
        event["milestone"] = milestone
    return event


def record_order_status(
    notes: dict,
    *,
    order_id: Any,
    state: OrderState,
    status_text: str = "",
    at: datetime,
    source: str,
) -> tuple[dict, bool]:
    """Store one order's state. Returns the notes and whether it changed."""
    block = tracking_block(notes)
    key = str(order_id or "profile")
    previous = block["orders"].get(key, {}).get("state")
    if previous == state:
        return notes, False
    label = ORDER_STATE_LABELS.get(state, status_text or state)
    block["orders"][key] = {
        "state": state,
        "status": status_text or label,
        "at": at.isoformat(),
    }
    _append_event(
        block,
        _event(
            "order",
            f"Order {label.lower()}",
            at=at,
            status=state,
            detail="Read from AccuSource" if source == "check" else "",
        ),
    )
    return _with_block(notes, block), True


def record_live_orders(notes: dict, orders: list[dict], *, at: datetime) -> dict:
    """Make the drug orders read from AccuSource the ones we track.

    Replaces rather than merges: the profile read names exactly the drug
    orders, where webhook-learned entries can only add.
    """
    for order in orders:
        raw = str(order.get("statusId") or "").strip()
        notes, _ = record_order_status(
            notes,
            order_id=order.get("id"),
            state=normalize_order_state(raw),
            # "39" is an id, not something to show anyone.
            status_text="" if raw.isdigit() else raw,
            at=at,
            source="check",
        )
    block = tracking_block(notes)
    live_ids = {str(o.get("id") or "profile") for o in orders}
    block["orders"] = {k: v for k, v in block["orders"].items() if k in live_ids}
    block["checked_at"] = at.isoformat()
    return _with_block(notes, block)


def record_vendor_update(
    notes: dict, payload: dict, *, received_at: datetime
) -> tuple[dict, Milestone | None]:
    """Store a ``drug_order_updates`` event; returns its milestone, if any."""
    block = tracking_block(notes)
    short = str(payload.get("short") or "").strip()
    long_ = str(payload.get("long") or "").strip()
    code = str(payload.get("code") or "").strip()
    milestone = vendor_milestone(short, long_)
    # The vendor's own clock, unless it cannot be right: a time without a
    # zone is read as UTC, and a local wall clock read that way can land in
    # the future — which the card would show as "updated in 5 hours".
    at = parse_instant(payload.get("date"))
    if at is None or at > received_at + _CLOCK_SKEW:
        at = received_at
    _append_event(
        block,
        _event(
            "vendor",
            short or long_ or code or "Drug test update",
            at=at,
            detail=long_ if long_ and long_ != short else "",
            status=code,
            milestone=milestone,
        ),
    )
    vendor = dict(block.get("vendor") or {})
    for field_name in ("lab", "reg_id"):
        value = str(payload.get(field_name) or "").strip()
        if value:
            vendor[field_name] = value
    if vendor:
        block["vendor"] = vendor
    return _with_block(notes, block), milestone


def record_event(
    notes: dict, kind: str, title: str, *, at: datetime, detail: str = ""
) -> dict:
    block = tracking_block(notes)
    _append_event(block, _event(kind, title, at=at, detail=detail))
    return _with_block(notes, block)


def latest_order_state(block: dict) -> str | None:
    """The state of the order AccuSource reported on most recently."""
    epoch = datetime.min.replace(tzinfo=UTC)
    latest = max(
        block["orders"].values(),
        key=lambda o: parse_instant(o.get("at")) or epoch,
        default=None,
    )
    return latest.get("state") if latest else None


def drug_verdict(notes: dict) -> Literal["completed", "cancelled"] | None:
    """How the drug orders ended, once every one of them has."""
    states = [o.get("state") for o in tracking_block(notes)["orders"].values()]
    if not states or any(s not in FINAL_ORDER_STATES for s in states):
        return None
    return "completed" if "completed" in states else "cancelled"


def _set_outcome(notes: dict, outcome: str, *, at: datetime) -> dict:
    block = tracking_block(notes)
    block["outcome"] = outcome
    block["outcome_at"] = at.isoformat()
    return _with_block(notes, block)


# ── The card ─────────────────────────────────────────────────────────────────


def _status_value(driver: Driver) -> str | None:
    status = driver.drug_test_status
    return None if status is None else str(getattr(status, "value", status))


_STAGE_DETAIL: dict[str, str] = {
    "registered": "Scheduled with the collection site. Waiting for the candidate.",
    "collected": "Specimen collected. Waiting for the lab.",
    "at_lab": "At the lab. Waiting for the result.",
    "mro_review": "The Medical Review Officer is reviewing the result.",
    "report_ready": (
        "AccuSource sent the drug report. Review it and record the result."
    ),
    "cancelled": "AccuSource cancelled this drug order, so nothing was tested.",
}


def build_snapshot(driver: Driver) -> dict[str, Any]:
    """The tracking card for *driver*'s AccuSource drug order, from stored state.

    Reads nothing from AccuSource; the refresh route and the poller keep the
    stored state current.
    """
    notes = dict(driver.drug_test_notes or {})
    block = tracking_block(notes)
    status = _status_value(driver)
    outcome = block.get("outcome")
    epoch = datetime.min.replace(tzinfo=UTC)

    events = sorted(block["events"], key=lambda e: parse_instant(e.get("at")) or epoch)
    reached: dict[str, datetime | None] = {
        "ordered": parse_instant(notes.get("ordered_at"))
    }
    for event in events:
        milestone = event.get("milestone")
        if milestone and milestone not in reached:
            reached[milestone] = parse_instant(event.get("at"))

    stage: TrackingStage
    if outcome == "cancelled":
        stage = "cancelled"
    elif status in ("results_ready", "passed", "failed") or outcome == "completed":
        stage = "report_ready"
        reached.setdefault(
            "report_ready",
            parse_instant(notes.get("completed_at"))
            or parse_instant(block.get("outcome_at")),
        )
    else:
        stage = max(
            (key for key in reached if key in STEP_ORDER),
            key=STEP_ORDER.index,
            default="ordered",
        )

    order_state = latest_order_state(block)

    if stage == "ordered":
        automatic = notes.get("drug_screen_automatic_scheduling", True)
        detail = (
            "Ordered. Waiting for AccuSource to schedule the collection."
            if automatic
            else "Ordered. Waiting for a collection site to be chosen."
        )
    else:
        detail = _STAGE_DETAIL.get(stage, "")
    if stage not in ("report_ready", "cancelled"):
        if order_state == "on_hold":
            detail = "AccuSource has put this order on hold."
        elif order_state == "review":
            detail = "AccuSource is reviewing this order."

    steps: list[dict[str, Any]] = []
    if stage != "cancelled":
        current = STEP_ORDER.index(stage)
        for index, key in enumerate(STEP_ORDER):
            if index < current or (key == "report_ready" and stage == "report_ready"):
                state = "done"
            elif index == current:
                state = "current"
            else:
                state = "upcoming"
            steps.append(
                {
                    "key": key,
                    "label": STEP_LABELS[key],
                    "state": state,
                    "at": reached.get(key) if state != "upcoming" else None,
                }
            )

    timeline = [
        {
            "at": parse_instant(e.get("at")),
            "source": e.get("kind") or "order",
            "status": e.get("status") or "",
            "title": e.get("title") or "",
            "detail": e.get("detail") or "",
        }
        for e in reversed(events)
    ]
    if reached.get("ordered"):
        timeline.append(
            {
                "at": reached["ordered"],
                "source": "order",
                "status": "ordered",
                "title": "Drug test ordered",
                "detail": str(notes.get("ordered_by") or ""),
            }
        )

    vendor = block.get("vendor") or {}
    return {
        "success": True,
        "message": "",
        "profile_id": str(notes.get("profile_id") or "") or None,
        "stage": stage,
        "stage_label": STEP_LABELS[stage],
        "stage_detail": detail,
        "order_state": order_state,
        "order_status": ORDER_STATE_LABELS.get(order_state) if order_state else None,
        "outcome": outcome,
        "checked_at": parse_instant(block.get("checked_at")),
        "updated_at": parse_instant(events[-1].get("at")) if events else None,
        "lab": vendor.get("lab") or "",
        "registration_id": vendor.get("reg_id") or "",
        "steps": steps,
        "timeline": timeline,
    }


# ── Moving the record ────────────────────────────────────────────────────────


async def mark_drug_results_ready(
    driver: Driver, notes: dict, pid: str, report_url: str | None
) -> dict:
    notes["profile_id"] = pid
    notes["provider"] = "accusource"
    if report_url:
        notes["drug_report_url"] = str(report_url)
    notes["completed_at"] = datetime.now(UTC).isoformat()
    if driver.drug_test_status in DRUG_PRE_RESULT:
        driver.drug_test_status = "results_ready"
    driver.drug_test_notes = notes
    return notes


async def attach_drug_pdf(
    db,
    driver: Driver,
    client,
    notes: dict,
    pid: str,
    report_url: str | None,
    *,
    pdf_bytes: bytes | None = None,
) -> dict:
    from fleetmule_core.services.screening_report_service import (
        attach_screening_report,
    )

    if notes.get("drug_report_document_id"):
        return notes

    if not pdf_bytes and report_url:
        pdf_bytes = await client.download_report_url(str(report_url))
    if not pdf_bytes:
        pdf_bytes = await client.get_drug_report_pdf(pid)
    if not pdf_bytes:
        return notes

    try:
        _, doc_id = await attach_screening_report(
            db,
            driver,
            pdf_bytes,
            document_type="Pre-employment drug test results",
            filename=f"DrugTest_{driver.last_name}_{pid}.pdf",
            uploaded_by_id=None,
        )
        notes["drug_report_document_id"] = doc_id
        driver.drug_test_notes = notes
        await driver.save(db)
    except Exception as exc:
        logger.error(
            "accusource_drug_pdf_attach_failed",
            driver_id=driver.id,
            error=str(exc),
        )
    return notes


async def notify_drug_results_ready(db, driver: Driver) -> None:
    """Report available ≠ passed. Notify ops to review PDF / record verdict."""
    try:
        from fleetmule_core.services.notification_service import (
            notify_screening_complete,
        )

        await notify_screening_complete(
            client_id=driver.client_id,
            candidate_id=driver.id,
            candidate_name=f"{driver.first_name} {driver.last_name}",
            screening_type="Drug Test",
            passed=False,
            db=db,
            ai_summary="Drug report ready — review PDF and record pass/fail.",
        )
        # The fan-out flushes and leaves the commit to its caller; nothing
        # commits after this on the webhook's session, which closes next.
        await db.commit()
    except Exception:
        logger.warning(
            "accusource_drug_notify_failed",
            driver_id=driver.id,
            exc_info=True,
        )


async def notify_drug_cancelled(db, driver: Driver, pid: str) -> None:
    """Tell the carrier once that AccuSource cancelled the order."""
    try:
        from fleetmule_core.models.notification import NotificationPriority
        from fleetmule_core.models.notification_preferences import (
            NotificationEventType,
        )
        from fleetmule_core.services.notification_service import (
            notify_client_users_rbac,
        )

        name = f"{driver.first_name} {driver.last_name}".strip()
        await notify_client_users_rbac(
            client_id=driver.client_id,
            # The bucket the drug results notice already lands in.
            event_type=NotificationEventType.background_check_completed,
            title="Drug Test Cancelled",
            message=(
                f"AccuSource cancelled {name}'s drug test, so nothing was "
                "tested. Reset the drug test and order a new one."
            ),
            db=db,
            priority=NotificationPriority.high,
            action_url=f"/carriers/{driver.client_id}/hiring/candidates/{driver.id}",
            entity_type="driver",
            entity_id=driver.id,
            entity_name=name,
            dedup_key=f"accusource_drug_cancelled:{driver.client_id}:{driver.id}:{pid}",
            event_payload={
                "screening_type": "drug test",
                "provider": "accusource",
                "cancelled": True,
            },
        )
        await db.commit()
    except Exception:
        logger.warning(
            "accusource_drug_cancel_notify_failed",
            driver_id=driver.id,
            exc_info=True,
        )


async def _record_cancel_activity(db, driver: Driver, pid: str) -> None:
    from fleetmule_core.models.candidate import CandidateActivity

    try:
        await CandidateActivity(
            driver_id=driver.id,
            type="drug_test_cancelled",
            description=(
                "AccuSource cancelled the drug order; nothing was tested. "
                "Reset the drug test to order a new one."
            ),
            metadata_={"provider": "accusource", "profile_id": pid},
        ).save(db)
    except Exception:
        logger.warning(
            "accusource_drug_cancel_activity_failed",
            driver_id=driver.id,
            exc_info=True,
        )


@dataclass
class LiveOrders:
    """What a profile read returned: the drug orders, or why there are none."""

    orders: list[dict] | None
    error: str | None = None


async def fetch_drug_orders(client, profile_id: str) -> LiveOrders:
    """Read the profile's drug orders from AccuSource. Never raises."""
    try:
        data = await client.get_profile(profile_id)
    except Exception as exc:
        logger.warning(
            "accusource_drug_profile_read_failed",
            profile_id=profile_id,
            error=str(exc),
        )
        return LiveOrders(orders=None, error="AccuSource could not be reached.")
    orders = drug_orders_from_profile(data)
    if orders is None:
        return LiveOrders(orders=None, error="AccuSource listed no orders.")
    return LiveOrders(orders=orders)


@dataclass
class ReconcileResult:
    verdict: str | None
    advanced: Literal["results_ready", "cancelled"] | None = None


async def reconcile(
    db,
    driver: Driver,
    client,
    *,
    source: str,
    live: LiveOrders | None = None,
    report_url: str | None = None,
) -> ReconcileResult:
    """Fold what AccuSource said into the record, and move it if it is done.

    *source* is what prompted this: ``drug_report_ready`` is AccuSource saying
    every drug order is finished, so it advances even when the orders cannot
    be read — the report it sends lists each order's status, which is what the
    recruiter reviews. Any other source (the poller, the refresh route,
    ``final_report_ready``, an order cancelled) advances only on a verdict
    from the orders themselves, and only to ``results_ready`` once the drug
    report can actually be fetched, so the card never says "report ready" over
    a report that does not exist yet.

    Idempotent: a second call with the same facts changes nothing and notifies
    nobody.
    """
    now = datetime.now(UTC)
    notes = dict(driver.drug_test_notes or {})
    pid = str(notes.get("profile_id") or "")
    # A read listing no drug orders tells us nothing: AccuSource can hide a
    # cancelled order from the client, and taking the empty list as the truth
    # would erase a cancellation a webhook already reported.
    if live is not None and live.orders:
        notes = record_live_orders(notes, live.orders, at=now)

    verdict = drug_verdict(notes)
    block = tracking_block(notes)
    pre_result = driver.drug_test_status in DRUG_PRE_RESULT
    # ``accusource_status`` is the line the results banner shows, last
    # written by whichever webhook came in; say what the orders say now.
    latest = verdict or latest_order_state(block)
    if latest and latest != "unknown":
        notes["accusource_status"] = ORDER_STATE_LABELS[latest]

    if verdict == "cancelled":
        if pre_result and block.get("outcome") != "cancelled":
            notes = _set_outcome(notes, "cancelled", at=now)
            notes = record_event(notes, "outcome", "Drug order cancelled", at=now)
            driver.drug_test_notes = notes
            await driver.save(db)
            await _record_cancel_activity(db, driver, pid)
            await notify_drug_cancelled(db, driver, pid)
            logger.info(
                "accusource_drug_cancelled",
                driver_id=driver.id,
                profile_id=pid,
                source=source,
            )
            return ReconcileResult(verdict=verdict, advanced="cancelled")
        driver.drug_test_notes = notes
        await driver.save(db)
        return ReconcileResult(verdict=verdict)

    report_said_done = source == "drug_report_ready"
    if verdict == "completed" or report_said_done:
        if not pre_result:
            # Already has its report (or a recorded verdict): keep the newest
            # report link and attach a PDF that is still missing, but do not
            # announce the same result twice.
            if report_url:
                notes["drug_report_url"] = str(report_url)
            driver.drug_test_notes = notes
            await driver.save(db)
            if report_said_done and client is not None:
                await attach_drug_pdf(db, driver, client, notes, pid, report_url)
            return ReconcileResult(verdict=verdict)

        pdf_bytes: bytes | None = None
        if not report_said_done and client is not None:
            pdf_bytes = await client.get_drug_report_pdf(pid)
        if not report_said_done and not pdf_bytes:
            driver.drug_test_notes = notes
            await driver.save(db)
            logger.info(
                "accusource_drug_completed_report_pending",
                driver_id=driver.id,
                profile_id=pid,
                source=source,
            )
            return ReconcileResult(verdict=verdict)

        if verdict == "completed":
            notes = _set_outcome(notes, "completed", at=now)
        notes = record_event(notes, "report", "Drug report ready", at=now)
        notes = await mark_drug_results_ready(driver, notes, pid, report_url)
        await driver.save(db)
        if client is not None:
            notes = await attach_drug_pdf(
                db, driver, client, notes, pid, report_url, pdf_bytes=pdf_bytes
            )
        await notify_drug_results_ready(db, driver)
        logger.info(
            "accusource_drug_results_ready",
            driver_id=driver.id,
            profile_id=pid,
            source=source,
            verdict=verdict,
        )
        return ReconcileResult(verdict=verdict, advanced="results_ready")

    driver.drug_test_notes = notes
    await driver.save(db)
    return ReconcileResult(verdict=verdict)


# ── MVR orders ───────────────────────────────────────────────────────────────
#
# An MVR profile ends the same way: AccuSource completes the profile, and sends
# ``final_report_ready``, once its orders are Completed *or Cancelled*. The
# MVR path reads the orders before treating that report as a result, because
# the AI review would otherwise grade an empty report — and could clear it.

# Service aliases AccuSource confirmed for the orders that are not the MVR.
_NOT_MVR_ALIASES = frozenset({"drug", "clin", "medi"})

#: An MVR order's state, as the ``mvr_status`` it means. Anything not finished
#: is still pending.
MVR_STATUS_FOR_ORDER_STATE: dict[str, str] = {
    "completed": "report_ready",
    "cancelled": "cancelled",
}


def mvr_orders_from_profile(data: Any) -> list[dict] | None:
    """The MVR orders in a ``GET /profile/{id}`` response (``None``: no orders)."""
    orders = _find_orders(data)
    if orders is None:
        return None
    return [
        o
        for o in orders
        if str(o.get("serviceTypeAlias") or "").strip().lower() not in _NOT_MVR_ALIASES
    ]


def orders_verdict(orders: list[dict]) -> Literal["completed", "cancelled"] | None:
    """How a set of orders ended, once every one of them has."""
    states = [normalize_order_state(o.get("statusId")) for o in orders]
    if not states or any(s not in FINAL_ORDER_STATES for s in states):
        return None
    return "completed" if "completed" in states else "cancelled"


async def fetch_mvr_verdict(client, profile_id: str) -> str | None:
    """Read how the profile's MVR orders ended. ``None`` when unknown; never raises."""
    try:
        data = await client.get_profile(profile_id)
    except Exception as exc:
        logger.warning(
            "accusource_mvr_profile_read_failed",
            profile_id=profile_id,
            error=str(exc),
        )
        return None
    orders = mvr_orders_from_profile(data)
    return orders_verdict(orders) if orders else None


async def notify_mvr_cancelled(db, driver: Driver, pid: str) -> None:
    """Tell the carrier once that AccuSource cancelled the MVR."""
    try:
        from fleetmule_core.models.notification import NotificationPriority
        from fleetmule_core.models.notification_preferences import (
            NotificationEventType,
        )
        from fleetmule_core.services.notification_service import (
            notify_client_users_rbac,
        )

        name = f"{driver.first_name} {driver.last_name}".strip()
        await notify_client_users_rbac(
            client_id=driver.client_id,
            event_type=NotificationEventType.mvr_completed,
            title="MVR Cancelled",
            message=(
                f"AccuSource cancelled {name}'s MVR, so there is no driving "
                "record to review. Order a new MVR."
            ),
            db=db,
            priority=NotificationPriority.high,
            action_url=f"/carriers/{driver.client_id}/hiring/candidates/{driver.id}",
            entity_type="driver",
            entity_id=driver.id,
            entity_name=name,
            dedup_key=f"accusource_mvr_cancelled:{driver.client_id}:{driver.id}:{pid}",
            event_payload={
                "screening_type": "mvr",
                "provider": "accusource",
                "cancelled": True,
            },
        )
        # The fan-out flushes and leaves the commit to its caller.
        await db.commit()
    except Exception:
        logger.warning(
            "accusource_mvr_cancel_notify_failed",
            driver_id=driver.id,
            exc_info=True,
        )


#: MVR statuses a cancellation may still replace: nothing adjudicated yet.
_MVR_CANCELLABLE = frozenset({None, "pending", "report_ready"})


async def mark_mvr_cancelled(db, driver: Driver, pid: str) -> bool:
    """Record that AccuSource cancelled the MVR. ``False`` when already settled."""
    from fleetmule_core.models.candidate import CandidateActivity

    if driver.mvr_status not in _MVR_CANCELLABLE:
        return False
    driver.mvr_status = "cancelled"
    driver.mvr_result = None
    driver.mvr_completed_at = datetime.now(UTC)
    await driver.save(db)
    try:
        await CandidateActivity(
            driver_id=driver.id,
            type="mvr_check_cancelled",
            description=(
                "AccuSource cancelled the MVR order; there is no driving "
                "record to review. Order a new MVR."
            ),
            metadata_={"provider": "accusource", "profile_id": pid},
        ).save(db)
    except Exception:
        logger.warning(
            "accusource_mvr_cancel_activity_failed",
            driver_id=driver.id,
            exc_info=True,
        )
    await notify_mvr_cancelled(db, driver, pid)
    logger.info("accusource_mvr_cancelled", driver_id=driver.id, profile_id=pid)
    return True
