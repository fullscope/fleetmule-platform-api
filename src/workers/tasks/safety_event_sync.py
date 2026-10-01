"""Celery task: sync safety events for a single carrier integration.

Fetches safety events from the Samsara API and upserts them into the database.
Retries up to 3 times with a 60-second delay on failure.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)

# Map of known Samsara behavior labels to human-readable names.
# Unknown labels fall back to camelCase → Title Case conversion.
_BEHAVIOR_LABELS: dict[str, str] = {
    "harshBraking": "Harsh Braking",
    "harshAcceleration": "Harsh Acceleration",
    "harshTurn": "Harsh Turn",
    "mobileUsage": "Mobile Phone Usage",
    "crash": "Crash",
    "nearCollision": "Near Collision",
    "forwardCollisionWarning": "Forward Collision Warning",
    "noSeatbelt": "No Seatbelt",
    "ranRedLight": "Ran Red Light",
    "ranStopSign": "Ran Stop Sign",
    "speeding": "Speeding",
    "drowsy": "Drowsy Driving",
    "distractedDriving": "Distracted Driving",
    "followingTooClosely": "Following Too Closely",
    "rollingStop": "Rolling Stop",
    "laneChange": "Unsafe Lane Change",
    "obstructedCamera": "Obstructed Camera",
    "driverNotIdentified": "Driver Not Identified",
}

_PACIFIC = ZoneInfo("America/Los_Angeles")


def _format_behavior_labels(raw_labels: list[str] | None) -> str:
    """Convert Samsara camelCase behavior labels to human-readable format."""
    if not raw_labels:
        return "Unknown"
    formatted = []
    for label in raw_labels:
        if label in _BEHAVIOR_LABELS:
            formatted.append(_BEHAVIOR_LABELS[label])
        else:
            # Fallback: convert camelCase to Title Case
            import re

            words = re.sub(r"([A-Z])", r" \1", label).strip()
            formatted.append(words.title())
    return ", ".join(formatted)


def _format_event_time(event_time: datetime | None) -> str:
    """Format event time in US/Pacific timezone."""
    if not event_time:
        return ""
    pacific_time = event_time.astimezone(_PACIFIC)
    # Always show "PT" (Pacific Time) to avoid PST/PDT confusion
    return pacific_time.strftime("%b %d %I:%M %p") + " PT"


@app.task(
    name="src.workers.tasks.safety_event_sync.sync_safety_events_for_integration",
    bind=True,
    max_retries=3,
    default_retry_delay=60,
)
def sync_safety_events_for_integration(self, integration_id: int) -> dict:
    """Sync safety events for a single carrier integration."""
    try:
        return run_async(_sync(integration_id))
    except Exception as exc:
        logger.error(
            "safety_event_sync_task_failed",
            integration_id=integration_id,
            error=str(exc),
            exc_info=True,
        )
        try:
            self.retry(exc=exc)
        except self.MaxRetriesExceededError:
            raise


async def _sync(integration_id: int) -> dict:
    """Load integration and run safety event sync."""
    from fleetmule_core.db.encryption import EncryptionError, get_encryption_service
    from fleetmule_core.integrations.samsara.samsara_service import get_samsara_service
    from fleetmule_core.models.carrier_integration import (
        CarrierIntegration,
        TelematicsProvider,
    )
    from fleetmule_core.services import safety_event_service

    from src.workers.tasks._integration_health import (
        mark_integration_credentials_unreadable,
    )

    async with get_async_db() as db:
        integration = await CarrierIntegration.find(db, integration_id)
        if integration is None:
            logger.warning(
                "safety_event_sync_integration_not_found",
                integration_id=integration_id,
            )
            return {"fetched": 0, "created": 0, "updated": 0}

        if integration.provider != TelematicsProvider.samsara:
            logger.warning(
                "safety_event_sync_wrong_provider",
                integration_id=integration_id,
                provider=str(integration.provider),
            )
            return {"fetched": 0, "created": 0, "updated": 0}

        samsara_svc = get_samsara_service()
        encryption_svc = get_encryption_service()

        try:
            result = await safety_event_service.sync_safety_events(
                db,
                integration,
                samsara_svc,
                encryption_svc,
            )
        except EncryptionError:
            # Not transient — retrying can never decrypt a corrupted/
            # wrong-key token. Flip status so the poller stops re-dispatching
            # this integration and stop here (maintenance below would fail
            # on the same decrypt).
            await mark_integration_credentials_unreadable(db, integration)
            return {"fetched": 0, "created": 0, "updated": 0, "disabled": True}

        # --- Dispatch notifications for newly created events ---
        new_events = result.get("new_events", [])
        if new_events:
            try:
                await _dispatch_safety_notifications(
                    db,
                    integration.client_id,
                    new_events,
                    integration.id,
                )
                # notify_client_users_rbac only flushes in-app rows; commit so
                # they survive even if maintenance below fails before its own
                # commits (email/telegram already enqueued separately).
                await db.commit()
            except Exception:
                logger.exception(
                    "safety_notification_dispatch_failed",
                    integration_id=integration_id,
                    new_event_count=len(new_events),
                )
                await db.rollback()
        # --- END notification dispatch ---

        await run_samsara_maintenance(db, integration, samsara_svc, encryption_svc)

        logger.info(
            "safety_event_sync_task_complete",
            integration_id=integration_id,
            fetched=result["fetched"],
            created=result["created"],
            updated=result["updated"],
        )
        return {
            "fetched": result["fetched"],
            "created": result["created"],
            "updated": result["updated"],
        }


async def run_samsara_maintenance(
    db,
    integration,
    samsara_svc,
    encryption_svc,
) -> None:
    """Driver auto-match + Samsara safety-score sync + composite recompute.

    Extracted so both the polling path (``_sync``, above) and the
    webhook-only maintenance schedule (``samsara_maintenance_sync.py``) run
    the exact same logic. Samsara has no webhook for driver-roster changes
    or safety-score updates, so these three steps always run on a periodic
    schedule regardless of whether safety events themselves arrive via
    webhook or polling — see ``samsara_maintenance_sync.py`` for the
    schedule that covers webhook-registered integrations.

    Best-effort throughout: a failure in any one step is logged and must
    never abort the caller's safety-event sync/webhook-processing result.
    The one exception is ``EncryptionError`` — a corrupted/wrong-key stored
    token can never succeed on retry, so that immediately flips the
    integration to ``error`` and skips the remaining steps (they would fail
    on the exact same decrypt).
    """
    from fleetmule_core.db.encryption import EncryptionError
    from fleetmule_core.services import safety_event_service

    from src.workers.tasks._integration_health import (
        mark_integration_credentials_unreadable,
    )

    integration_id = integration.id

    # --- Auto-match Samsara drivers to FleetMule drivers ---
    # Must run BEFORE score sync: score sync needs TelematicsDriverMapping
    # entries to know which Samsara driver ID maps to which FleetMule driver.
    try:
        match_result = await safety_event_service.auto_match_drivers(
            db,
            integration,
            samsara_svc,
            encryption_svc,
        )
        await db.commit()
        if match_result.get("matched", 0) > 0:
            logger.info(
                "safety_driver_auto_match_complete",
                integration_id=integration_id,
                matched=match_result.get("matched", 0),
                unmatched=match_result.get("unmatched", 0),
            )
    except EncryptionError:
        await mark_integration_credentials_unreadable(db, integration)
        return
    except Exception:
        logger.exception(
            "safety_driver_auto_match_failed",
            integration_id=integration_id,
        )
    # --- END auto-match ---

    # --- Sync driver safety scores from Samsara ---
    score_result: dict = {}
    try:
        score_result = await safety_event_service.sync_driver_safety_scores(
            db,
            integration,
            samsara_svc,
            encryption_svc,
        )
        # sync_driver_safety_scores uses flush() so caller owns the commit
        await db.commit()
        logger.info(
            "safety_score_sync_complete",
            integration_id=integration_id,
            scores_updated=score_result.get("updated", 0),
            scores_failed=score_result.get("failed", 0),
        )
    except EncryptionError:
        await mark_integration_credentials_unreadable(db, integration)
        return
    except Exception:
        logger.exception(
            "safety_score_sync_failed",
            integration_id=integration_id,
        )
    # --- END safety score sync ---

    # --- Opportunistic composite score recompute after Samsara sync ---
    # When any Samsara scores were updated, enqueue per-driver recompute so the
    # composite overall_driver_score stays fresh.  Best-effort — failures must
    # never surface or affect the caller's result.
    if score_result.get("updated", 0) > 0:
        try:
            from fleetmule_core.models.telematics_driver_mapping import (
                TelematicsDriverMapping,
            )
            from sqlmodel import select as _select

            from src.workers.tasks.driver_scoring_sync import recompute_driver_score

            async with get_async_db() as _db:
                _mappings = await _db.exec(
                    _select(TelematicsDriverMapping.driver_id).where(
                        TelematicsDriverMapping.integration_id == integration_id
                    )
                )
                mapped_driver_ids = list(_mappings.all())

            for _driver_id in mapped_driver_ids:
                recompute_driver_score.delay(_driver_id)

            logger.info(
                "composite_score_recompute_dispatched_after_samsara",
                integration_id=integration_id,
                driver_count=len(mapped_driver_ids),
            )
        except Exception:
            logger.warning(
                "composite_score_recompute_dispatch_failed",
                integration_id=integration_id,
                exc_info=True,
            )
    # --- END opportunistic recompute ---


async def _dispatch_safety_notifications(
    db,
    client_id: int,
    new_events: list,
    integration_id: int,
) -> None:
    """Send summary notification + enqueue video delivery for new safety events."""
    from fleetmule_core.models.driver import Driver
    from fleetmule_core.models.driver_application import DriverApplication
    from fleetmule_core.models.notification import NotificationPriority
    from fleetmule_core.models.notification_preferences import NotificationEventType
    from fleetmule_core.models.safety_event import SafetyEventState
    from fleetmule_core.services.notification_service import notify_client_users_rbac
    from sqlmodel import select

    # Only notify for actionable events (not auto-dismissed / archived).
    actionable_states = {
        SafetyEventState.needs_review,
        SafetyEventState.needs_coaching,
        SafetyEventState.manual_review,
    }
    actionable = [e for e in new_events if e.event_state in actionable_states]
    if not actionable:
        logger.debug(
            "safety_notification_skip_no_actionable",
            client_id=client_id,
            total_new=len(new_events),
        )
        return

    MAX_IN_SUMMARY = 10
    display = actionable[:MAX_IN_SUMMARY]
    total = len(actionable)

    # Batch-load drivers for all events
    driver_ids = {evt.driver_id for evt in actionable if evt.driver_id}
    drivers_by_id: dict[int, Driver] = {}
    if driver_ids:
        result = await db.exec(select(Driver).where(Driver.id.in_(list(driver_ids))))
        drivers_by_id = {d.id: d for d in result.all()}

    # Batch-load driver applications for emergency contact info
    apps_by_driver: dict[int, DriverApplication] = {}
    if driver_ids:
        result = await db.exec(
            select(DriverApplication).where(
                DriverApplication.driver_id.in_(list(driver_ids))
            )
        )
        apps_by_driver = {a.driver_id: a for a in result.all()}

    lines = []
    for evt in display:
        labels = _format_behavior_labels(evt.behavior_labels)
        vehicle = evt.asset_name or "Unknown vehicle"
        time_str = _format_event_time(evt.event_time)

        event_id = f"#{evt.id}" if evt.id else ""
        line = f"⚠️ *{labels}* {event_id} | {vehicle} | \U0001f552 {time_str}"

        # Driver info
        driver = drivers_by_id.get(evt.driver_id) if evt.driver_id else None
        driver_app = apps_by_driver.get(evt.driver_id) if evt.driver_id else None

        if driver:
            # Normalize whitespace in names (some have double spaces)
            name = " ".join(f"{driver.first_name} {driver.last_name}".split())
            status = (
                driver.lifecycle_stage.value.replace("_", " ").title()
                if driver.lifecycle_stage
                else "Unknown"
            )
            line += f"\n\U0001f464 {name} | _{status}_"

            contact_parts = []
            if driver.phone:
                contact_parts.append(f"\U0001f4de {driver.phone}")
            if driver.email:
                contact_parts.append(f"✉️ {driver.email}")
            if contact_parts:
                line += f"\n{' | '.join(contact_parts)}"

            # Emergency contact from DriverApplication
            if driver_app and driver_app.emergency_contact_info:
                ec = driver_app.emergency_contact_info
                # Clean up raw multiline data into a single line
                ec = " ".join(ec.replace("\r", "").split("\n")).strip()
                ec = ", ".join(part.strip() for part in ec.split(",") if part.strip())
                rel = driver_app.emergency_contact_relationship
                if rel:
                    # Clean up relationship too
                    rel = " ".join(rel.strip().split())
                    ec += f" ({rel})"
                line += f"\n\U0001f198 Emergency: {ec}"

        lines.append(line)

    if total > MAX_IN_SUMMARY:
        lines.append(f"_... and {total - MAX_IN_SUMMARY} more_")

    message = "\n\n".join(lines)
    title = f"\U0001f6a8 {total} New Safety Event{'s' if total != 1 else ''} Detected"

    severe_labels = {
        "crash",
        "mobileUsage",
        "nearCollision",
        "forwardCollisionWarning",
        "noSeatbelt",
        "ranRedLight",
        "drowsy",
    }
    has_severe = any(
        severe_labels & set(evt.behavior_labels or []) for evt in actionable
    )
    priority = NotificationPriority.high if has_severe else NotificationPriority.normal

    action_url = f"/carriers/{client_id}/integrations"

    await notify_client_users_rbac(
        client_id=client_id,
        event_type=NotificationEventType.safety_event_created,
        title=title,
        message=message,
        db=db,
        priority=priority,
        action_url=action_url,
        entity_type="safety_event",
        entity_id=actionable[0].id if total == 1 else None,
        entity_name=f"{total} safety events",
    )

    # Enqueue video delivery for events with media_urls (cap at 5). Dispatch
    # one Celery task per event (instead of one task handling up to 5
    # events) so a single task's soft time limit only ever has to cover one
    # event's downloads/uploads — see safety_event_video_dispatch.py for the
    # corresponding per-event worker logic. A dispatch failure for one event
    # must not prevent dispatching the others.
    events_with_video = [evt for evt in actionable if evt.media_urls]
    if events_with_video:
        MAX_VIDEO_EVENTS = 5
        video_event_ids = [evt.id for evt in events_with_video[:MAX_VIDEO_EVENTS]]
        try:
            import celery as _celery_mod

            celery_app = _celery_mod.current_app
        except Exception:
            logger.exception(
                "safety_video_task_dispatch_failed",
                client_id=client_id,
                event_ids=video_event_ids,
            )
        else:
            for video_event_id in video_event_ids:
                try:
                    celery_app.send_task(
                        "notifications.send_safety_event_videos",
                        args=[client_id, [video_event_id], integration_id],
                    )
                except Exception:
                    logger.exception(
                        "safety_video_task_dispatch_failed",
                        client_id=client_id,
                        event_ids=[video_event_id],
                    )

    logger.info(
        "safety_notifications_dispatched",
        client_id=client_id,
        actionable_count=total,
        video_events=len(events_with_video),
    )
