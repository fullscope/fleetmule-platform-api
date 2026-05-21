"""Celery task: deliver safety event video footage via email and Telegram.

Downloads video from Samsara's temporary signed URLs, sends to eligible
users, and discards the bytes.  No permanent video storage.

Separate from notification_dispatch.py because video downloads are slow
(5-50 MB, network-bound) and need a higher time limit.
"""

from __future__ import annotations

import html as html_lib

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)

MAX_EMAIL_ATTACHMENT_BYTES = 25 * 1024 * 1024  # 25 MB (Resend limit)
MAX_TELEGRAM_VIDEO_BYTES = 50 * 1024 * 1024  # 50 MB


@app.task(
    name="notifications.send_safety_event_videos",
    autoretry_for=(Exception,),
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
    retry_backoff=True,
    retry_backoff_max=600,
    retry_jitter=True,
    max_retries=2,
    time_limit=300,
    soft_time_limit=240,
)
def send_safety_event_videos(
    client_id: int,
    safety_event_ids: list[int],
    integration_id: int,
) -> None:
    """Download safety event videos and deliver via email/Telegram."""
    run_async(_send_safety_event_videos(client_id, safety_event_ids, integration_id))


async def _send_safety_event_videos(
    client_id: int,
    safety_event_ids: list[int],
    integration_id: int,
) -> None:
    from fleetmule_core.models.carrier_role import CarrierRole
    from fleetmule_core.models.notification_preferences import (
        EVENT_CATALOG,
        NotificationChannel,
        NotificationEventType,
    )
    from fleetmule_core.models.safety_event import SafetyEvent
    from fleetmule_core.models.user import User
    from fleetmule_core.models.user_carrier_role import UserCarrierRole
    from fleetmule_core.services.notification_preferences_service import (
        should_notify_user,
        user_has_role_for_event,
    )
    from sqlmodel import select

    from src.settings import settings

    event_type = NotificationEventType.safety_event_created
    config = EVENT_CATALOG.get(event_type)
    relevant_roles = config.relevant_roles if config else None

    async with get_async_db() as db:
        # Load safety events
        events: list[SafetyEvent] = []
        for eid in safety_event_ids:
            evt = await db.get(SafetyEvent, eid)
            if evt and evt.client_id == client_id:
                events.append(evt)

        if not events:
            logger.warning(
                "safety_video_dispatch_no_events",
                event_ids=safety_event_ids,
            )
            return

        # Resolve eligible users (same RBAC logic as notify_client_users_rbac)
        stmt = (
            select(UserCarrierRole.user_id)
            .join(CarrierRole, CarrierRole.id == UserCarrierRole.carrier_role_id)
            .where(UserCarrierRole.carrier_id == client_id)
        )
        if relevant_roles:
            stmt = stmt.where(CarrierRole.name.in_(relevant_roles))

        result = await db.exec(stmt)
        candidate_user_ids = set(result.all())

        if not candidate_user_ids:
            logger.debug(
                "safety_video_dispatch_no_eligible_users",
                client_id=client_id,
            )
            return

        # Load users in batch
        user_result = await db.exec(
            select(User).where(
                User.id.in_(list(candidate_user_ids)),
                User.is_active.is_(True),
            )
        )
        users = list(user_result.all())

        if not users:
            return

        # Process each event
        for evt in events:
            if not evt.media_urls:
                continue

            video_files = await _download_event_videos(evt, integration_id, db)
            if not video_files:
                logger.warning(
                    "safety_video_no_downloads",
                    event_id=evt.id,
                    media_urls_count=len(evt.media_urls),
                )
                continue

            labels = ", ".join(evt.behavior_labels or ["safety event"])
            vehicle = evt.asset_name or "Unknown vehicle"
            time_str = (
                evt.event_time.strftime("%b %d %I:%M %p UTC") if evt.event_time else ""
            )

            # Deliver to each eligible user
            for user in users:
                # Re-check RBAC role at delivery time (role may have been
                # revoked between enqueue and delivery).
                if not await user_has_role_for_event(
                    db, user.id, client_id, event_type
                ):
                    logger.debug(
                        "safety_video_skip_role_revoked",
                        user_id=user.id,
                        event_type=event_type.value,
                        client_id=client_id,
                    )
                    continue

                # Email with video attachment
                if user.email:
                    wants_email = await should_notify_user(
                        db, user.id, event_type, NotificationChannel.email
                    )
                    if wants_email:
                        await _send_email_with_video(
                            user,
                            evt,
                            video_files,
                            labels,
                            vehicle,
                            time_str,
                            client_id,
                            settings.FRONTEND_BASE_URL,
                        )

                # Telegram with video file
                if user.telegram_chat_id:
                    wants_telegram = await should_notify_user(
                        db, user.id, event_type, NotificationChannel.telegram
                    )
                    if wants_telegram:
                        bot_token = settings.TELEGRAM_BOT_TOKEN.get_secret_value()
                        if bot_token:
                            caption = f"*{labels}*\n{vehicle} | {time_str}"
                            await _send_telegram_with_video(
                                user, video_files, caption, bot_token
                            )

            # Explicitly discard video bytes
            del video_files

    logger.info(
        "safety_video_dispatch_complete",
        client_id=client_id,
        event_count=len(events),
    )


async def _download_event_videos(
    evt,
    integration_id: int,
    db,
) -> list[tuple[str, bytes]]:
    """Download video files from Samsara media_urls.

    Returns list of (filename, bytes) tuples.
    Falls back to re-fetching fresh URLs from Samsara API if download fails.
    """
    import httpx

    results: list[tuple[str, bytes]] = []
    for i, url in enumerate(evt.media_urls or []):
        filename = f"safety_event_{evt.id}_camera_{i + 1}.mp4"
        try:
            async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as http:
                resp = await http.get(url)
                if resp.status_code == 200 and len(resp.content) > 0:
                    results.append((filename, resp.content))
                    continue
                logger.warning(
                    "safety_video_download_failed",
                    event_id=evt.id,
                    url_index=i,
                    status_code=resp.status_code,
                )
        except Exception as exc:
            logger.warning(
                "safety_video_download_error",
                event_id=evt.id,
                url_index=i,
                error=str(exc),
            )

    # Fallback: re-fetch fresh URLs from Samsara API if no downloads succeeded
    if not results and evt.media_urls:
        logger.info(
            "safety_video_refetch_urls",
            event_id=evt.id,
            integration_id=integration_id,
        )
        fresh_urls = await _refetch_media_urls(evt, integration_id, db)
        for i, url in enumerate(fresh_urls):
            filename = f"safety_event_{evt.id}_camera_{i + 1}.mp4"
            try:
                async with httpx.AsyncClient(
                    timeout=120.0, follow_redirects=True
                ) as http:
                    resp = await http.get(url)
                    if resp.status_code == 200 and len(resp.content) > 0:
                        results.append((filename, resp.content))
            except Exception as exc:
                logger.warning(
                    "safety_video_refetch_download_error",
                    event_id=evt.id,
                    url_index=i,
                    error=str(exc),
                )

    return results


async def _refetch_media_urls(evt, integration_id: int, db) -> list[str]:
    """Re-fetch fresh signed media URLs from Samsara API for a single event.

    Handles the case where the original URLs stored at sync time have expired.
    """
    from datetime import timedelta

    from fleetmule_core.db.encryption import get_encryption_service
    from fleetmule_core.integrations.samsara.samsara_service import (
        get_samsara_service,
    )
    from fleetmule_core.models.carrier_integration import CarrierIntegration

    integration = await db.get(CarrierIntegration, integration_id)
    if not integration:
        return []

    encryption_svc = get_encryption_service()
    token = encryption_svc.decrypt(integration.api_token_encrypted)
    region = integration.region.value
    samsara_svc = get_samsara_service()

    start = (evt.event_time - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    end = (evt.event_time + timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        raw_events = await samsara_svc.fetch_safety_events(
            token, region, start_time=start, end_time=end
        )
    except Exception as exc:
        logger.warning("safety_video_refetch_api_error", error=str(exc))
        return []

    for raw in raw_events:
        raw_id = str(raw.get("id") or raw.get("eventId", ""))
        if raw_id == evt.external_event_id:
            urls = []
            for key in (
                "downloadForwardVideoUrl",
                "downloadInwardVideoUrl",
                "downloadTrackedInwardVideoUrl",
            ):
                url = raw.get(key)
                if url:
                    urls.append(url)
            return urls

    return []


async def _send_email_with_video(
    user,
    evt,
    video_files: list[tuple[str, bytes]],
    labels: str,
    vehicle: str,
    time_str: str,
    client_id: int,
    frontend_base_url: str,
) -> None:
    """Send email notification with video attachments."""
    from fleetmule_core.integrations.email import get_default_email_service

    email_service = get_default_email_service()

    # Only include videos under 25 MB for email
    attachments = [
        {"filename": fn, "content": content}
        for fn, content in video_files
        if len(content) <= MAX_EMAIL_ATTACHMENT_BYTES
    ]

    if not attachments:
        # All videos too large; text notification was already sent separately
        return

    safe_labels = html_lib.escape(labels)
    safe_vehicle = html_lib.escape(vehicle)
    subject = f"Safety Event Video: {labels}"

    action_url = f"/carriers/{client_id}/integrations"
    if evt.driver_id:
        action_url = f"/carriers/{client_id}/drivers/{evt.driver_id}/safety-events"

    full_action_url = f"{frontend_base_url.rstrip('/')}{action_url}"

    body_html = (
        '<!DOCTYPE html><html><head><meta charset="UTF-8"></head>'
        '<body style="font-family:Arial,sans-serif;color:#333;max-width:600px;'
        'margin:0 auto;">'
        '<div style="background:#dc2626;padding:24px;border-radius:4px 4px 0 0;">'
        '<h1 style="color:#ffffff;margin:0;font-size:18px;">'
        "Safety Event Video</h1></div>"
        '<div style="padding:24px;border:1px solid #e2e8f0;border-top:none;'
        'border-radius:0 0 4px 4px;">'
        '<table style="width:100%;border-collapse:collapse;margin:16px 0;">'
        f'<tr><td style="padding:6px 0;"><strong>Behavior:</strong></td>'
        f"<td>{safe_labels}</td></tr>"
        f'<tr><td style="padding:6px 0;"><strong>Vehicle:</strong></td>'
        f"<td>{safe_vehicle}</td></tr>"
        f'<tr><td style="padding:6px 0;"><strong>Time:</strong></td>'
        f"<td>{time_str}</td></tr></table>"
        '<p style="font-size:13px;color:#4a5568;">Video footage is attached. '
        "These files are not stored permanently.</p>"
        '<div style="text-align:center;margin:24px 0;">'
        f'<a href="{html_lib.escape(full_action_url)}" style="display:inline-block;'
        "background:#2563eb;color:#ffffff;text-decoration:none;padding:12px 24px;"
        'border-radius:8px;font-size:14px;font-weight:600;">'
        "View in Fleetmule</a></div>"
        '<hr style="border:none;border-top:1px solid #e2e8f0;margin:24px 0;">'
        '<p style="font-size:11px;color:#a0aec0;">'
        "This notification was sent by Fleetmule.</p></div></body></html>"
    )

    idempotency_key = f"safety_video:{evt.id}:{user.id}"
    try:
        email_service._send_email_raw(
            to=user.email,
            subject=subject,
            html=body_html,
            from_email=email_service.get_inbox("default"),
            attachments=attachments,
            idempotency_key=idempotency_key,
        )
        logger.debug(
            "safety_video_email_sent",
            user_id=user.id,
            event_id=evt.id,
            attachment_count=len(attachments),
        )
    except Exception:
        logger.exception(
            "safety_video_email_failed",
            user_id=user.id,
            event_id=evt.id,
        )


async def _send_telegram_with_video(
    user,
    video_files: list[tuple[str, bytes]],
    caption: str,
    bot_token: str,
) -> None:
    """Send video files to user's Telegram chat."""
    from fleetmule_core.services.telegram_share_service import TelegramShareService

    service = TelegramShareService(bot_token=bot_token)
    for filename, content in video_files:
        if len(content) > MAX_TELEGRAM_VIDEO_BYTES:
            logger.warning(
                "safety_video_telegram_too_large",
                user_id=user.id,
                filename=filename,
                size_bytes=len(content),
            )
            continue
        try:
            await service.send_video(
                chat_id=user.telegram_chat_id,
                file_bytes=content,
                filename=filename,
                caption=caption,
            )
        except Exception:
            logger.exception(
                "safety_video_telegram_failed",
                user_id=user.id,
                filename=filename,
            )
