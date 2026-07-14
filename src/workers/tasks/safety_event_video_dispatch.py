"""Celery task: deliver safety event video footage via Telegram.

Downloads video from Samsara's temporary signed URLs, sends to eligible
users via Telegram, and discards the bytes.  No permanent video storage.
Also delivers the same videos to Telegram group chats configured on active
``UcAutomationRule`` "notify_channels" rows for the ``safety_event_created``
event (the same rules that already receive the text summary via
``deliver_to_custom_channels`` in ``notification_dispatch.py``), reusing the
rule-matching semantics from ``notification_dispatch._find_matching_automation_rules``.

Separate from notification_dispatch.py because video downloads are slow
(5-50 MB, network-bound) and need a higher time limit.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app
from src.workers.tasks.safety_event_sync import (
    _format_behavior_labels,
    _format_event_time,
)

logger = structlog.get_logger(__name__)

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
    """Download safety event videos and deliver via Telegram."""
    run_async(_send_safety_event_videos(client_id, safety_event_ids, integration_id))


async def _send_safety_event_videos(
    client_id: int,
    safety_event_ids: list[int],
    integration_id: int,
) -> None:
    from fleetmule_core.models.carrier_role import CarrierRole
    from fleetmule_core.models.driver import Driver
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

        users: list[User] = []
        if not candidate_user_ids:
            logger.debug(
                "safety_video_dispatch_no_eligible_users",
                client_id=client_id,
            )
        else:
            # Load users in batch
            user_result = await db.exec(
                select(User).where(
                    User.id.in_(list(candidate_user_ids)),
                    User.is_active.is_(True),
                )
            )
            users = list(user_result.all())

        # Resolve Telegram group chat ids configured on active automation
        # rules for this event (same rules already used for the text-summary
        # "notify_channels" delivery in notification_dispatch.py). Resolved
        # once — independent of per-user DM eligibility — so groups still
        # receive videos even when there are zero eligible DM users.
        group_chat_ids = await _resolve_automation_telegram_chat_ids(
            db, client_id, event_type.value
        )

        if not users and not group_chat_ids:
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

            labels = _format_behavior_labels(evt.behavior_labels)
            vehicle = evt.asset_name or "Unknown vehicle"
            time_str = _format_event_time(evt.event_time)

            # Load driver for this event
            driver = None
            if evt.driver_id:
                driver = await db.get(Driver, evt.driver_id)
            driver_name = ""
            if driver:
                driver_name = " ".join(
                    f"{driver.first_name} {driver.last_name}".split()
                )

            # Build caption once for this event
            event_id = f"#{evt.id}" if evt.id else ""
            caption = (
                f"\U0001f3a5 *{labels}* {event_id}\n{vehicle} | \U0001f552 {time_str}"
            )
            if driver_name:
                caption += f"\n\U0001f464 {driver_name}"
                if driver and driver.phone:
                    caption += f" | \U0001f4de {driver.phone}"

            # Cache Telegram file_ids per video file so we upload bytes
            # only once and reuse the cached id for subsequent users.
            # Key: filename, Value: Telegram file_id
            file_id_cache: dict[str, str] = {}

            # Filter eligible Telegram users first
            bot_token = settings.TELEGRAM_BOT_TOKEN.get_secret_value()
            if not bot_token:
                del video_files
                continue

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

                # Telegram with video file
                if user.telegram_chat_id:
                    wants_telegram = await should_notify_user(
                        db, user.id, event_type, NotificationChannel.telegram
                    )
                    if wants_telegram:
                        await _send_telegram_with_video(
                            user,
                            video_files,
                            caption,
                            bot_token,
                            file_id_cache,
                        )

            # Also deliver to Telegram groups configured via active
            # "notify_channels" automation rules for this event. Runs after
            # DM delivery so any DM upload has already populated
            # file_id_cache — the first group send reuses the cached
            # file_id (or uploads bytes if there were no DM recipients). A
            # failure sending to one group chat must not affect DM delivery
            # (already complete above) or delivery to other group chats.
            for chat_id in group_chat_ids:
                try:
                    await _send_videos_to_chat(
                        chat_id,
                        video_files,
                        caption,
                        bot_token,
                        file_id_cache,
                        automation_delivery=True,
                    )
                except Exception:
                    logger.exception(
                        "safety_video_telegram_group_failed",
                        chat_id=chat_id,
                        event_id=evt.id,
                        automation_delivery=True,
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


async def _resolve_automation_telegram_chat_ids(
    db, client_id: int, event_type_value: str
) -> list[str]:
    """Resolve de-duplicated Telegram chat ids from matching automation rules.

    Reuses the exact rule-matching semantics of the text-summary
    "notify_channels" automation path — see
    ``notification_dispatch._find_matching_automation_rules`` (active rules
    scoped to *client_id* whose ``event_names``/``event_name`` include
    *event_type_value*). Only rules whose ``actions`` dict has
    ``type == "notify_channels"`` with a non-empty ``telegram_chat_ids`` list
    contribute chat ids; chat ids are de-duplicated across rules.

    ``conditions`` are intentionally not evaluated here: the notification
    automations API never exposes a way to set ``conditions`` on a rule (it
    is always persisted as ``{}`` — see
    ``src/api/v1/endpoints/notification_automations.py``), and there is no
    payload equivalent for a raw safety-event video dispatch to evaluate
    conditions against.
    """
    from src.workers.tasks.notification_dispatch import (
        _find_matching_automation_rules,
    )

    rules, _candidate_count = await _find_matching_automation_rules(
        db, client_id, event_type_value
    )

    chat_ids: list[str] = []
    seen: set[str] = set()
    for rule in rules:
        actions = rule.actions or {}
        if actions.get("type") != "notify_channels":
            continue
        for chat_id in actions.get("telegram_chat_ids") or []:
            if chat_id and chat_id not in seen:
                seen.add(chat_id)
                chat_ids.append(chat_id)
    return chat_ids


async def _send_telegram_with_video(
    user,
    video_files: list[tuple[str, bytes]],
    caption: str,
    bot_token: str,
    file_id_cache: dict[str, str],
) -> None:
    """Send video files to a user's personal Telegram DM chat.

    Thin wrapper around ``_send_videos_to_chat`` — kept for backwards
    compatibility and to preserve the ``user_id``-keyed log fields used by
    the DM delivery path.
    """
    await _send_videos_to_chat(
        user.telegram_chat_id,
        video_files,
        caption,
        bot_token,
        file_id_cache,
        user_id=user.id,
    )


async def _send_videos_to_chat(
    chat_id: str,
    video_files: list[tuple[str, bytes]],
    caption: str,
    bot_token: str,
    file_id_cache: dict[str, str],
    *,
    user_id: int | None = None,
    automation_delivery: bool = False,
) -> None:
    """Send video files to a raw Telegram ``chat_id``.

    Used for both personal DM delivery (``user_id`` set) and automation-rule
    group delivery (``automation_delivery=True``). Uses ``file_id_cache`` to
    avoid re-uploading the same video bytes to Telegram for every
    recipient — the first send (DM or group) triggers a full upload; all
    subsequent sends receive the video via the cached Telegram ``file_id``
    (instant, no upload).
    """
    from fleetmule_core.services.telegram_share_service import TelegramShareService

    # DM sends are keyed by user_id only (a personal telegram_chat_id is
    # PII we avoid logging); group sends log the configured chat_id.
    log_fields: dict = {}
    if user_id is not None:
        log_fields["user_id"] = user_id
    if automation_delivery:
        log_fields["chat_id"] = chat_id
        log_fields["automation_delivery"] = True

    service = TelegramShareService(bot_token=bot_token)
    for filename, content in video_files:
        if len(content) > MAX_TELEGRAM_VIDEO_BYTES:
            logger.warning(
                "safety_video_telegram_too_large",
                filename=filename,
                size_bytes=len(content),
                **log_fields,
            )
            continue
        try:
            cached_id = file_id_cache.get(filename)
            if cached_id:
                # Reuse cached file_id — no upload needed
                await service.send_video_by_file_id(
                    chat_id=chat_id,
                    file_id=cached_id,
                    caption=caption,
                )
                logger.debug(
                    "safety_video_telegram_reused_file_id",
                    filename=filename,
                    **log_fields,
                )
            else:
                # First send — upload bytes and cache the file_id
                file_id = await service.send_video(
                    chat_id=chat_id,
                    file_bytes=content,
                    filename=filename,
                    caption=caption,
                )
                if file_id:
                    file_id_cache[filename] = file_id
                    logger.debug(
                        "safety_video_telegram_cached_file_id",
                        filename=filename,
                        **log_fields,
                    )
        except Exception:
            logger.exception(
                "safety_video_telegram_failed",
                filename=filename,
                **log_fields,
            )
