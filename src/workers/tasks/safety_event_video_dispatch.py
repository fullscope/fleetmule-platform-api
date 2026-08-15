"""Celery task: deliver safety event video footage via Telegram.

Downloads video from Samsara signed URLs and sends to eligible users /
automation groups. On Telegram rate limit (HTTP 429) or clips over 50 MB,
uploads to S3 and sends a presigned download link instead of the file.

Also delivers to Telegram groups on active ``UcAutomationRule``
"notify_channels" rows for ``safety_event_created``.
"""

from __future__ import annotations

import asyncio
import uuid

import structlog
from fleetmule_core.services.telegram_share_service import TelegramRateLimitError

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app
from src.workers.tasks.safety_event_sync import (
    _format_behavior_labels,
    _format_event_time,
)

logger = structlog.get_logger(__name__)

MAX_TELEGRAM_VIDEO_BYTES = 50 * 1024 * 1024  # 50 MB
_S3_VIDEO_PREFIX = "safety-event-videos"
_PRESIGNED_LINK_EXPIRATION_SECONDS = 7 * 24 * 60 * 60  # 7 days
_LINK_MESSAGE_RETRY_SLEEP_CAP = 5  # avoid soft_time_limit on large retry_after


@app.task(
    name="notifications.send_safety_event_videos",
    autoretry_for=(Exception,),
    dont_autoretry_for=(SystemExit, KeyboardInterrupt, TelegramRateLimitError),
    retry_backoff=True,
    retry_backoff_max=600,
    retry_jitter=True,
    max_retries=2,
    time_limit=360,
    soft_time_limit=300,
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

            bot_token = settings.TELEGRAM_BOT_TOKEN.get_secret_value()
            if not bot_token:
                del video_files
                continue

            pending_user_ids = [u.id for u in users]
            pending_group_ids = list(group_chat_ids)
            users_by_id = {u.id: u for u in users}

            try:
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
                        if user.id in pending_user_ids:
                            pending_user_ids.remove(user.id)
                        continue

                    # Drop non-Telegram recipients before send so S3-link
                    # fallback does not notify opted-out users.
                    if not user.telegram_chat_id:
                        if user.id in pending_user_ids:
                            pending_user_ids.remove(user.id)
                        continue

                    wants_telegram = await should_notify_user(
                        db, user.id, event_type, NotificationChannel.telegram
                    )
                    if not wants_telegram:
                        if user.id in pending_user_ids:
                            pending_user_ids.remove(user.id)
                        continue

                    await _send_telegram_with_video(
                        user,
                        video_files,
                        caption,
                        bot_token,
                        file_id_cache,
                        client_id=client_id,
                        event_id=evt.id,
                    )
                    if user.id in pending_user_ids:
                        pending_user_ids.remove(user.id)

                # Group chats after DMs so file_id_cache can be reused.
                # Isolate non-rate-limit failures per chat.
                for chat_id in group_chat_ids:
                    try:
                        await _send_videos_to_chat(
                            chat_id,
                            video_files,
                            caption,
                            bot_token,
                            file_id_cache,
                            automation_delivery=True,
                            client_id=client_id,
                            event_id=evt.id,
                        )
                        if chat_id in pending_group_ids:
                            pending_group_ids.remove(chat_id)
                    except TelegramRateLimitError:
                        raise
                    except Exception:
                        logger.exception(
                            "safety_video_telegram_group_failed",
                            chat_id=chat_id,
                            event_id=evt.id,
                            automation_delivery=True,
                        )
                        if chat_id in pending_group_ids:
                            pending_group_ids.remove(chat_id)
            except TelegramRateLimitError as exc:
                logger.warning(
                    "safety_video_rate_limited_fallback_to_s3_links",
                    event_id=evt.id,
                    client_id=client_id,
                    retry_after=exc.retry_after,
                    pending_users=len(pending_user_ids),
                    pending_groups=len(pending_group_ids),
                )
                delivered = await _deliver_s3_video_links(
                    client_id=client_id,
                    event_id=evt.id,
                    video_files=video_files,
                    caption=caption,
                    bot_token=bot_token,
                    users_by_id=users_by_id,
                    pending_user_ids=pending_user_ids,
                    pending_group_chat_ids=pending_group_ids,
                    reason="Telegram rate limit",
                )
                del video_files
                if not delivered:
                    raise RuntimeError(
                        "safety video rate-limited and S3 link fallback failed"
                    ) from exc
                continue

            # Explicitly discard video bytes after successful delivery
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
    """Download video files from Samsara media_urls, concurrently.

    Returns list of (filename, bytes) tuples, in the same order as
    ``evt.media_urls`` (forward, inward, trackedInward). Each URL is
    downloaded via its own ``asyncio`` task so a slow/failed download of one
    camera's clip does not delay or block the others — previously these were
    downloaded strictly sequentially, so the (often large) inward-camera
    clip only started downloading after the forward clip finished.
    Falls back to re-fetching fresh URLs from Samsara API if no downloads
    succeed on the first pass.
    """
    import httpx

    async def _fetch_one(
        url: str, i: int, *, refetch: bool
    ) -> tuple[str, bytes] | None:
        filename = f"safety_event_{evt.id}_camera_{i + 1}.mp4"
        try:
            async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as http:
                resp = await http.get(url)
                if resp.status_code == 200 and len(resp.content) > 0:
                    return (filename, resp.content)
                if not refetch:
                    logger.warning(
                        "safety_video_download_failed",
                        event_id=evt.id,
                        url_index=i,
                        status_code=resp.status_code,
                    )
        except Exception as exc:
            logger.warning(
                "safety_video_refetch_download_error"
                if refetch
                else "safety_video_download_error",
                event_id=evt.id,
                url_index=i,
                error=str(exc),
            )
        return None

    urls = evt.media_urls or []
    fetched = await asyncio.gather(
        *(_fetch_one(url, i, refetch=False) for i, url in enumerate(urls))
    )
    results: list[tuple[str, bytes]] = [r for r in fetched if r is not None]

    # Fallback: re-fetch fresh URLs from Samsara API if no downloads succeeded
    if not results and urls:
        logger.info(
            "safety_video_refetch_urls",
            event_id=evt.id,
            integration_id=integration_id,
        )
        fresh_urls = await _refetch_media_urls(evt, integration_id, db)
        refetched = await asyncio.gather(
            *(_fetch_one(url, i, refetch=True) for i, url in enumerate(fresh_urls))
        )
        results = [r for r in refetched if r is not None]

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
    *,
    client_id: int,
    event_id: int,
) -> None:
    """Send video files to a user's personal Telegram DM chat."""
    await _send_videos_to_chat(
        user.telegram_chat_id,
        video_files,
        caption,
        bot_token,
        file_id_cache,
        user_id=user.id,
        client_id=client_id,
        event_id=event_id,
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
    client_id: int | None = None,
    event_id: int | None = None,
) -> None:
    """Send clips to ``chat_id``; oversized clips become S3 download links.

    Rate-limit errors propagate so the caller can fall back to S3 links for
    remaining recipients.
    """
    from fleetmule_core.services.telegram_share_service import TelegramShareService

    log_fields: dict = {}
    if user_id is not None:
        log_fields["user_id"] = user_id
    if automation_delivery:
        log_fields["chat_id"] = chat_id
        log_fields["automation_delivery"] = True

    service = TelegramShareService(bot_token=bot_token)

    cached_items: list[tuple[str, str]] = []
    upload_items: list[tuple[str, bytes]] = []
    oversized_items: list[tuple[str, bytes]] = []

    for filename, content in video_files:
        if len(content) > MAX_TELEGRAM_VIDEO_BYTES:
            oversized_items.append((filename, content))
            logger.warning(
                "safety_video_telegram_too_large",
                video_filename=filename,
                size_bytes=len(content),
                **log_fields,
            )
            continue

        cached_id = file_id_cache.get(filename)
        if cached_id:
            cached_items.append((filename, cached_id))
        else:
            upload_items.append((filename, content))

    for filename, cached_id in cached_items:
        try:
            await service.send_video_by_file_id(
                chat_id=chat_id,
                file_id=cached_id,
                caption=caption,
            )
            logger.debug(
                "safety_video_telegram_reused_file_id",
                video_filename=filename,
                **log_fields,
            )
        except TelegramRateLimitError:
            raise
        except Exception:
            logger.exception(
                "safety_video_telegram_failed",
                video_filename=filename,
                **log_fields,
            )

    if upload_items:

        async def _upload(filename: str, content: bytes) -> tuple[str, str | None]:
            try:
                file_id = await service.send_video(
                    chat_id=chat_id,
                    file_bytes=content,
                    filename=filename,
                    caption=caption,
                )
                return filename, file_id
            except TelegramRateLimitError:
                raise
            except Exception:
                logger.exception(
                    "safety_video_telegram_failed",
                    video_filename=filename,
                    **log_fields,
                )
                return filename, None

        upload_results = await asyncio.gather(
            *(_upload(filename, content) for filename, content in upload_items),
            return_exceptions=True,
        )
        rate_limit_exc: TelegramRateLimitError | None = None
        for result in upload_results:
            if isinstance(result, TelegramRateLimitError):
                rate_limit_exc = result
                continue
            if isinstance(result, BaseException):
                logger.exception(
                    "safety_video_telegram_upload_unexpected",
                    error=str(result),
                    **log_fields,
                )
                continue
            filename, file_id = result
            if file_id:
                file_id_cache[filename] = file_id
                logger.debug(
                    "safety_video_telegram_cached_file_id",
                    video_filename=filename,
                    **log_fields,
                )
        if rate_limit_exc is not None:
            raise rate_limit_exc

    if oversized_items and client_id is not None and event_id is not None:
        links = _upload_videos_and_presign_links(
            client_id=client_id,
            event_id=event_id,
            video_files=oversized_items,
        )
        if links:
            message = _format_video_links_message(
                caption,
                links,
                reason="too large for Telegram (>50MB)",
            )
            await _send_text_to_chat(
                chat_id,
                message,
                bot_token,
                user_id=user_id,
                automation_delivery=automation_delivery,
            )
    elif oversized_items:
        logger.error(
            "safety_video_oversized_missing_ids",
            oversized_count=len(oversized_items),
            **log_fields,
        )


def _upload_videos_and_presign_links(
    *,
    client_id: int,
    event_id: int,
    video_files: list[tuple[str, bytes]],
) -> list[tuple[str, str]]:
    """Upload video bytes to S3 and return ``(filename, presigned_url)`` pairs."""
    from fleetmule_core.integrations.s3 import get_s3_service

    s3 = get_s3_service()
    job_id = uuid.uuid4().hex
    links: list[tuple[str, str]] = []
    for filename, content in video_files:
        key = f"{_S3_VIDEO_PREFIX}/{client_id}/{event_id}/{job_id}/{filename}"
        ok = s3.upload_file(content, key, "video/mp4")
        if not ok:
            logger.error(
                "safety_video_s3_upload_failed",
                event_id=event_id,
                s3_key=key,
                video_filename=filename,
            )
            continue
        url = s3.get_presigned_download_url(
            key,
            expiration=_PRESIGNED_LINK_EXPIRATION_SECONDS,
            filename=filename,
            content_type="video/mp4",
            disposition="inline",
        )
        if not url:
            logger.error(
                "safety_video_presign_failed",
                event_id=event_id,
                s3_key=key,
                video_filename=filename,
            )
            continue
        links.append((filename, url))
    return links


def _format_video_links_message(
    caption: str,
    links: list[tuple[str, str]],
    *,
    reason: str,
) -> str:
    """Build a plain-text Telegram message with bare download URLs."""
    lines = [caption, "", f"Video link(s) ({reason}):"]
    for filename, url in links:
        lines.append(f"• {filename}\n{url}")
    return "\n".join(lines)


async def _send_text_to_chat(
    chat_id: str,
    message: str,
    bot_token: str,
    *,
    user_id: int | None = None,
    automation_delivery: bool = False,
) -> bool:
    """Send a plain-text message to ``chat_id``.

    Uses ``parse_mode=None`` so filenames/URLs with underscores cannot break
    Telegram Markdown parsing. Returns True on successful delivery.
    """
    from fleetmule_core.services.telegram_share_service import TelegramShareService

    log_fields: dict = {}
    if user_id is not None:
        log_fields["user_id"] = user_id
    if automation_delivery:
        log_fields["chat_id"] = chat_id
        log_fields["automation_delivery"] = True

    service = TelegramShareService(bot_token=bot_token)
    try:
        ok = await service.send_message(
            chat_id=chat_id, text=message, parse_mode=None
        )
        if not ok:
            logger.warning("safety_video_link_message_failed", **log_fields)
            return False
        return True
    except TelegramRateLimitError as exc:
        sleep_for = min(
            max(int(exc.retry_after or 0), 1),
            _LINK_MESSAGE_RETRY_SLEEP_CAP,
        )
        logger.warning(
            "safety_video_link_message_rate_limited",
            retry_after=exc.retry_after,
            sleep_for=sleep_for,
            **log_fields,
        )
        await asyncio.sleep(sleep_for)
        try:
            ok = await service.send_message(
                chat_id=chat_id, text=message, parse_mode=None
            )
            if not ok:
                logger.warning(
                    "safety_video_link_message_failed_after_retry", **log_fields
                )
                return False
            return True
        except Exception:
            logger.exception(
                "safety_video_link_message_error_after_retry", **log_fields
            )
            return False
    except Exception:
        logger.exception("safety_video_link_message_error", **log_fields)
        return False


async def _deliver_s3_video_links(
    *,
    client_id: int,
    event_id: int,
    video_files: list[tuple[str, bytes]],
    caption: str,
    bot_token: str,
    users_by_id: dict,
    pending_user_ids: list[int],
    pending_group_chat_ids: list[str],
    reason: str,
) -> bool:
    """Upload clips to S3 and send download links to pending Telegram targets.

    Returns True only when at least one Telegram link message was delivered
    (or there was nothing pending). Returns False when S3 produces no links
    or every send attempt fails — so the caller can Celery-retry.
    """
    if not pending_user_ids and not pending_group_chat_ids:
        return True

    links = _upload_videos_and_presign_links(
        client_id=client_id,
        event_id=event_id,
        video_files=video_files,
    )
    if not links:
        logger.error(
            "safety_video_link_fallback_no_links",
            event_id=event_id,
            client_id=client_id,
            reason=reason,
        )
        return False

    message = _format_video_links_message(caption, links, reason=reason)

    delivery_results: list[bool] = []
    for user_id in pending_user_ids:
        user = users_by_id.get(user_id)
        if user is None or not user.telegram_chat_id:
            continue
        delivery_results.append(
            await _send_text_to_chat(
                user.telegram_chat_id,
                message,
                bot_token,
                user_id=user_id,
            )
        )

    for chat_id in pending_group_chat_ids:
        delivery_results.append(
            await _send_text_to_chat(
                chat_id,
                message,
                bot_token,
                automation_delivery=True,
            )
        )

    if not delivery_results or not any(delivery_results):
        logger.error(
            "safety_video_s3_links_delivery_failed",
            event_id=event_id,
            client_id=client_id,
            link_count=len(links),
            attempted=len(delivery_results),
            reason=reason,
        )
        return False

    logger.info(
        "safety_video_s3_links_delivered",
        event_id=event_id,
        client_id=client_id,
        link_count=len(links),
        pending_users=len(pending_user_ids),
        pending_groups=len(pending_group_chat_ids),
        delivered=sum(1 for ok in delivery_results if ok),
        attempted=len(delivery_results),
        reason=reason,
    )
    return True
