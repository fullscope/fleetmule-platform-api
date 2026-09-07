"""Celery task: deliver safety event video footage via Telegram.

Downloads video from Samsara's temporary signed URLs, sends to eligible
users via Telegram. On Telegram rate limiting (HTTP 429), videos are
staged to S3 and a delayed Celery retry task re-sends them — delivery is
not fire-and-forget. Successful sends discard local bytes; staged S3
objects are deleted after a successful retry.

Also delivers the same videos to Telegram group chats configured on active
``UcAutomationRule`` "notify_channels" rows for the ``safety_event_created``
event (the same rules that already receive the text summary via
``deliver_to_custom_channels`` in ``notification_dispatch.py``), reusing the
rule-matching semantics from ``notification_dispatch._find_matching_automation_rules``.

Separate from notification_dispatch.py because video downloads are slow
(5-50 MB, network-bound) and need a higher time limit.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import structlog
from fleetmule_core.services.telegram_share_service import TelegramRateLimitError

from src.services.telegram_destination_service import drop_unconnected_chat_ids
from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app
from src.workers.tasks.safety_event_sync import (
    _format_behavior_labels,
    _format_event_time,
)

logger = structlog.get_logger(__name__)

MAX_TELEGRAM_VIDEO_BYTES = 50 * 1024 * 1024  # 50 MB
_S3_STAGING_PREFIX = "temp/safety-event-videos"
_DEFAULT_RATE_LIMIT_COUNTDOWN = 60
_MAX_VIDEO_RETRY_ATTEMPTS = 5


@app.task(
    bind=True,
    name="notifications.send_safety_event_videos",
    autoretry_for=(Exception,),
    dont_autoretry_for=(SystemExit, KeyboardInterrupt, TelegramRateLimitError),
    retry_backoff=True,
    retry_backoff_max=600,
    retry_jitter=True,
    max_retries=2,
    # Dispatch now sends exactly one safety event per task (see
    # safety_event_sync.py), and downloads/uploads within an event now run
    # concurrently (asyncio.gather) instead of serially, so worst-case
    # per-task work is a fraction of what it was when a single task could
    # handle up to 5 events fully serially. These limits are bumped modestly
    # over the previous 240/300 purely as a safety margin for slow
    # networks/large (~50MB) inward-camera clips — the structural fixes are
    # what actually resolves the chronic SoftTimeLimitExceeded failures.
    time_limit=360,
    soft_time_limit=300,
)
def send_safety_event_videos(
    self,
    client_id: int,
    safety_event_ids: list[int],
    integration_id: int,
) -> None:
    """Download safety event videos and deliver via Telegram."""
    run_async(_send_safety_event_videos(client_id, safety_event_ids, integration_id))


@app.task(
    bind=True,
    name="notifications.retry_safety_event_videos",
    autoretry_for=(Exception,),
    dont_autoretry_for=(SystemExit, KeyboardInterrupt, TelegramRateLimitError),
    retry_backoff=True,
    retry_backoff_max=600,
    retry_jitter=True,
    max_retries=_MAX_VIDEO_RETRY_ATTEMPTS,
    time_limit=360,
    soft_time_limit=300,
)
def retry_safety_event_videos(self, payload: dict[str, Any]) -> None:
    """Re-send staged safety-event videos after a Telegram rate limit.

    ``payload`` must include S3 keys for the saved video bytes plus the
    remaining DM user ids / group chat ids. On another 429 the same payload
    is re-queued with Telegram's ``retry_after`` delay — videos stay in S3
    until delivery succeeds or retries are exhausted.
    """
    try:
        run_async(_retry_safety_event_videos(payload))
    except TelegramRateLimitError as exc:
        countdown = max(int(exc.retry_after or 0), _DEFAULT_RATE_LIMIT_COUNTDOWN)
        logger.warning(
            "safety_video_retry_rate_limited_again",
            event_id=payload.get("event_id"),
            retry_after=exc.retry_after,
            countdown=countdown,
            attempt=self.request.retries,
        )
        raise self.retry(countdown=countdown, exc=exc, args=[payload]) from exc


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

            pending_user_ids = [u.id for u in users]
            pending_group_ids = list(group_chat_ids)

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
                    if user.id in pending_user_ids:
                        pending_user_ids.remove(user.id)

                # Also deliver to Telegram groups configured via active
                # "notify_channels" automation rules for this event. Runs after
                # DM delivery so any DM upload has already populated
                # file_id_cache — the first group send reuses the cached
                # file_id (or uploads bytes if there were no DM recipients). A
                # non-rate-limit failure sending to one group chat must not
                # affect DM delivery (already complete above) or delivery to
                # other group chats.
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
                # Persist downloaded bytes and queue a delayed retry — do not
                # fire-and-forget discard on Telegram rate limiting.
                staged = await _stage_and_enqueue_retry(
                    client_id=client_id,
                    event_id=evt.id,
                    integration_id=integration_id,
                    video_files=video_files,
                    caption=caption,
                    pending_user_ids=pending_user_ids,
                    pending_group_chat_ids=pending_group_ids,
                    retry_after=exc.retry_after,
                )
                del video_files
                if not staged:
                    # Staging/enqueue failed — fall back to Celery autoretry of
                    # this task so we re-download from Samsara rather than
                    # silently dropping the video.
                    raise RuntimeError(
                        "safety video rate-limited and S3 staging/enqueue failed"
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

    from fleetmule_core.db.encryption import EncryptionError, get_encryption_service
    from fleetmule_core.integrations.samsara.samsara_service import (
        get_samsara_service,
    )
    from fleetmule_core.models.carrier_integration import CarrierIntegration

    from src.workers.tasks._integration_health import (
        mark_integration_credentials_unreadable,
    )

    integration = await db.get(CarrierIntegration, integration_id)
    if not integration:
        return []

    encryption_svc = get_encryption_service()
    try:
        token = encryption_svc.decrypt(integration.api_token_encrypted)
    except EncryptionError:
        # Not transient — do not let this bubble into the task's
        # autoretry_for=(Exception,). Flip status once so the poller stops
        # re-dispatching this integration; treat this refetch as "no fresh
        # URLs available" for the caller.
        await mark_integration_credentials_unreadable(db, integration)
        return []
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

    Resolved ids are then checked against the chats *client_id* has connected
    (``services/telegram_destination_service``) — this path ships dashcam
    footage, so an id naming a chat outside the carrier is dropped and logged
    rather than sent. The rate-limit retry is handed this filtered list via
    ``pending_group_chat_ids`` and re-runs the check itself, so a group
    disconnected while the videos sat staged is dropped there too.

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

    return await drop_unconnected_chat_ids(
        db,
        client_id,
        chat_ids,
        event_type=event_type_value,
        delivery="safety_event_video",
    )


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
    (instant, no upload). For the first recipient, all not-yet-cached videos
    for the event are uploaded concurrently (rather than one after another)
    to cut the slow critical path roughly by the number of cameras.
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

    cached_items: list[tuple[str, str]] = []
    upload_items: list[tuple[str, bytes]] = []
    skipped_count = 0

    for filename, content in video_files:
        if len(content) > MAX_TELEGRAM_VIDEO_BYTES:
            skipped_count += 1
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

    # Let the recipient know footage is missing rather than silently
    # dropping it with no user-facing signal.
    send_caption = caption
    if skipped_count:
        plural = "s" if skipped_count != 1 else ""
        send_caption = (
            f"{caption}\n⚠️ {skipped_count} additional video{plural} "
            "omitted — exceeds Telegram's 50MB limit"
        )

    # Fast path — reuse already-cached file_ids. Cheap enough (no upload) to
    # keep sequential; non-rate-limit failures are isolated per video.
    for filename, cached_id in cached_items:
        try:
            await service.send_video_by_file_id(
                chat_id=chat_id,
                file_id=cached_id,
                caption=send_caption,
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

    # First-upload fan-out — nothing cached yet for these videos (this is
    # the first recipient for the event). Upload all of them concurrently
    # instead of serially awaiting one at a time. Each upload is isolated in
    # its own try/except so one video's upload failure can't block the
    # others or prevent file_id_cache from being populated for the rest.
    # Rate-limit errors propagate so the caller can stage bytes + retry.
    if upload_items:

        async def _upload(filename: str, content: bytes) -> tuple[str, str | None]:
            try:
                file_id = await service.send_video(
                    chat_id=chat_id,
                    file_bytes=content,
                    filename=filename,
                    caption=send_caption,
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


async def _stage_and_enqueue_retry(
    *,
    client_id: int,
    event_id: int,
    integration_id: int,
    video_files: list[tuple[str, bytes]],
    caption: str,
    pending_user_ids: list[int],
    pending_group_chat_ids: list[str],
    retry_after: int,
) -> bool:
    """Persist video bytes to S3 and enqueue a delayed Telegram retry task.

    Returns True when at least one object was staged and the retry task was
    enqueued; False if there was nothing to send or staging/enqueue failed.
    """
    from fleetmule_core.integrations.s3 import get_s3_service

    if not pending_user_ids and not pending_group_chat_ids:
        logger.info(
            "safety_video_rate_limited_nothing_pending",
            event_id=event_id,
            client_id=client_id,
        )
        # Nothing left to deliver — treat as handled so the caller does not
        # raise / re-download.
        return True

    s3 = get_s3_service()
    job_id = uuid.uuid4().hex
    staged: list[dict[str, str]] = []
    for filename, content in video_files:
        key = f"{_S3_STAGING_PREFIX}/{client_id}/{event_id}/{job_id}/{filename}"
        ok = s3.upload_file(content, key, "video/mp4")
        if not ok:
            logger.error(
                "safety_video_stage_upload_failed",
                event_id=event_id,
                s3_key=key,
                video_filename=filename,
            )
            continue
        staged.append({"filename": filename, "s3_key": key})

    if not staged:
        logger.error(
            "safety_video_stage_failed_no_objects",
            event_id=event_id,
            client_id=client_id,
        )
        return False

    countdown = max(int(retry_after or 0), _DEFAULT_RATE_LIMIT_COUNTDOWN)
    payload = {
        "client_id": client_id,
        "event_id": event_id,
        "integration_id": integration_id,
        "caption": caption,
        "pending_user_ids": pending_user_ids,
        "pending_group_chat_ids": pending_group_chat_ids,
        "staged_videos": staged,
    }

    try:
        import celery as _celery_mod

        celery_app = _celery_mod.current_app
        celery_app.send_task(
            "notifications.retry_safety_event_videos",
            args=[payload],
            countdown=countdown,
        )
    except Exception:
        logger.exception(
            "safety_video_retry_enqueue_failed",
            event_id=event_id,
            client_id=client_id,
            staged_count=len(staged),
        )
        return False

    logger.warning(
        "safety_video_staged_for_retry",
        event_id=event_id,
        client_id=client_id,
        staged_count=len(staged),
        pending_users=len(pending_user_ids),
        pending_groups=len(pending_group_chat_ids),
        countdown=countdown,
    )
    return True


def _cleanup_staged_videos(staged_videos: list[dict[str, str]]) -> None:
    """Best-effort delete of staged S3 objects after successful delivery."""
    from fleetmule_core.integrations.s3 import get_s3_service

    s3 = get_s3_service()
    for item in staged_videos:
        key = item.get("s3_key")
        if not key:
            continue
        try:
            s3.s3_client.delete_object(Bucket=s3.bucket_name, Key=key)
        except Exception:
            logger.warning(
                "safety_video_stage_cleanup_failed",
                s3_key=key,
                exc_info=True,
            )


async def _load_staged_videos(
    staged_videos: list[dict[str, str]],
) -> list[tuple[str, bytes]]:
    """Download previously staged video bytes from S3."""
    from fleetmule_core.integrations.s3 import get_s3_service

    s3 = get_s3_service()
    loaded: list[tuple[str, bytes]] = []
    for item in staged_videos:
        filename = item.get("filename") or "video.mp4"
        key = item.get("s3_key")
        if not key:
            continue
        content = s3.download_file(key)
        if content is None:
            logger.error(
                "safety_video_stage_download_failed",
                s3_key=key,
                video_filename=filename,
            )
            continue
        loaded.append((filename, content))
    return loaded


async def _retry_safety_event_videos(payload: dict[str, Any]) -> None:
    """Load staged videos from S3 and deliver to remaining Telegram targets."""
    from fleetmule_core.models.notification_preferences import (
        NotificationChannel,
        NotificationEventType,
    )
    from fleetmule_core.models.user import User
    from fleetmule_core.services.notification_preferences_service import (
        should_notify_user,
        user_has_role_for_event,
    )
    from sqlmodel import select

    from src.settings import settings

    client_id = int(payload["client_id"])
    event_id = int(payload["event_id"])
    staged_videos = list(payload.get("staged_videos") or [])
    pending_user_ids = list(payload.get("pending_user_ids") or [])
    pending_group_chat_ids = list(payload.get("pending_group_chat_ids") or [])
    caption = payload.get("caption") or ""

    video_files = await _load_staged_videos(staged_videos)
    if not video_files:
        logger.error(
            "safety_video_retry_no_staged_bytes",
            event_id=event_id,
            client_id=client_id,
        )
        return

    bot_token = settings.TELEGRAM_BOT_TOKEN.get_secret_value()
    if not bot_token:
        logger.warning(
            "safety_video_retry_skipped_no_bot_token",
            event_id=event_id,
        )
        return

    event_type = NotificationEventType.safety_event_created
    file_id_cache: dict[str, str] = {}

    async with get_async_db() as db:
        users: list[User] = []
        if pending_user_ids:
            user_result = await db.exec(
                select(User).where(
                    User.id.in_(pending_user_ids),
                    User.is_active.is_(True),
                )
            )
            users = list(user_result.all())

        still_pending_users = list(pending_user_ids)

        # Re-check the group destinations, the same way the loop below
        # re-checks each user's role and preference. Staged videos can sit in
        # S3 for minutes waiting out a rate limit, and a group disconnected
        # from the carrier in that window must not still receive the footage.
        # Filtering before ``still_pending_groups`` is derived also keeps a
        # dropped id out of the payload if a later send raises again.
        pending_group_chat_ids = await drop_unconnected_chat_ids(
            db,
            client_id,
            pending_group_chat_ids,
            event_id=event_id,
            delivery="safety_event_video_retry",
        )
        still_pending_groups = list(pending_group_chat_ids)

        for user in users:
            if not await user_has_role_for_event(db, user.id, client_id, event_type):
                if user.id in still_pending_users:
                    still_pending_users.remove(user.id)
                continue
            if not user.telegram_chat_id:
                if user.id in still_pending_users:
                    still_pending_users.remove(user.id)
                continue
            wants_telegram = await should_notify_user(
                db, user.id, event_type, NotificationChannel.telegram
            )
            if not wants_telegram:
                if user.id in still_pending_users:
                    still_pending_users.remove(user.id)
                continue
            try:
                await _send_telegram_with_video(
                    user,
                    video_files,
                    caption,
                    bot_token,
                    file_id_cache,
                )
            except TelegramRateLimitError:
                payload["pending_user_ids"] = still_pending_users
                payload["pending_group_chat_ids"] = still_pending_groups
                raise
            if user.id in still_pending_users:
                still_pending_users.remove(user.id)

        for chat_id in pending_group_chat_ids:
            try:
                await _send_videos_to_chat(
                    chat_id,
                    video_files,
                    caption,
                    bot_token,
                    file_id_cache,
                    automation_delivery=True,
                )
                if chat_id in still_pending_groups:
                    still_pending_groups.remove(chat_id)
            except TelegramRateLimitError:
                payload["pending_user_ids"] = still_pending_users
                payload["pending_group_chat_ids"] = still_pending_groups
                raise
            except Exception:
                logger.exception(
                    "safety_video_retry_group_failed",
                    chat_id=chat_id,
                    event_id=event_id,
                )
                if chat_id in still_pending_groups:
                    still_pending_groups.remove(chat_id)

    _cleanup_staged_videos(staged_videos)
    logger.info(
        "safety_video_retry_complete",
        event_id=event_id,
        client_id=client_id,
    )
