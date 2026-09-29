"""Build a carrier's document export zip, and sweep expired ones.

See ``src.services.document_export`` for what goes in the zip and why it is a
job. Every path out of ``build_document_export`` the worker survives leaves the
job ``succeeded`` or ``failed`` with a message the user can read, tells them so
with an in-app notification, and frees the export slot. A worker killed
outright does none of that; ``is_abandoned`` covers it.
"""

import tempfile
from datetime import UTC, datetime, timedelta
from typing import Any

import structlog
from celery.exceptions import SoftTimeLimitExceeded
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.notification import NotificationType, UserNotification
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission

from src.services import document_export as export
from src.services.chat.background_tasks import make_redis
from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()

TOO_LONG = (
    "The export took too long to build. Try again with fewer categories "
    "selected, or export each category separately."
)
TOO_LARGE = (
    "The selected files are larger than one download can hold "
    f"({export.MAX_EXPORT_BYTES // 1024**3} GB). Export fewer categories at a time."
)
NO_ACCESS = "You no longer have access to export these documents."
GENERIC = "The export could not be completed. Please try again."


class _AccessLostError(Exception):
    """The requester can no longer read what the export would hold."""


async def _collect(job: dict) -> tuple[list[export.ExportItem], str] | None:
    """The items to export and the carrier's name; None if access is gone.

    Permissions are asked again here rather than trusted from submission: the
    job can sit queued, and whatever it reads is handed to the requester.
    """
    categories = {export.ExportCategory(c) for c in job["categories"]}
    async with get_async_db() as db:
        user = await User.find(db, job["user_id"])
        client = await Client.find(db, job["client_id"])
        if (
            user is None
            or client is None
            or not user.is_active
            or client.deleted_at is not None
        ):
            return None
        if not await has_carrier_permission(db, user, client.id, "documents.view"):
            return None
        if await export.refused_categories(db, user, client.id, categories):
            return None
        items = await export.collect_items(db, client, user, categories)
        return items, client.name


async def _notify(job: dict, *, title: str, message: str) -> None:
    """Tell the requester how it ended; they have usually left the dialog.

    Best effort: the job record already says the same, so a notification that
    fails to save costs the nudge and nothing else.
    """
    try:
        async with get_async_db() as db:
            await UserNotification(
                user_id=job["user_id"],
                client_id=job["client_id"],
                type=NotificationType.system,
                title=title,
                message=message,
                action_url=(
                    f"/carriers/{job['client_id']}/compliance/documents?export=open"
                ),
            ).save(db)
    except Exception:
        logger.warning(
            "document_export_notification_failed",
            export_id=job["export_id"],
            exc_info=True,
        )


async def _fail(job: dict, error: str) -> None:
    redis = make_redis()
    try:
        current = await export.load_job(redis, job["export_id"])
        # The timeout can land after the zip was recorded as built — while the
        # notification saves — and a built export must not read as failed.
        if current is None or current.get("status") == export.STATUS_SUCCEEDED:
            return
        await export.update_job(
            redis,
            job["export_id"],
            status=export.STATUS_FAILED,
            error=error,
            finished_at=export.now_iso(),
        )
    finally:
        await redis.aclose()
    await _notify(job, title="Document export failed", message=error)


async def _release(export_id: str) -> None:
    redis = make_redis()
    try:
        await export.release_slot(redis, export_id)
    finally:
        await redis.aclose()


async def _load(export_id: str) -> dict | None:
    redis = make_redis()
    try:
        return await export.load_job(redis, export_id)
    finally:
        await redis.aclose()


async def build_export(export_id: str, s3_client: Any, bucket: str) -> None:
    """Build and upload one export, recording how it ended.

    Only a ``queued`` job is built. One already ``running`` belongs to the
    worker carrying it, or to one that died, which ``is_abandoned`` reports;
    one reported as abandoned has already been shown to its requester as
    failed, and its slot may belong to a newer export since.

    ``SoftTimeLimitExceeded`` is re-raised rather than recorded here: the
    signal can land while the loop waits on I/O, outside this coroutine, and
    then it arrives as a cancellation instead. The task wrapper is the one
    frame that sees it either way, so it records the timeout.
    """
    redis = make_redis()
    try:
        job = await export.load_job(redis, export_id)
        if job is None or export.as_reported(job)["status"] != export.STATUS_QUEUED:
            return
        log = logger.bind(export_id=export_id, client_id=job["client_id"])
        await export.update_job(
            redis,
            export_id,
            status=export.STATUS_RUNNING,
            started_at=export.now_iso(),
        )
        await export.renew_slot(redis)
        error = GENERIC
        try:
            collected = await _collect(job)
            if collected is None:
                raise _AccessLostError
            items, carrier_name = collected
            key = export.zip_s3_key(job["client_id"], export_id)
            filename = export.zip_filename(
                carrier_name, datetime.fromisoformat(job["created_at"])
            )
            # A real temporary file, not a spool: this is the whole archive.
            with tempfile.TemporaryFile() as out:
                result = export.build_zip(items, s3_client, bucket, out)
                out.seek(0)
                s3_client.upload_fileobj(
                    out,
                    bucket,
                    key,
                    ExtraArgs={
                        "ContentType": "application/zip",
                        "ServerSideEncryption": "AES256",
                    },
                )
        except SoftTimeLimitExceeded:
            raise
        except export.ExportTooLargeError:
            log.warning("document_export_too_large")
            error = TOO_LARGE
        except _AccessLostError:
            log.warning("document_export_access_lost")
            error = NO_ACCESS
        except Exception:
            log.exception("document_export_failed")
        else:
            log.info(
                "document_export_built",
                files=result.included,
                missing=len(result.missing),
                size_bytes=result.size_bytes,
            )
            await export.update_job(
                redis,
                export_id,
                status=export.STATUS_SUCCEEDED,
                finished_at=export.now_iso(),
                s3_key=key,
                filename=filename,
                file_count=result.included,
                missing_count=len(result.missing),
                size_bytes=result.size_bytes,
            )
            await _notify(
                job,
                title="Document export ready",
                message=f"{filename} is ready to download for the next 24 hours.",
            )
            return
    finally:
        await redis.aclose()
    await _fail(job, error)


@app.task(
    name="src.workers.tasks.document_export.build_document_export",
    soft_time_limit=export.SOFT_TIME_LIMIT_SECONDS,
    time_limit=export.HARD_TIME_LIMIT_SECONDS,
)
def build_document_export(export_id: str) -> None:
    job = run_async(_load(export_id))
    if job is None:
        logger.warning("document_export_job_missing", export_id=export_id)
        return
    s3 = get_s3_service()
    try:
        run_async(build_export(export_id, s3.s3_client, s3.bucket_name))
    except SoftTimeLimitExceeded:
        logger.warning(
            "document_export_timed_out",
            export_id=export_id,
            client_id=job["client_id"],
        )
        run_async(_fail(job, TOO_LONG))
    finally:
        run_async(_release(export_id))


@app.task(name="src.workers.tasks.document_export.sweep_document_exports")
def sweep_document_exports() -> int:
    """Delete export zips older than the retention window; returns the count."""
    s3 = get_s3_service()
    return sweep_exports(s3.s3_client, s3.bucket_name)


def sweep_exports(s3_client: Any, bucket: str) -> int:
    """Listed from S3 rather than from the job records: a job that expired or
    was lost still left its object behind, and the bucket is the one place
    that knows about every zip.
    """
    cutoff = datetime.now(UTC) - timedelta(seconds=export.RETENTION_SECONDS)
    stale: list[dict[str, str]] = []
    paginator = s3_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=export.S3_PREFIX):
        stale.extend(
            {"Key": obj["Key"]}
            for obj in page.get("Contents", [])
            if obj["LastModified"] < cutoff
        )
    for i in range(0, len(stale), 1000):
        s3_client.delete_objects(Bucket=bucket, Delete={"Objects": stale[i : i + 1000]})
    if stale:
        logger.info("document_exports_swept", deleted=len(stale))
    return len(stale)
