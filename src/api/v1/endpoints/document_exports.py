"""Carrier document export — one zip of every stored file, by category.

Mounted on its own untagged router: every route on ``documents.router`` is
tagged for the agent surface, and handing a model a link to a carrier's entire
document set is not a tool anyone has decided to give it. See
``src.services.document_export`` for what the zip holds and why it is a job.
"""

from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.models.user import User
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.document_export import DocumentExportCreate, DocumentExportRead
from src.services import document_export as export
from src.services.chat.background_tasks import make_redis

logger = structlog.get_logger(__name__)

router = APIRouter()

#: What a 429 asks the caller to wait. An export takes minutes, so a sooner
#: retry would only meet the same one.
_BUSY_RETRY_AFTER_SECONDS = 120


_NO_LONGER_PERMITTED = "You no longer have access to some of the files in this export."


async def _read(
    db: AsyncSession, user: User, job: dict[str, Any]
) -> DocumentExportRead:
    job = export.as_reported(job)
    download_url = None
    if job.get("status") == export.STATUS_SUCCEEDED:
        # Asked again at every read: a link is a read of every file in the
        # zip, and a permission lost since the build must stop it too.
        categories = {export.ExportCategory(c) for c in job.get("categories", [])}
        if await export.refused_categories(db, user, job["client_id"], categories):
            job = {**job, "status": export.STATUS_FAILED, "error": _NO_LONGER_PERMITTED}
    if job.get("status") == export.STATUS_SUCCEEDED and job.get("s3_key"):
        download_url = get_s3_service().get_presigned_download_url(
            job["s3_key"],
            expiration=export.DOWNLOAD_URL_TTL_SECONDS,
            filename=job.get("filename"),
        )
    return DocumentExportRead(
        **{k: v for k, v in job.items() if k in DocumentExportRead.model_fields},
        download_url=download_url,
    )


def _redis():
    try:
        return make_redis()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document export is unavailable right now.",
        ) from exc


def _busy(holder: dict[str, Any] | None, client_id: int) -> HTTPException:
    if holder is not None and holder.get("client_id") == client_id:
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "An export is already being prepared for this carrier. "
                "Wait for it to finish, then try again."
            ),
        )
    # Another carrier's, or one whose record is already gone. Says nothing
    # about whose: that the platform is busy is all the caller needs.
    return HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail="Another export is being prepared. Try again in a few minutes.",
        headers={"Retry-After": str(_BUSY_RETRY_AFTER_SECONDS)},
    )


@router.post(
    "",
    response_model=DocumentExportRead,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_carrier_permission("documents.view"))],
    operation_id="start_document_export",
)
async def start_document_export(
    data: DocumentExportCreate,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Start building a zip of the carrier's files in the chosen categories.

    Answers 202 with the export to poll. 403 names a category the caller may
    not read, 409 means this carrier's export is still being built and 429
    another carrier's, 413 that the selection is larger than one zip can hold,
    422 that it holds no files at all, 503 that it could not be queued.
    """
    categories = set(data.categories)
    client_id = client.id
    user_id = current_user.id

    # Every refusal that needs no slot comes first, so none of them takes the
    # platform's single export slot or queues anything.
    refused = await export.refused_categories(db, current_user, client_id, categories)
    if refused:
        names = ", ".join(export.CATEGORY_FOLDERS[c] for c in refused)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"You do not have access to export: {names}.",
        )
    file_count, recorded_bytes = await export.estimate(db, client_id, categories)
    if file_count == 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="There are no files in the selected categories.",
        )
    if recorded_bytes > export.MAX_EXPORT_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                "The selected files are larger than one download can hold. "
                "Export fewer categories at a time."
            ),
        )

    export_id = export.new_export_id()
    redis = _redis()
    try:
        try:
            await export.claim_slot(redis, export_id)
        except export.ExportBusyError as busy:
            raise _busy(busy.holder, client_id) from None
        job = {
            "export_id": export_id,
            "client_id": client_id,
            "user_id": user_id,
            "categories": sorted(c.value for c in categories),
            "status": export.STATUS_QUEUED,
            "created_at": export.now_iso(),
            "expected_file_count": file_count,
        }
        await export.save_job(redis, job)
        await redis.set(
            export.LATEST_KEY.format(client_id=client_id, user_id=user_id),
            export_id,
            ex=export.RETENTION_SECONDS,
        )
        try:
            from src.workers.tasks.document_export import build_document_export

            build_document_export.delay(export_id)
        except Exception:
            logger.exception(
                "document_export_enqueue_failed",
                export_id=export_id,
                client_id=client_id,
            )
            # Recorded, so reopening the dialog says why rather than showing a
            # build nobody is running.
            await export.update_job(
                redis,
                export_id,
                status=export.STATUS_FAILED,
                error="The export could not be started. Please try again.",
                finished_at=export.now_iso(),
            )
            await export.release_slot(redis, export_id)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The export could not be started. Please try again.",
            ) from None
        return await _read(db, current_user, job)
    finally:
        await redis.aclose()


@router.get(
    "/latest",
    response_model=DocumentExportRead | None,
    dependencies=[Depends(require_carrier_permission("documents.view"))],
    operation_id="get_latest_document_export",
)
async def get_latest_document_export(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """The caller's most recent export on this carrier, or null if none is kept."""
    redis = _redis()
    try:
        export_id = await redis.get(
            export.LATEST_KEY.format(client_id=client.id, user_id=current_user.id)
        )
        job = await export.load_job(redis, export_id) if export_id else None
    finally:
        await redis.aclose()
    if job is None or job.get("client_id") != client.id:
        return None
    return await _read(db, current_user, job)


@router.get(
    "/{export_id}",
    response_model=DocumentExportRead,
    dependencies=[Depends(require_carrier_permission("documents.view"))],
    operation_id="get_document_export",
)
async def get_document_export(
    export_id: str,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """One export's progress, with a fresh download link once it is built.

    Only the person who started it can see it: what it holds was checked
    against their permissions, not the caller's.
    """
    redis = _redis()
    try:
        job = await export.load_job(redis, export_id)
    finally:
        await redis.aclose()
    if (
        job is None
        or job.get("client_id") != client.id
        or job.get("user_id") != current_user.id
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Export not found. Finished exports are kept for 24 hours.",
        )
    return await _read(db, current_user, job)
