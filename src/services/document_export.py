"""Carrier document export — every stored file, by category, in one zip.

Files live in five unrelated stores: ``EntityDocument`` rows (drivers,
candidates, vehicles, inspections, the carrier itself), ``DisputeDocument``,
``IncidentAttachment``, ``ClaimEventAttachment`` and the final PDFs of signed
e-sign agreements. None of them carries a "category", so the categories a
carrier picks from are derived here, one or more stores to each.

Deliberately not exported: task and chat attachments (working files, not
records), generated binder PDFs (compiled from documents already exported),
document templates and billing receipts.

The zip is built by a Celery task and written to S3, not streamed from the
request: the web app authenticates with a bearer header, so the browser can
only receive a streamed response as an in-memory blob, and a whole carrier's
files are exactly the size at which that tab dies. The worker spools each file
to disk, and the browser downloads the finished object from a presigned URL.

Job state is Redis-only: it is small, short-lived and sits beside the broker
carrying the work (``make_redis`` below is the client both the API and the
worker use). The zip itself is removed by ``sweep_document_exports``.
"""

from __future__ import annotations

import csv
import io
import json
import os
import tempfile
import uuid
import zipfile
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import IO, Any

import structlog
from botocore.exceptions import ClientError
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.dispute import Dispute, DisputeDocument
from fleetmule_core.models.document import (
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignAgreementEntityType,
    EsignAgreementStatus,
    EsignArtifact,
    EsignArtifactType,
)
from fleetmule_core.models.fmcsa import FmcsaInspection
from fleetmule_core.models.incident import (
    ClaimEvent,
    ClaimEventAttachment,
    Incident,
    IncidentAttachment,
    IncidentClaim,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission
from redis.asyncio import Redis
from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col, select

from src.services.document_names import entity_names
from src.settings import get_settings
from src.utils.filenames import sanitize_s3_segment
from src.utils.s3_keys import (
    is_carrier_s3_key,
    may_download_document_key,
    names_other_carrier,
)
from src.utils.spreadsheet import neutralize_formula

logger = structlog.get_logger(__name__)


def make_redis() -> Redis:
    """Fresh async Redis client for job state. Caller must ``aclose()`` it."""
    url = get_settings().REDIS_URL
    if not url:
        # Both the submitting API and the worker reach this; failing with the
        # actual cause beats an opaque error from deep inside the URL parser.
        raise RuntimeError("REDIS_URL is not configured — document export needs it.")
    return Redis.from_url(
        url,
        decode_responses=True,
        socket_connect_timeout=5,
        socket_timeout=5,
    )


class ExportCategory(StrEnum):
    dq = "dq"
    vehicle = "vehicle"
    inspection = "inspection"
    company = "company"
    dispute = "dispute"
    incident = "incident"
    esign = "esign"


#: Every ``EntityType`` lands in exactly one category — a type missing here
#: would silently drop its files from "everything".
ENTITY_TYPE_CATEGORY: dict[EntityType, ExportCategory] = {
    # Candidates included: they are drivers earlier in the pipeline, and their
    # application paperwork is DQ file material.
    EntityType.driver: ExportCategory.dq,
    # No maintenance store holds files (work orders and DVIRs carry none), so
    # a vehicle's documents are the fleet's maintenance paperwork.
    EntityType.vehicle: ExportCategory.vehicle,
    EntityType.inspection: ExportCategory.inspection,
    EntityType.carrier: ExportCategory.company,
}

#: Top-level folder in the zip, one per category.
CATEGORY_FOLDERS: dict[ExportCategory, str] = {
    ExportCategory.dq: "DQ files",
    ExportCategory.vehicle: "Vehicle and maintenance files",
    ExportCategory.inspection: "Inspection files",
    ExportCategory.company: "Company files",
    ExportCategory.dispute: "Dispute files",
    ExportCategory.incident: "Incident and claim files",
    ExportCategory.esign: "Signed agreements",
}

#: Permission a category needs on top of ``documents.view`` — the one its
#: store's own read or download route asks for.
CATEGORY_EXTRA_PERMISSION: dict[ExportCategory, str] = {
    ExportCategory.dispute: "compliance.disputes.view",
    ExportCategory.incident: "incidents.view",
    ExportCategory.esign: "esign.manage",
}

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_SUCCEEDED = "succeeded"
STATUS_FAILED = "failed"
ACTIVE_STATUSES = (STATUS_QUEUED, STATUS_RUNNING)

JOB_KEY = "doc_export:job:{export_id}"
#: The one export being built, platform-wide. An export can hold a slot of the
#: default queue for up to the hard time limit, and in production that queue
#: is one worker task with two slots (fleetmule-infra, ``--concurrency=2``)
#: shared with notifications and the event relay, so a second concurrent export
#: would stall everything behind them. It also bounds the worker's disk to one
#: spooled archive.
ACTIVE_KEY = "doc_export:active"
#: The requester's most recent export on a carrier, so reopening the dialog
#: picks up a build still running rather than starting another.
LATEST_KEY = "doc_export:latest:{client_id}:{user_id}"

#: How long a finished zip stays downloadable. The job record lives as long,
#: counted from its last write — for a built zip, the upload — and the hourly
#: sweep removes the object at or after the same mark.
RETENTION_SECONDS = 24 * 3600

SOFT_TIME_LIMIT_SECONDS = 1500
HARD_TIME_LIMIT_SECONDS = 1800
#: The slot outlives the hard limit, so a worker killed outright frees it on
#: its own. Set on claim and again when the build starts, so time spent queued
#: is not taken out of the run.
ACTIVE_TTL_SECONDS = HARD_TIME_LIMIT_SECONDS + 300

#: Ceiling on the bytes one zip may hold, counted over the whole archive. The
#: worker spools it to local disk before upload — Fargate's default 20 GiB of
#: ephemeral storage, which fleetmule-infra does not raise and the image shares
#: — so this is what keeps one export from filling it.
MAX_EXPORT_BYTES = 10 * 1024**3

#: Download links are minted per status read and fetched at the moment of the
#: click, so they only need to outlive the start of the download. The zip holds
#: a carrier's entire document set; the link is a bearer capability.
DOWNLOAD_URL_TTL_SECONDS = 300

#: Every export zip sits under this prefix, which is what the sweeper lists.
S3_PREFIX = "document-exports/"

#: Files fetched ahead of the one being written. Most documents are small, so a
#: sequential export is bound by round trips; this many in flight keeps the
#: worker writing instead of waiting.
_PREFETCH = 8
_SPOOL_MAX_BYTES = 8 * 1024**2
_CHUNK_BYTES = 1024 * 1024


class ExportTooLargeError(Exception):
    """The selected files exceed ``MAX_EXPORT_BYTES``."""


class ExportBusyError(Exception):
    """Another export holds the slot; carries the export that does."""

    def __init__(self, holder: dict[str, Any] | None) -> None:
        super().__init__("an export is already being built")
        self.holder = holder


# ── Job store ────────────────────────────────────────────────────────────

ABANDONED = "The export did not finish. Please start it again."


def _age_seconds(stamp: str | None) -> float | None:
    if not stamp:
        return None
    return (datetime.now(UTC) - datetime.fromisoformat(stamp)).total_seconds()


def is_abandoned(job: dict[str, Any]) -> bool:
    """An active job no worker can still be carrying.

    Nothing else ends one: a message the broker lost never starts, and a worker
    killed outright never writes its failure. Left alone, either reads as
    "preparing" for the whole retention window. Running is measured from
    ``started_at`` and queued from ``created_at`` — the two moments the slot's
    lifetime is set from — so a job reads as over exactly when its slot frees.
    """
    status = job.get("status")
    if status == STATUS_RUNNING:
        age = _age_seconds(job.get("started_at") or job.get("created_at"))
    elif status == STATUS_QUEUED:
        age = _age_seconds(job.get("created_at"))
    else:
        return False
    return age is not None and age > ACTIVE_TTL_SECONDS


def as_reported(job: dict[str, Any]) -> dict[str, Any]:
    """The job as a reader should see it: an abandoned one has failed."""
    if is_abandoned(job):
        return {**job, "status": STATUS_FAILED, "error": ABANDONED}
    return job


def new_export_id() -> str:
    return uuid.uuid4().hex


async def load_job(redis: Redis, export_id: str) -> dict[str, Any] | None:
    raw = await redis.get(JOB_KEY.format(export_id=export_id))
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        logger.warning("document_export_job_unreadable", export_id=export_id)
        return None


async def save_job(redis: Redis, job: dict[str, Any]) -> None:
    await redis.set(
        JOB_KEY.format(export_id=job["export_id"]),
        json.dumps(job),
        ex=RETENTION_SECONDS,
    )


async def update_job(
    redis: Redis, export_id: str, **fields: Any
) -> dict[str, Any] | None:
    """Merge *fields* into the stored job.

    Read-modify-write without a lock, which is safe because a job has one
    writer at a time: the submitting request until it has queued the job, then
    the one worker building it.
    """
    job = await load_job(redis, export_id)
    if job is None:
        return None
    job.update(fields)
    await save_job(redis, job)
    return job


async def claim_slot(redis: Redis, export_id: str) -> None:
    """Take the platform's export slot, or raise ``ExportBusyError``.

    ``SET NX`` alone, with no takeover of a slot that looks stale: its TTL
    frees it at the same moment ``is_abandoned`` starts reporting the job that
    held it as failed, so there is nothing a takeover would recover early — and
    a read-then-delete takeover is a race two submitters can both win.
    """
    if await redis.set(ACTIVE_KEY, export_id, ex=ACTIVE_TTL_SECONDS, nx=True):
        return
    holder_id = await redis.get(ACTIVE_KEY)
    raise ExportBusyError(await load_job(redis, holder_id) if holder_id else None)


async def renew_slot(redis: Redis) -> None:
    await redis.expire(ACTIVE_KEY, ACTIVE_TTL_SECONDS)


async def release_slot(redis: Redis, export_id: str) -> None:
    """Free the slot only if this export still holds it."""
    if await redis.get(ACTIVE_KEY) == export_id:
        await redis.delete(ACTIVE_KEY)


# ── What goes in the zip ─────────────────────────────────────────────────


@dataclass
class ExportItem:
    category: ExportCategory
    s3_key: str
    filename: str
    entity_label: str | None
    document_type: str
    #: Which row the file came from, for logs — never the key, which carries
    #: people's names.
    source: str = ""
    status: str | None = None
    issue_date: date | None = None
    expiry_date: date | None = None
    uploaded_at: datetime | None = None
    size_bytes: int = 0
    path: str = ""


@dataclass
class ExportResult:
    included: int = 0
    missing: list[ExportItem] = field(default_factory=list)
    size_bytes: int = 0


def _entity_types_for(categories: set[ExportCategory]) -> list[EntityType]:
    return [et for et, cat in ENTITY_TYPE_CATEGORY.items() if cat in categories]


async def refused_categories(
    db: AsyncSession, user: User, client_id: int, categories: set[ExportCategory]
) -> list[ExportCategory]:
    """Categories *user* may not export, beyond what ``documents.view`` covers."""
    refused = []
    for category in sorted(categories):
        perm = CATEGORY_EXTRA_PERMISSION.get(category)
        if perm and not await has_carrier_permission(db, user, client_id, perm):
            refused.append(category)
    return refused


# One statement per store, shared by the estimate and the collection so the two
# cannot disagree about what a category holds.


def _entity_files(client_id: int, entity_types: list[EntityType]):
    return (
        select(EntityDocument, EntityDocumentFile)
        .join(
            EntityDocumentFile,
            EntityDocumentFile.document_id == EntityDocument.id,  # type: ignore[arg-type]
        )
        .where(
            EntityDocument.client_id == client_id,
            col(EntityDocument.entity_type).in_(entity_types),
        )
    )


def _dispute_files(client_id: int):
    return (
        select(Dispute, DisputeDocument)
        .join(DisputeDocument, DisputeDocument.dispute_id == Dispute.id)  # type: ignore[arg-type]
        .where(Dispute.client_id == client_id)
    )


def _incident_files(client_id: int):
    return (
        select(Incident, IncidentAttachment)
        .join(IncidentAttachment, IncidentAttachment.incident_id == Incident.id)  # type: ignore[arg-type]
        .where(Incident.client_id == client_id)
    )


def _claim_files(client_id: int):
    return (
        select(Incident, ClaimEventAttachment)
        .join(IncidentClaim, IncidentClaim.incident_id == Incident.id)  # type: ignore[arg-type]
        .join(ClaimEvent, ClaimEvent.claim_id == IncidentClaim.id)  # type: ignore[arg-type]
        .join(ClaimEventAttachment, ClaimEventAttachment.event_id == ClaimEvent.id)  # type: ignore[arg-type]
        .where(
            Incident.client_id == client_id,
            col(ClaimEventAttachment.s3_key).is_not(None),
        )
    )


def _signed_agreements(client_id: int):
    # Completed only: a pending, partially signed or voided agreement has no
    # final PDF, and the audit-log artifact is the e-sign trail, not a document.
    return (
        select(EsignAgreement, EsignArtifact)
        .join(EsignArtifact, EsignArtifact.agreement_id == EsignAgreement.id)  # type: ignore[arg-type]
        .where(
            EsignAgreement.client_id == client_id,
            EsignAgreement.status == EsignAgreementStatus.completed,
            EsignArtifact.type == EsignArtifactType.final_pdf,
        )
    )


async def _count(db: AsyncSession, stmt, size_column) -> tuple[int, int]:
    sub = stmt.with_only_columns(size_column).subquery()
    row = (
        await db.exec(
            select(func.count(), func.coalesce(func.sum(sub.c[0]), 0)).select_from(sub)
        )
    ).one()
    # PostgreSQL sums a bigint column as numeric, which arrives as a Decimal.
    return int(row[0]), int(row[1])


async def estimate(
    db: AsyncSession, client_id: int, categories: set[ExportCategory]
) -> tuple[int, int]:
    """(file count, recorded bytes) the categories would export, at most.

    An upper bound on both. Recorded bytes undercount — older rows carry
    ``size_bytes = 0`` — so the worker enforces the ceiling on what it actually
    wrote; this only refuses early the exports already known to be over it. The
    count can overcount by the signed agreements also filed as documents, which
    the collection leaves out once.
    """
    counts: list[tuple[int, int]] = []
    entity_types = _entity_types_for(categories)
    if entity_types:
        counts.append(
            await _count(
                db,
                _entity_files(client_id, entity_types),
                EntityDocumentFile.size_bytes,
            )
        )
    if ExportCategory.dispute in categories:
        counts.append(
            await _count(db, _dispute_files(client_id), DisputeDocument.size_bytes)
        )
    if ExportCategory.incident in categories:
        counts.append(
            await _count(db, _incident_files(client_id), IncidentAttachment.size_bytes)
        )
        counts.append(
            await _count(db, _claim_files(client_id), ClaimEventAttachment.size_bytes)
        )
    if ExportCategory.esign in categories:
        counts.append(
            await _count(db, _signed_agreements(client_id), EsignArtifact.size_bytes)
        )
    return sum(c[0] for c in counts), sum(c[1] for c in counts)


def _label(name: str | None, kind: str, entity_id: int) -> str:
    # The id rides along with the name: two drivers can share one, and their
    # files must not merge into a single folder.
    return f"{name} (#{entity_id})" if name else f"{kind} #{entity_id}"


def _humanize(value: str) -> str:
    return value.replace("_", " ").capitalize()


async def _driver_names(
    db: AsyncSession, client: Client, user: User, ids: set[int]
) -> dict[int, str]:
    return await entity_names(db, client, user, EntityType.driver, sorted(ids))


async def _inspection_labels(
    db: AsyncSession, client: Client, user: User, ids: set[int]
) -> dict[int, str]:
    """Date and report number, led by the driver's name when one is linked.

    Inspections are uploaded from each driver's page, so a carrier looking for
    one driver's reports finds them together.
    """
    if not ids:
        return {}
    rows = (
        await db.exec(
            select(
                FmcsaInspection.id,
                FmcsaInspection.inspection_date,
                FmcsaInspection.report_number,
                FmcsaInspection.driver_id,
            ).where(
                FmcsaInspection.client_id == client.id,
                col(FmcsaInspection.id).in_(sorted(ids)),
            )
        )
    ).all()
    drivers = await _driver_names(
        db, client, user, {r.driver_id for r in rows if r.driver_id is not None}
    )
    labels = {}
    for r in rows:
        base = f"{r.inspection_date.isoformat()} {r.report_number}"
        driver = drivers.get(r.driver_id) if r.driver_id is not None else None
        labels[r.id] = f"{driver} - {base}" if driver else base
    return labels


def _as_date(value: datetime | date | None) -> date | None:
    return value.date() if isinstance(value, datetime) else value


async def _collect_entity_documents(
    db: AsyncSession, client: Client, user: User, entity_types: list[EntityType]
) -> list[ExportItem]:
    rows = (
        await db.exec(
            _entity_files(client.id, entity_types).order_by(
                EntityDocument.entity_type,
                EntityDocument.entity_id,
                EntityDocument.document_type,
                EntityDocumentFile.id,
            )
        )
    ).all()

    ids_by_type: dict[EntityType, set[int]] = {}
    for doc, _ in rows:
        if doc.entity_id is not None:
            ids_by_type.setdefault(EntityType(doc.entity_type), set()).add(
                doc.entity_id
            )
    labels: dict[EntityType, dict[int, str]] = {}
    for et, ids in ids_by_type.items():
        if et == EntityType.inspection:
            labels[et] = await _inspection_labels(db, client, user, ids)
        else:
            # Same name rules as the counts endpoint, including withholding
            # unit numbers from a caller without fleet access.
            labels[et] = await entity_names(db, client, user, et, sorted(ids))

    items = []
    for doc, f in rows:
        et = EntityType(doc.entity_type)
        if et == EntityType.carrier:
            entity_label = None
        elif doc.entity_id is None:
            entity_label = "Unassigned"
        else:
            kind = _humanize(et.value)
            entity_label = _label(
                labels.get(et, {}).get(doc.entity_id), kind, doc.entity_id
            )
        items.append(
            ExportItem(
                category=ENTITY_TYPE_CATEGORY[et],
                s3_key=f.s3_key,
                filename=f.filename,
                entity_label=entity_label,
                document_type=doc.document_type,
                source=f"entity_document_file:{f.id}",
                status=_humanize(getattr(doc.status, "value", doc.status)),
                issue_date=_as_date(doc.issue_date),
                expiry_date=_as_date(doc.expiry_date),
                uploaded_at=f.uploaded_at,
                size_bytes=f.size_bytes or 0,
            )
        )
    return items


async def _collect_disputes(db: AsyncSession, client: Client) -> list[ExportItem]:
    rows = (
        await db.exec(
            _dispute_files(client.id).order_by(Dispute.id, DisputeDocument.id)
        )
    ).all()
    items = []
    for dispute, d in rows:
        detail = " ".join(
            p for p in (dispute.violation_code, dispute.inspection_report_number) if p
        )
        items.append(
            ExportItem(
                category=ExportCategory.dispute,
                s3_key=d.s3_key,
                filename=d.filename,
                entity_label=_label(
                    f"Dispute {detail}" if detail else None, "Dispute", dispute.id
                ),
                document_type="Lawyer documents" if d.is_lawyer_doc else "",
                source=f"dispute_document:{d.id}",
                uploaded_at=d.created_at,
                size_bytes=d.size_bytes or 0,
            )
        )
    return items


def _incident_label(incident: Incident) -> str:
    return _label(
        f"{incident.incident_datetime:%Y-%m-%d} {incident.incident_number}",
        "Incident",
        incident.id,
    )


async def _collect_incidents(db: AsyncSession, client: Client) -> list[ExportItem]:
    items = []
    rows = (
        await db.exec(
            _incident_files(client.id).order_by(Incident.id, IncidentAttachment.id)
        )
    ).all()
    for incident, a in rows:
        # The scope says which part of the incident the file is evidence for;
        # humanized rather than mapped, so a scope added later still lands.
        scope = getattr(a.scope, "value", a.scope)
        items.append(
            ExportItem(
                category=ExportCategory.incident,
                s3_key=a.s3_key,
                filename=a.filename,
                entity_label=_incident_label(incident),
                document_type="" if scope == "incident" else _humanize(scope),
                source=f"incident_attachment:{a.id}",
                uploaded_at=a.uploaded_at,
                size_bytes=a.size_bytes or 0,
            )
        )
    rows = (
        await db.exec(
            _claim_files(client.id).order_by(Incident.id, ClaimEventAttachment.id)
        )
    ).all()
    for incident, a in rows:
        items.append(
            ExportItem(
                category=ExportCategory.incident,
                s3_key=a.s3_key,
                filename=a.filename,
                entity_label=_incident_label(incident),
                document_type="Claim",
                source=f"claim_event_attachment:{a.id}",
                uploaded_at=a.created_at,
                size_bytes=a.size_bytes or 0,
            )
        )
    return items


async def _collect_signed_agreements(
    db: AsyncSession, client: Client, user: User, already: set[str]
) -> list[ExportItem]:
    """Final PDFs of completed agreements, less those in *already*.

    Linking an agreement to a record files its final PDF as a document under the
    same key, so an export that also holds that record's category already has
    it. One that does not still gets it here.
    """
    rows = (
        await db.exec(
            _signed_agreements(client.id).order_by(
                EsignAgreement.entity_type, EsignAgreement.entity_id, EsignAgreement.id
            )
        )
    ).all()
    rows = [(ag, art) for ag, art in rows if art.s3_key not in already]
    people = {
        ag.entity_id
        for ag, _ in rows
        if ag.entity_type == EsignAgreementEntityType.driver
    }
    names = await _driver_names(db, client, user, people)
    items = []
    for ag, art in rows:
        if ag.entity_type == EsignAgreementEntityType.driver:
            label = _label(names.get(ag.entity_id), "Driver", ag.entity_id)
        else:
            et = getattr(ag.entity_type, "value", ag.entity_type)
            label = _label(None, _humanize(et), ag.entity_id)
        items.append(
            ExportItem(
                category=ExportCategory.esign,
                s3_key=art.s3_key,
                filename=art.filename or f"agreement-{ag.uuid}.pdf",
                entity_label=label,
                document_type=ag.name or "",
                source=f"esign_artifact:{art.id}",
                status="Signed",
                uploaded_at=ag.completed_at,
                size_bytes=art.size_bytes or 0,
            )
        )
    return items


async def collect_items(
    db: AsyncSession,
    client: Client,
    user: User,
    categories: set[ExportCategory],
) -> list[ExportItem]:
    """Every stored file in *categories* for *client*, with its path in the zip."""
    items: list[ExportItem] = []
    entity_types = _entity_types_for(categories)
    if entity_types:
        items += await _collect_entity_documents(db, client, user, entity_types)
    if ExportCategory.dispute in categories:
        items += await _collect_disputes(db, client)
    if ExportCategory.incident in categories:
        items += await _collect_incidents(db, client)
    if ExportCategory.esign in categories:
        items += await _collect_signed_agreements(
            db, client, user, {i.s3_key for i in items}
        )
    # Document-file and claim-attachment keys were taken from request bodies
    # before those were checked, so a stored one can name another carrier's
    # object. Each is held to the rule its own download route applies; the
    # other sources refuse a key that provably names another carrier.
    items = [i for i in items if await _exportable(db, i, client.id)]
    assign_paths(items)
    return items


async def _exportable(db: AsyncSession, item: ExportItem, client_id: int) -> bool:
    if item.source.startswith("entity_document_file:"):
        return await may_download_document_key(db, item.s3_key, client_id)
    if item.source.startswith("claim_event_attachment:"):
        return is_carrier_s3_key(item.s3_key, client_id)
    return not names_other_carrier(item.s3_key, client_id)


#: Per path segment. Windows refuses to extract past 260 characters in all,
#: and four segments of this stay well inside it wherever the zip is unpacked.
_MAX_SEGMENT = 60

#: Names Windows will not create, whatever the extension ("CON.pdf" included).
_WINDOWS_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


def _not_reserved(stem: str) -> str:
    return f"_{stem}" if stem.upper() in _WINDOWS_RESERVED else stem


def _segment(value: str, fallback: str) -> str:
    # A slash inside a name ("Unit 12/B") is part of the name, not a path:
    # sanitize_s3_segment would keep only what follows it.
    cleaned = sanitize_s3_segment(
        value.replace("/", "-").replace("\\", "-"), fallback=fallback
    )
    return _not_reserved(cleaned[:_MAX_SEGMENT].rstrip(". ") or fallback)


def _filename(value: str) -> str:
    # A stored filename is a basename already; any path in it is stripped.
    name = sanitize_s3_segment(value, fallback="file")
    stem, ext = os.path.splitext(name)
    if len(ext) > 10:  # not an extension, just a dot in a long name
        stem, ext = name, ""
    stem = stem[: _MAX_SEGMENT - len(ext)].rstrip(". ") or "file"
    return _not_reserved(stem) + ext


def assign_paths(items: list[ExportItem]) -> None:
    """Give each item a unique, traversal-safe path inside the zip."""
    taken: set[str] = set()
    for item in items:
        segments = [CATEGORY_FOLDERS[item.category]]
        if item.entity_label:
            segments.append(_segment(item.entity_label, "Unnamed"))
        if item.document_type:
            segments.append(_segment(item.document_type, "Other"))
        name = _filename(item.filename)
        stem, ext = os.path.splitext(name)
        candidate = "/".join([*segments, name])
        n = 2
        # Compared case-insensitively: Windows and macOS extract "CDL.pdf" and
        # "cdl.pdf" onto one file, the second overwriting the first.
        while candidate.lower() in taken:
            candidate = "/".join([*segments, f"{stem} ({n}){ext}"])
            n += 1
        taken.add(candidate.lower())
        item.path = candidate


# ── Building the archive ─────────────────────────────────────────────────


def _is_missing(exc: ClientError) -> bool:
    code = str(exc.response.get("Error", {}).get("Code", ""))
    return code in ("404", "NoSuchKey", "NotFound")


def _cell(value: str) -> str:
    # Filenames, names and document types are whatever somebody typed.
    return neutralize_formula(value)


def _iso(value: date | None) -> str:
    return value.isoformat() if value else ""


def _index_csv(items: list[ExportItem], missing: list[ExportItem]) -> bytes:
    missing_ids = {id(m) for m in missing}
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Path",
            "Category",
            "Belongs to",
            "Document type",
            "Status",
            "Issue date",
            "Expiry date",
            "Uploaded (UTC)",
            "Included",
        ]
    )
    for item in items:
        writer.writerow(
            [
                _cell(item.path),
                CATEGORY_FOLDERS[item.category],
                _cell(item.entity_label or ""),
                _cell(item.document_type),
                item.status or "",
                _iso(item.issue_date),
                _iso(item.expiry_date),
                f"{item.uploaded_at:%Y-%m-%d %H:%M}" if item.uploaded_at else "",
                "No - file missing from storage" if id(item) in missing_ids else "Yes",
            ]
        )
    return buf.getvalue().encode("utf-8-sig")  # BOM so Excel reads UTF-8


def _fetch(s3_client: Any, bucket: str, key: str) -> IO[bytes] | None:
    """The object's bytes in a spool, or None when storage has no such object.

    One GET, where ``download_fileobj`` would HEAD first: the round trip, not
    the bytes, is what a carrier's thousands of small files cost.
    """
    try:
        body = s3_client.get_object(Bucket=bucket, Key=key)["Body"]
    except ClientError as exc:
        if _is_missing(exc):
            return None
        raise
    spool = tempfile.SpooledTemporaryFile(max_size=_SPOOL_MAX_BYTES)
    try:
        for chunk in body.iter_chunks(_CHUNK_BYTES):
            spool.write(chunk)
    except BaseException:
        spool.close()
        raise
    finally:
        body.close()
    spool.seek(0)
    return spool


def _prefetched(
    items: list[ExportItem], s3_client: Any, bucket: str
) -> Iterator[tuple[ExportItem, IO[bytes] | None]]:
    """*items* with their bytes, in order, fetched ``_PREFETCH`` at a time."""
    pool = ThreadPoolExecutor(max_workers=_PREFETCH)
    window: list[tuple[ExportItem, Future]] = []
    pending = iter(items)
    try:
        for item in pending:
            window.append((item, pool.submit(_fetch, s3_client, bucket, item.s3_key)))
            if len(window) >= _PREFETCH:
                break
        while window:
            item, future = window.pop(0)
            nxt = next(pending, None)
            if nxt is not None:
                window.append((nxt, pool.submit(_fetch, s3_client, bucket, nxt.s3_key)))
            yield item, future.result()
    finally:
        # A timeout or an error stops here with fetches still in flight: drop
        # what has not started, and close what already arrived.
        pool.shutdown(wait=False, cancel_futures=True)
        for _, future in window:
            # A cancelled future raises from exception(), which would replace
            # the error that brought us here.
            if future.done() and not future.cancelled() and not future.exception():
                spool = future.result()
                if spool is not None:
                    spool.close()


def build_zip(
    items: list[ExportItem],
    s3_client: Any,
    bucket: str,
    out: IO[bytes],
    *,
    max_bytes: int = MAX_EXPORT_BYTES,
) -> ExportResult:
    """Write *items* into a zip on *out*; blocking, call from a worker.

    Each file is fetched whole before its entry is opened, so a read failing
    halfway never leaves a truncated file in the archive. A file absent from
    storage is listed in ``index.csv`` as not included rather than failing the
    export — the customer still gets everything else. Any other storage error
    fails it: a zip quietly missing files for a transient reason is worse than
    a retry.
    """
    result = ExportResult()
    # Stored, not deflated: nearly everything here is a PDF or an image, which
    # are already compressed, and deflating gigabytes of them buys nothing
    # but worker time.
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as zf:
        # Closed on the way out, so an error or a timeout mid-archive stops
        # the fetches still in flight instead of leaving them to the GC.
        with closing(_prefetched(items, s3_client, bucket)) as fetched:
            for item, spool in fetched:
                if spool is None:
                    logger.warning(
                        "document_export_file_missing",
                        source=item.source,
                        category=item.category.value,
                    )
                    result.missing.append(item)
                    continue
                with spool:
                    size = spool.seek(0, os.SEEK_END)
                    if result.size_bytes + size > max_bytes:
                        raise ExportTooLargeError
                    spool.seek(0)
                    with zf.open(item.path, "w", force_zip64=True) as entry:
                        while chunk := spool.read(_CHUNK_BYTES):
                            entry.write(chunk)
                result.size_bytes += size
                result.included += 1
        zf.writestr("index.csv", _index_csv(items, result.missing))
    return result


def zip_filename(carrier_name: str, created_at: datetime) -> str:
    # ASCII only: it becomes the Content-Disposition of a presigned URL.
    base = _segment(carrier_name, "carrier").encode("ascii", "ignore").decode()
    return f"{base.strip() or 'carrier'} documents {created_at:%Y-%m-%d}.zip"


def zip_s3_key(client_id: int, export_id: str) -> str:
    return f"{S3_PREFIX}{client_id}/{export_id}.zip"


def now_iso() -> str:
    return datetime.now(UTC).isoformat()
