"""Truck binder — carrier-facing endpoints.

Mounted at ``/carriers/{client_id}/binder``.  Seven things live here:

* the composed binder for one tractor, and its merged PDF
* minting, listing, and revoking the expiring share links
* the QR — the bare code and the printable in-cab card it sits on
* the fleet readiness view a manager works from
* the per-carrier settings block: which types form a binder, and the cover page
* per-truck document management — switch a type on or off for one unit or
  forty, and upload the file that fills it, for one truck or for a batch
* ``deliver_driver_binder`` — the one call behind the 3 a.m. Molly flow

That last one is the reason several of these carry ``agent:*`` tags.  Molly's
tool surface is generated from this app's OpenAPI operation ids, so a route
without such a tag is invisible to her; the delivery endpoint is deliberately
one call that returns the composed binder, the share link, S3 keys for the
merged PDF and the QR, and a ready-written sentence about gaps — because a
driver at a scale house should not be waiting on a model to chain four tool
calls together.

Two routers. ``router`` carries the ``agent:*`` tags and is what Molly sees.
``internal_router`` carries none, which is this codebase's mechanism for keeping
a handler off the MCP tool surface — revoking a link an inspector may be
holding, and rewriting a carrier's binder policy, are human decisions, and a
permission gate alone would not stop a model from *attempting* them.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from io import BytesIO
from typing import Any
from uuid import uuid4

import structlog
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from fleetmule_core.constants.required_documents import (
    global_display_name,
    is_global_doc_type,
    match_document_type,
    normalize_doc_type,
    resolve_effective_required_types,
)
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.models.binder import BinderShareChannel, BinderShareLink
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.driver import Driver, Vehicle, VehicleType
from fleetmule_core.schemas.truck_binder import (
    BINDER_LAYERS,
    MAX_SHARE_TTL_HOURS,
    MIN_SHARE_TTL_HOURS,
    SETTINGS_KEY,
    BinderCoverPage,
    BinderDocumentRule,
    TruckBinderSettings,
)
from fleetmule_core.services.binder import (
    ShareLinksDisabled,
    binder_for_link,
    binder_payload,
    binder_slots,
    build_qr_card_pdf,
    carrier_required_types,
    compose_binder,
    configurable_types_by_layer,
    cover_logo_key,
    cover_payload,
    create_share_link,
    delivery_summary,
    driver_binder_types,
    ensure_binder_pdf_stored,
    fetch_cover_logo,
    fleet_readiness,
    gap_sentence,
    list_share_links,
    list_views,
    notify_binder_gaps,
    resolve_binder_settings,
    resolve_driver_vehicles,
    resolve_primary_driver,
    revoke_all_for_vehicle,
    revoke_share_link,
    seed_rules,
    set_toggle,
    set_toggles_bulk,
    store_qr_card,
    store_share_qr,
    vehicle_required_types,
)
from fleetmule_core.services.binder.readiness import UnknownBinderDocumentType
from sqlmodel import select
from starlette.responses import StreamingResponse

from src.api.agent_action import agent_action, agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser, VehicleDep
from src.deps.rbac import require_carrier_permission
from src.schemas.binder import (
    BinderBulkToggleResult,
    BinderBulkUploadResult,
    BinderDeliveryRead,
    BinderDocumentDeliveryRead,
    BinderDocumentToggleBulkUpdate,
    BinderDocumentToggleUpdate,
    BinderDocumentUploadResult,
    BinderQrCardRead,
    BinderRead,
    BinderSettingsRead,
    BinderSettingsUpdate,
    BinderVehicleDocumentsRead,
    FleetReadinessRead,
    ShareLinkCreate,
    ShareLinkDetailRead,
    ShareLinkMintRead,
    ShareLinkRead,
)
from src.services import binder_service
from src.services.compliance_rescan import dispatch_compliance_rescan
from src.utils.filenames import (
    resolve_content_type,
    sanitize_filename,
    sanitize_s3_segment,
    storage_headers,
)

router = APIRouter()
#: Off the agent tool surface — see the module docstring.
internal_router = APIRouter()
logger = structlog.get_logger()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_tractor(vehicle: Vehicle) -> None:
    """A binder is composed for a power unit.

    A trailer has its own documents but no driver, no carrier-level layer worth
    showing on its own, and nothing an officer asks for at a stop — so pointing
    a binder at one is a caller mistake worth naming rather than a degenerate
    composition worth serving.
    """
    if vehicle.type == VehicleType.trailer:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "A binder is composed for a tractor. This unit is a trailer — "
                "its documents appear in the binder of the truck it is linked to."
            ),
        )


def _user_label(user: CurrentUser) -> str:
    """Display name captured at mint time.

    Snapshotted onto the link rather than joined at read time so the audit list
    still reads "Generated by R. Ramirez" after the account is gone.
    """
    name = f"{user.first_name or ''} {user.last_name or ''}".strip()
    return name or (user.email or "").strip() or f"User {user.id}"


def _share_payload(link: BinderShareLink, *, unit_number: str | None = None) -> dict:
    """The audit view of a link — no token, no URL.

    The token is a bearer credential for the whole binder, so it is added by
    :func:`_mint_payload` on the responses that are allowed to carry it rather
    than emitted here and trimmed off again by a response model. A route that
    forgets its schema then leaks nothing.
    """
    snapshot = link.snapshot or {}
    return {
        "id": link.id,
        "vehicle_id": link.vehicle_id,
        "unit_number": unit_number
        or (snapshot.get("identity") or {}).get("unit_number"),
        "channel": link.channel.value
        if hasattr(link.channel, "value")
        else str(link.channel),
        "created_at": link.created_at,
        "created_by_label": link.created_by_label,
        "expires_at": link.expires_at,
        "revoked_at": link.revoked_at,
        "is_live": link.is_live(),
        "view_count": link.view_count or 0,
        "last_viewed_at": link.last_viewed_at,
        "document_count": len(
            [d for s in snapshot.get("sections", []) for d in s.get("documents", [])]
        ),
        "gap_count": len(snapshot.get("gaps", [])),
    }


def _mint_payload(link: BinderShareLink, *, unit_number: str | None = None) -> dict:
    """The audit view plus the credential, for the caller that just minted it."""
    return {
        **_share_payload(link, unit_number=unit_number),
        "token": link.token,
        "url": binder_service.share_url(link.token),
    }


def _resolve_channel(
    raw: str | None, *, default: BinderShareChannel
) -> BinderShareChannel:
    if not raw:
        return default
    try:
        return BinderShareChannel(raw)
    except ValueError:
        # An unknown channel is a caller bug, not a reason to refuse a driver a
        # binder — record it as the surface they actually authenticated on.
        logger.warning("binder_share_unknown_channel", channel=raw)
        return default


async def _get_link(
    db: AsyncSessionDep, *, client_id: int, share_id: int
) -> BinderShareLink:
    link = await BinderShareLink.find(db, share_id)
    if link is None or link.client_id != client_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Share link not found"
        )
    return link


#: Image types accepted as a cover logo, mapped to the extension the object is
#: stored under. Deliberately short: this file is rendered into a PDF by
#: reportlab and into an ``<img>`` on a page a stranger opens, and SVG is markup.
_LOGO_MIMES = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/webp": "webp",
}

#: A logo is drawn at half an inch on the card and about 64px on the cover.
#: Anything past this is a full-resolution asset somebody dragged in by mistake,
#: and it would be downloaded by every inspector who opens a binder.
_MAX_LOGO_BYTES = 512 * 1024

#: Same ceiling the documents router enforces, restated rather than imported so
#: this route's limit does not silently change with an unrelated one.
_MAX_DOCUMENT_BYTES = 25 * 1024 * 1024


def _logo_mime(key: str | None) -> str:
    """MIME for a stored logo, derived from the key this app chose."""
    if key and key.endswith(".jpg"):
        return "image/jpeg"
    if key and key.endswith(".webp"):
        return "image/webp"
    return "image/png"


def _settings_payload(client: Carrier) -> dict:
    """Settings as the configuration screen reads them.

    The stored block holds only what a carrier has *decided*; this adds what
    those decisions are about — the required-document types themselves — so the
    screen renders the binder rather than an edit log of it.
    """
    settings = resolve_binder_settings(client.settings)
    types_by_layer = configurable_types_by_layer(client)
    required_keys = {
        (layer, normalize_doc_type(t))
        for layer, types in types_by_layer.items()
        for t in types
    }

    return {
        "share_ttl_hours": settings.share_ttl_hours,
        "include_driver_documents": settings.include_driver_documents,
        "allow_share_links": settings.allow_share_links,
        "documents": [
            {
                "document_type": rule.document_type,
                "layer": rule.layer,
                "enabled": rule.enabled,
                "display_name": (
                    global_display_name(rule.document_type)
                    if is_global_doc_type(rule.document_type)
                    else rule.document_type
                ),
                "is_required": (rule.layer, normalize_doc_type(rule.document_type))
                in required_keys,
            }
            for rule in seed_rules(types_by_layer, settings)
        ],
        "cover_page": {
            **settings.cover_page.model_dump(exclude={"logo_s3_key"}),
            "has_logo": bool(settings.cover_page.logo_s3_key),
        },
    }


#: MIME types safe to hand a browser inline. Mirrors the public router's list
#: and exists for the same reason: carrier-supplied markup rendered inline on
#: our own origin is stored XSS.
_INLINE_SAFE = frozenset(
    {
        "application/pdf",
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/gif",
        "image/webp",
    }
)


def _parse_id_list(raw: str) -> list[int]:
    """Comma-separated vehicle ids from a multipart form field.

    Order-preserving and de-duplicated, so a manager who selected the same unit
    twice gets one document rather than two, and the per-truck result rows come
    back in the order they were sent.
    """
    seen: set[int] = set()
    out: list[int] = []
    for chunk in (raw or "").split(","):
        token = chunk.strip()
        if not token:
            continue
        try:
            value = int(token)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"vehicle_ids must be integers; got {token!r}.",
            ) from None
        if value not in seen:
            seen.add(value)
            out.append(value)
    if not out:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Select at least one truck.",
        )
    if len(out) > 500:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="At most 500 trucks per bulk operation.",
        )
    return out


async def _carrier_tractors(
    db: AsyncSessionDep, *, client: Carrier, vehicle_ids: list[int]
) -> list[Vehicle]:
    """The active tractors among ``vehicle_ids`` that belong to this carrier.

    One query, and the tenant filter is in it rather than applied afterwards:
    a bulk route that fetched by id and checked ownership per row would leak the
    existence of another carrier's units through its own result count.
    """
    if not vehicle_ids:
        return []
    stmt = select(Vehicle).where(
        Vehicle.client_id == client.id,
        Vehicle.id.in_(vehicle_ids),
        Vehicle.type != VehicleType.trailer,
        Vehicle.archived_at.is_(None),
    )
    result = await db.exec(stmt)
    return list(result.all())


async def _store_binder_document(
    db: AsyncSessionDep,
    *,
    client: Carrier,
    vehicle: Vehicle,
    document_type: str,
    filename: str,
    raw: bytes,
    layer: str = "truck",
    content_type: str | None = None,
    notes: str | None = None,
    uploaded_by_id: int | None = None,
    target: _BinderTarget | None = None,
) -> EntityDocument:
    """Write one file into a truck's binder as a document + file pair.

    Shared by the per-truck route and the bulk one so both file a document the
    same way — the type is matched against the carrier's configured
    list before anything is stored, because a file saved under a type nobody
    configured is indistinguishable, on the Documents tab, from one that was
    never uploaded.

    ``target`` is an already-resolved destination, so the bulk route can resolve
    once per truck and file against whatever entity the layer names.
    """
    resolved_target = target or await _resolve_binder_target(
        db, client=client, vehicle=vehicle, layer=layer, requested=document_type
    )
    matched = resolved_target.document_type

    safe_name = sanitize_filename(filename or "document")
    resolved = resolve_content_type(
        raw, content_type or "application/octet-stream", safe_name
    )
    storage_type, storage_disposition = storage_headers(resolved)

    segment = sanitize_s3_segment(matched, fallback="Other")
    # The owning entity is in the key, so two trucks filed from one bulk upload
    # get two objects. Deleting the original must not empty forty binders.
    # The per-upload segment does the same for one truck over time: a renewal
    # filed under last year's name must not overwrite the bytes the older
    # document still points at (B7-02).
    s3_key = (
        f"clients/{client.id}/{resolved_target.entity_type.value}"
        f"/{resolved_target.entity_id}/{segment}/{uuid4().hex}/{safe_name}"
    )

    stored = await asyncio.to_thread(
        get_s3_service().upload_file,
        raw,
        s3_key,
        storage_type,
        storage_disposition,
    )
    if not stored:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not store the file.",
        )

    document = EntityDocument(
        client_id=client.id,
        entity_type=resolved_target.entity_type,
        entity_id=resolved_target.entity_id,
        document_type=matched,
        status=DocumentStatus.pending_review,
        notes=notes or f"Uploaded: {safe_name}",
    )
    await document.save(db)

    await EntityDocumentFile(
        document_id=document.id,
        s3_key=s3_key,
        filename=safe_name,
        mime_type=resolved,
        size_bytes=len(raw),
        is_primary=True,
        uploaded_by_id=str(uploaded_by_id) if uploaded_by_id is not None else None,
    ).save(db)

    logger.info(
        "binder_document_uploaded",
        client_id=client.id,
        vehicle_id=vehicle.id,
        entity_type=resolved_target.entity_type.value,
        entity_id=resolved_target.entity_id,
        document_id=document.id,
        document_type=matched,
    )
    return document


@dataclass(frozen=True)
class _BinderTarget:
    """The entity a binder slot's file actually belongs to.

    A binder is four layers deep and only one of them is the tractor.  The
    carrier's operating authority lives on the carrier, the trailer's annual
    inspection on the trailer, the CDL on the driver — which is exactly where
    ``binder_slots`` looks for them when it reads the binder back.  A write path
    that filed all four against the tractor would store documents the read path
    can never find, so the slot would still show a gap after a successful
    upload.
    """

    entity_type: EntityType
    entity_id: int
    #: The carrier's canonical spelling of the requested type.
    document_type: str
    #: What the upload is filed against, for the log and the failure detail.
    subject: str


#: Which slice of the carrier's configured types each layer is allowed to fill,
#: named in the refusal so a caller sending a driver type on the truck layer is
#: told which list it was checked against.
#: How many configured types a refused upload names, so one retry can succeed.
_UPLOAD_TYPES_SHOWN = 20

_LAYER_LIST_NAMES: dict[str, str] = {
    "truck": "carrier's trucks",
    "trailer": "carrier's trailers",
    "carrier": "carrier itself",
    "driver": "carrier's drivers",
}


async def _linked_trailer(db: AsyncSessionDep, vehicle: Vehicle) -> Vehicle | None:
    """The trailer this tractor is pulling, tenant-checked.

    Same rule ``binder_slots`` applies: a linked unit belonging to another
    carrier is a data fault, and reading it here would file one carrier's paper
    against another's trailer.
    """
    if not vehicle.linked_trailer_id:
        return None
    candidate = await Vehicle.find(db, vehicle.linked_trailer_id)
    if candidate is None or candidate.client_id != vehicle.client_id:
        return None
    return candidate


async def _resolve_binder_target(
    db: AsyncSessionDep,
    *,
    client: Carrier,
    vehicle: Vehicle,
    layer: str,
    requested: str,
) -> _BinderTarget:
    """Where ``requested`` goes, and the carrier's spelling of it.

    Stored as the carrier spells it, not as the caller sent it: the Documents
    tab and the binder both group by the exact string, so a near-duplicate
    spelling opens a second slot beside the configured one and the file lands in
    neither.
    """
    wanted = (requested or "").strip()
    if not wanted:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="document_type is required.",
        )

    folded = _require_layer(layer)
    settings = resolve_binder_settings(client.settings)

    if folded == "carrier":
        # The one layer where a global type is not a mistake: this *is* the
        # carrier entity, which is where the global-document mechanism files
        # them and where every truck's binder reads them from.
        trailer = await _linked_trailer(db, vehicle)
        available = carrier_required_types(
            client.settings, vehicle=vehicle, trailer=trailer
        )
        target_type, target_id, subject = EntityType.carrier, client.id, client.name
    else:
        if is_global_doc_type(wanted):
            # A global document surfaced onto every truck cannot also be filed
            # against one of them: the per-entity copy is never surfaced
            # anywhere, so it reads as fleet-wide and is not.
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    "Global documents are uploaded once at carrier level, "
                    "not per truck."
                ),
            )

        if folded == "trailer":
            trailer = await _linked_trailer(db, vehicle)
            if trailer is None:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=(
                        "This unit has no linked trailer, so there is no "
                        "trailer layer to file against."
                    ),
                )
            available = vehicle_required_types(client.settings, trailer)
            target_type, target_id = EntityType.vehicle, trailer.id
            subject = f"Trailer {trailer.unit_number}"
        elif folded == "driver":
            if not settings.include_driver_documents:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=(
                        "This carrier's binders do not carry driver documents. "
                        "Turn that on in binder settings first."
                    ),
                )
            driver = await resolve_primary_driver(db, vehicle=vehicle)
            if driver is None:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=(
                        "No driver is assigned to this unit, so there is no "
                        "driver layer to file against."
                    ),
                )
            available = driver_binder_types(
                resolve_effective_required_types(client.settings, "driver")
            )
            target_type, target_id = EntityType.driver, driver.id
            subject = f"{driver.first_name or ''} {driver.last_name or ''}".strip()
        else:
            available = vehicle_required_types(client.settings, vehicle)
            target_type, target_id = EntityType.vehicle, vehicle.id
            subject = f"Unit {vehicle.unit_number}"

    # ``allow_contained``: "Cab Card" resolves to the one configured type that
    # contains it (SUP-329) rather than failing the upload.
    matched = match_document_type(available, wanted, allow_contained=True)
    if matched is None:
        shown = ", ".join(available[:_UPLOAD_TYPES_SHOWN])
        more = len(available) - _UPLOAD_TYPES_SHOWN
        listed = f"{shown}, and {more} more" if more > 0 else shown
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"{wanted!r} is not a document type configured for the "
                f"{_LAYER_LIST_NAMES[folded]}. Configured types: "
                f"{listed or 'none'}."
            ),
        )
    return _BinderTarget(
        entity_type=target_type,
        entity_id=target_id,
        document_type=matched,
        subject=subject or f"Unit {vehicle.unit_number}",
    )


def _require_layer(layer: str) -> str:
    """Reject an unknown layer here, where the read path folds it.

    A caller naming ``"spaceship"`` in a settings write has made a mistake worth
    being told about; the composition path folds the same value to ``truck``
    because a binder must never fail to compose. Different callers, different
    right answers.
    """
    folded = (layer or "").strip().lower()
    if folded not in BINDER_LAYERS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"layer must be one of: {', '.join(BINDER_LAYERS)}",
        )
    return folded


# ---------------------------------------------------------------------------
# Readiness
# ---------------------------------------------------------------------------


@router.get(
    "/readiness",
    response_model=FleetReadinessRead,
    dependencies=[Depends(require_carrier_permission("binder.view"))],
    operation_id="get_fleet_binder_readiness",
    openapi_extra=agent_brief(
        "Ranks every active tractor (inactive, archived excluded) by binder completeness, worst first. Filter by status or document_type. One truck: get_vehicle_binder.",
        params={
            "document_type": "Only trucks missing or expired on this document type; each row keeps only that gap. An unknown type lists the valid ones.",
        },
    ),
)
async def get_fleet_binder_readiness(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    status_filter: str | None = Query(
        default=None,
        alias="status",
        description="Filter to complete | gaps | expiring.",
    ),
    document_type: str | None = Query(
        default=None,
        description=(
            "Only trucks missing or expired on this document type; each row "
            "keeps only that gap."
        ),
    ),
) -> Any:
    """Binder readiness for every active tractor, worst first.

    This is the "fix it before an officer does" view — it extends the existing
    ``permits_ready`` counter from permit portals to full binder coverage.
    """
    try:
        result = await fleet_readiness(
            db,
            carrier=client,
            document_type=(document_type or "").strip() or None,
        )
    except UnknownBinderDocumentType as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"{exc.requested!r} is not a required binder document type. "
                f"Configured types: {', '.join(exc.available[:_UPLOAD_TYPES_SHOWN]) or 'none'}."
            ),
        ) from exc
    payload = result.to_dict()

    if status_filter:
        wanted = status_filter.strip().lower()
        if wanted not in ("complete", "gaps", "expiring"):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="status must be one of: complete, gaps, expiring",
            )
        payload["vehicles"] = [v for v in payload["vehicles"] if v["status"] == wanted]
        # The totals describe the rows returned, not the fleet.
        rows = payload["vehicles"]
        payload["total"] = len(rows)
        for key in ("complete", "gaps", "expiring"):
            payload[key] = sum(1 for v in rows if v["status"] == key)

    return payload


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


@router.get(
    "/settings",
    response_model=BinderSettingsRead,
    dependencies=[Depends(require_carrier_permission("binder.view"))],
    operation_id="get_binder_settings",
    openapi_extra=agent_brief(
        "Shows the carrier's binder policy: which document types form a binder, share-link lifetime in hours, and cover page. Read-only; the web app edits it."
    ),
)
async def get_binder_settings(
    db: AsyncSessionDep, current_user: CurrentUser, client: ClientDep
) -> Any:
    """The carrier's binder configuration, defaulted.

    The document list comes back *seeded* — every type the carrier's
    required-documents config would put in a binder, each carrying its state —
    rather than only the rows somebody has already edited.  A carrier opening
    this screen for the first time therefore sees its whole binder with
    everything on, which is the truthful rendering of the stored empty list, and
    can switch a type off without first having to build the list by hand.
    """
    return _settings_payload(client)


@internal_router.patch(
    "/settings",
    response_model=BinderSettingsRead,
    dependencies=[Depends(require_carrier_permission("settings.manage"))],
    operation_id="update_binder_settings",
)
async def update_binder_settings(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    payload: BinderSettingsUpdate,
) -> Any:
    """Update the carrier's binder configuration.

    The TTL is validated rather than clamped here: a manager typing 500 into a
    settings form deserves to be told it is out of range, where the *read* path
    clamps silently because a binder must never fail to compose.
    """
    current = resolve_binder_settings(client.settings)
    changes = payload.model_dump(exclude_unset=True)

    ttl = changes.get("share_ttl_hours")
    if ttl is not None and not (MIN_SHARE_TTL_HOURS <= ttl <= MAX_SHARE_TTL_HOURS):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"share_ttl_hours must be between {MIN_SHARE_TTL_HOURS} and "
                f"{MAX_SHARE_TTL_HOURS} hours."
            ),
        )

    # The cover page is merged field by field rather than replaced: the settings
    # screen submits the block it renders, and the logo key is not in it — it is
    # set by the upload route, and a whole-object replace would clear it every
    # time somebody edited a phone number.
    if "cover_page" in changes:
        cover_changes = {
            k: v for k, v in (changes.pop("cover_page") or {}).items() if v is not None
        }
        changes["cover_page"] = BinderCoverPage(
            **{**current.cover_page.model_dump(), **cover_changes}
        )

    if "documents" in changes:
        changes["documents"] = [
            BinderDocumentRule(**rule) for rule in (changes["documents"] or [])
        ]

    merged = TruckBinderSettings(**{**current.model_dump(), **changes})
    client.settings = {**(client.settings or {}), SETTINGS_KEY: merged.model_dump()}
    await client.save(db)

    logger.info(
        "binder_settings_updated",
        client_id=client.id,
        user_id=current_user.id,
        changes=list(changes),
    )
    return _settings_payload(client)


@internal_router.post(
    "/settings/cover-logo",
    response_model=BinderSettingsRead,
    dependencies=[Depends(require_carrier_permission("settings.manage"))],
    operation_id="upload_binder_cover_logo",
)
async def upload_binder_cover_logo(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    file: UploadFile = File(...),
) -> Any:
    """Set the mark that appears on the cover page and the printed QR card.

    One object per carrier, overwritten on re-upload.  A logo is a setting, and
    keeping the previous one would only produce a settings screen that shows one
    image while the cards coming off the printer show another.
    """
    payload = await file.read()
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The uploaded file is empty.",
        )
    if len(payload) > _MAX_LOGO_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"Logo must be {_MAX_LOGO_BYTES // 1024}KB or smaller. "
                "It is scaled down on every card it appears on."
            ),
        )

    content_type = resolve_content_type(
        payload, file.content_type or "", file.filename
    ).lower()
    if content_type not in _LOGO_MIMES:
        # Sniffed, not trusted: the cover page is rendered for a third party who
        # has no relationship with the carrier that uploaded this, and the one
        # thing this object must not be is markup served from our own origin.
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Logo must be a PNG, JPEG, or WebP image.",
        )

    key = cover_logo_key(client_id=client.id, extension=_LOGO_MIMES[content_type])
    stored = await asyncio.to_thread(
        get_s3_service().upload_file,
        payload,
        key,
        content_type,
        'inline; filename="binder-cover-logo"',
    )
    if not stored:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not store the logo. Try again.",
        )

    current = resolve_binder_settings(client.settings)
    merged = TruckBinderSettings(
        **{
            **current.model_dump(),
            "cover_page": BinderCoverPage(
                **{**current.cover_page.model_dump(), "logo_s3_key": key}
            ),
        }
    )
    client.settings = {**(client.settings or {}), SETTINGS_KEY: merged.model_dump()}
    await client.save(db)

    logger.info("binder_cover_logo_uploaded", client_id=client.id, key=key)
    return _settings_payload(client)


@internal_router.delete(
    "/settings/cover-logo",
    response_model=BinderSettingsRead,
    dependencies=[Depends(require_carrier_permission("settings.manage"))],
    operation_id="delete_binder_cover_logo",
)
async def delete_binder_cover_logo(
    db: AsyncSessionDep, current_user: CurrentUser, client: ClientDep
) -> Any:
    """Drop the logo. The cover page falls back to the company name alone.

    The S3 object is left in place: the settings no longer point at it, nothing
    renders it, and a delete on the storage path would be one more way for this
    handler to fail at removing a picture.
    """
    current = resolve_binder_settings(client.settings)
    merged = TruckBinderSettings(
        **{
            **current.model_dump(),
            "cover_page": BinderCoverPage(
                **{**current.cover_page.model_dump(), "logo_s3_key": None}
            ),
        }
    )
    client.settings = {**(client.settings or {}), SETTINGS_KEY: merged.model_dump()}
    await client.save(db)
    return _settings_payload(client)


@internal_router.get(
    "/settings/cover-logo",
    dependencies=[Depends(require_carrier_permission("binder.view"))],
    operation_id="get_binder_cover_logo",
    response_class=Response,
)
async def get_binder_cover_logo(
    db: AsyncSessionDep, current_user: CurrentUser, client: ClientDep
) -> Any:
    """The logo, for the settings preview.

    The inspector-facing copy is served from the public router instead — that
    one is reachable with a share token and dies with it, where this one is
    behind the carrier's own auth.
    """
    settings = resolve_binder_settings(client.settings)
    payload = await fetch_cover_logo(
        settings.cover_page.logo_s3_key, client_id=client.id
    )
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="No logo uploaded."
        )
    return Response(
        content=payload,
        media_type=_logo_mime(settings.cover_page.logo_s3_key),
        headers={
            "Cache-Control": "private, max-age=300",
            "X-Content-Type-Options": "nosniff",
        },
    )


# ---------------------------------------------------------------------------
# One vehicle's binder
# ---------------------------------------------------------------------------


@router.get(
    "/vehicles/{vehicle_id}",
    response_model=BinderRead,
    dependencies=[Depends(require_carrier_permission("binder.view"))],
    operation_id="get_vehicle_binder",
    openapi_extra=agent_brief(
        "Composes a tractor's binder as an inspector would see it: documents on file and gaps. Read-only, no link made. To send it use deliver_vehicle_binder.",
        params={
            "vehicle_id": "Id of the tractor (trailers are refused); find it with list_vehicles.",
        },
    ),
)
async def get_vehicle_binder(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    vehicle: VehicleDep,
) -> Any:
    """Compose this tractor's current binder.

    Always freshly composed — the point of the feature is that it reflects what
    Safety has on file right now, not what it had when someone last looked.
    """
    _require_tractor(vehicle)
    binder = await compose_binder(db, vehicle=vehicle, carrier=client)
    return binder_payload(binder)


# Binary-returning routes live on ``internal_router`` for a mechanical reason,
# not a policy one: the agent REST transport returns ``response.text`` on
# success, so a tool built from a PDF or PNG route would decode megabytes of
# binary into the model's context on every call. Molly gets the same files as
# S3 keys from ``deliver_*`` instead, which is what her file-delivery tool
# actually accepts.
@internal_router.get(
    "/vehicles/{vehicle_id}/pdf",
    dependencies=[Depends(require_carrier_permission("binder.view"))],
    operation_id="download_vehicle_binder_pdf",
    response_class=StreamingResponse,
)
async def download_vehicle_binder_pdf(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    vehicle: VehicleDep,
) -> Any:
    """The merged binder as one printable PDF."""
    _require_tractor(vehicle)
    binder = await compose_binder(db, vehicle=vehicle, carrier=client)
    payload, filename = await binder_service.build_binder_pdf(binder)

    return StreamingResponse(
        BytesIO(payload),
        media_type=binder_service.PDF_MIME,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ---------------------------------------------------------------------------
# Per-truck document management
# ---------------------------------------------------------------------------


@router.get(
    "/vehicles/{vehicle_id}/documents",
    response_model=BinderVehicleDocumentsRead,
    dependencies=[Depends(require_carrier_permission("binder.view"))],
    operation_id="list_vehicle_binder_documents",
    openapi_extra=agent_brief(
        "Lists every binder slot for a truck (filled, empty, switched on or off) with document ids and expired copies. Use before toggling or uploading.",
        params={
            "vehicle_id": "Id of the tractor (trailers are refused); find it with list_vehicles.",
        },
    ),
)
async def list_vehicle_binder_documents(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    vehicle: VehicleDep,
) -> Any:
    """Every slot in this truck's binder — filled, empty, on, and off — with
    the newest expired copies of each type still on file listed apart, under
    ``expired_documents``: an old document's id is there, not in ``documents``.

    Deliberately not ``get_vehicle_binder``.  That route answers what an
    inspector sees, and a type switched off is simply absent from its answer,
    which makes it useless as the screen you do the switching on: you cannot
    turn back on what the list no longer mentions.

    "Off" means off *for this truck*.  Types the carrier switched off in its
    binder settings are not listed: that is a fleet decision, unmade on the
    fleet's screen.

    The rows are produced by the same selection rules the binder uses, so a slot
    reading "on file" here cannot be a gap there.  A type holding several live
    documents reports all of them in ``documents``; the flat fields beside that
    list describe the newest, which is what the row summarizes.
    """
    _require_tractor(vehicle)
    slots = await binder_slots(db, vehicle=vehicle, carrier=client)

    return {
        "vehicle_id": vehicle.id,
        "unit_number": vehicle.unit_number,
        "documents": [_slot_payload(slot) for slot in slots],
    }


def _slot_payload(slot) -> dict:
    """One manager row: the type, its state, and every document behind it."""
    newest = slot.document
    return {
        "document_type": slot.document_type,
        "display_name": slot.display_name,
        "layer": slot.layer.value,
        "enabled": slot.enabled,
        "is_overridden": slot.is_overridden,
        "documents": [_slot_document_payload(d) for d in slot.documents],
        # Both arrive with a fleetmule-core release after the pinned one. Until
        # then they are null, not empty: an empty list says "no old copy on
        # file", which is the misreading these fields exist to prevent. Drop
        # the getattr fallbacks, and the skipif on test_binder.py's
        # expired-copy test, with the pin bump: while they stand, a rename in
        # core reads as "not shipped yet".
        "expired_documents": _expired_payload(getattr(slot, "expired_documents", None)),
        "expired_document_count": getattr(slot, "expired_document_count", None),
        # The newest document, flattened onto the row. Kept beside the list so
        # the row's own status line — and any client that never learned about
        # multiplicity — reads one document without picking through it.
        "document_id": newest.document_id if newest else None,
        "status": (
            newest.status.value
            if newest and hasattr(newest.status, "value")
            else (str(newest.status) if newest else None)
        ),
        "issue_date": newest.issue_date if newest else None,
        "expiry_date": (
            newest.expiry_date
            if newest
            else (slot.gap.expired_on if slot.gap else None)
        ),
        "days_to_expiry": newest.days_to_expiry() if newest else None,
        "is_expiring_soon": newest.is_expiring_soon() if newest else False,
        "is_pending_review": newest.is_pending_review if newest else False,
        "files": [_binder_file_payload(f) for f in (newest.files if newest else ())],
        "gap_reason": slot.gap.reason.value if slot.gap else None,
    }


def _expired_payload(documents) -> list[dict] | None:
    return None if documents is None else [_slot_document_payload(d) for d in documents]


def _slot_document_payload(document) -> dict:
    return {
        "document_id": document.document_id,
        "status": (
            document.status.value
            if hasattr(document.status, "value")
            else str(document.status)
        ),
        "issue_date": document.issue_date,
        "expiry_date": document.expiry_date,
        "days_to_expiry": document.days_to_expiry(),
        "is_expiring_soon": document.is_expiring_soon(),
        "is_pending_review": document.is_pending_review,
        "is_current": document.is_current,
        "files": [_binder_file_payload(f) for f in document.files],
    }


def _binder_file_payload(f) -> dict:
    return {
        "file_id": f.file_id,
        "filename": f.filename,
        "mime_type": f.mime_type,
        "size_bytes": f.size_bytes,
        "page_count": f.page_count,
    }


@router.patch(
    "/vehicles/{vehicle_id}/documents",
    response_model=BinderVehicleDocumentsRead,
    dependencies=[Depends(require_carrier_permission("binder.manage"))],
    operation_id="set_vehicle_binder_document_enabled",
    openapi_extra=agent_action(
        "link_record",
        brief="Shows or hides one document type in ONE truck's binder. Deletes no file and sends nothing; call again with the opposite enabled to undo.",
        params={
            "vehicle_id": "Id of the tractor (trailers are refused); find it with list_vehicles.",
            "document_type": "Binder document type as this carrier names it, e.g. 'Cab Card' or 'IFTA License'. list_vehicle_binder_documents shows the valid names for each layer.",
            "layer": "Which part of the binder the type belongs to: truck, trailer (the linked trailer), carrier (company-wide) or driver (primary driver). Default truck.",
            "enabled": "true shows the type in the binder, false hides it. Hiding does not delete any file.",
        },
    ),
)
async def set_vehicle_binder_document_enabled(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    vehicle: VehicleDep,
    payload: BinderDocumentToggleUpdate,
) -> Any:
    """Switch one document type on or off for this truck.

    Records a decision rather than deleting a row when the answer is "on": a
    truck that inherits the fleet default and one that was deliberately switched
    back on are different facts, and only the second is defensible six months
    later when somebody asks why this unit carries a lease agreement.
    """
    _require_tractor(vehicle)
    await set_toggle(
        db,
        client_id=client.id,
        vehicle_id=vehicle.id,
        layer=_require_layer(payload.layer),
        document_type=payload.document_type,
        enabled=payload.enabled,
        updated_by_user_id=current_user.id,
    )
    return await list_vehicle_binder_documents(db, current_user, client, vehicle)


@router.post(
    "/documents/toggle",
    response_model=BinderBulkToggleResult,
    dependencies=[Depends(require_carrier_permission("binder.manage"))],
    operation_id="set_binder_documents_enabled_bulk",
    openapi_extra=agent_action(
        "link_record",
        brief="Shows or hides one document type in MANY trucks' binders at once (up to 500). Deletes no file, sends nothing; repeat with opposite enabled to undo.",
        params={
            "vehicle_ids": "Ids of the tractors to change, 1-500; find them with list_vehicles. Trailers and other carriers' units are skipped.",
            "document_type": "Binder document type as this carrier names it, e.g. 'Cab Card' or 'IFTA License'. list_vehicle_binder_documents shows the valid names for each layer.",
            "layer": "Which part of the binder the type belongs to: truck, trailer (the linked trailer), carrier (company-wide) or driver (primary driver). Default truck.",
            "enabled": "true shows the type in the binder, false hides it. Hiding does not delete any file.",
        },
    ),
)
async def set_binder_documents_enabled_bulk(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    payload: BinderDocumentToggleBulkUpdate,
) -> Any:
    """Apply one decision to many trucks.

    A manager selecting forty units is making one decision, and forty
    half-applied ones is not a state worth being able to reach — so this is one
    commit.  Units that are not this carrier's, or are trailers, are dropped
    rather than failing the batch: the caller sends a selection, and a stale row
    in it should not cost them the other thirty-nine.
    """
    tractors = await _carrier_tractors(
        db, client=client, vehicle_ids=payload.vehicle_ids
    )
    if not tractors:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="None of those units are active tractors on this carrier.",
        )

    updated = await set_toggles_bulk(
        db,
        client_id=client.id,
        vehicle_ids=[v.id for v in tractors],
        layer=_require_layer(payload.layer),
        document_type=payload.document_type,
        enabled=payload.enabled,
        updated_by_user_id=current_user.id,
    )
    logger.info(
        "binder_documents_toggled_bulk",
        client_id=client.id,
        user_id=current_user.id,
        document_type=payload.document_type,
        enabled=payload.enabled,
        updated=updated,
    )
    return {"updated": updated}


# Multipart, like every other upload here, and that is what makes it reachable
# from Molly: the agent transport resolves a file field through the surface's
# own file store, so the bytes travel surface → API without passing through a
# model. It briefly took base64 in a JSON body instead, on the belief that the
# agent transport could not drive multipart; it can, and the JSON shape cost
# more than it bought — a model cannot produce the base64 of a photo it was
# shown, so the one request this route exists for ("here's a photo of the new
# cab card for 7943") could not actually be made. ``layer`` is resolved by
# ``_resolve_binder_target``.
@router.post(
    "/vehicles/{vehicle_id}/documents",
    response_model=BinderDocumentUploadResult,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("documents.upload"))],
    operation_id="upload_vehicle_binder_document",
    openapi_extra=agent_action(
        "file_document",
        brief="Files an uploaded document in ONE truck's binder (any layer), pending Safety review. Sends nothing. Many trucks: upload_binder_document_bulk.",
        params={
            "vehicle_id": "Id of the tractor (trailers are refused); find it with list_vehicles.",
            "document_type": "Binder document type as this carrier names it, e.g. 'Cab Card' or 'IFTA License'. list_vehicle_binder_documents shows the valid names for each layer.",
            "notes": "Free-text note kept on the document, e.g. 'renewed Sept 2026'. Optional.",
        },
    ),
)
async def upload_vehicle_binder_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    vehicle: VehicleDep,
    file: UploadFile = File(..., description="The document to file in the binder."),
    document_type: str = Form(...),
    layer: str = Form(
        default="truck",
        description=(
            "Binder layer the type belongs to: truck, trailer, carrier, or "
            "driver. Decides which entity the file is filed against."
        ),
    ),
    notes: str | None = Form(default=None),
) -> Any:
    """Upload one document into this truck's binder.

    ``layer`` decides which entity the file is filed against.  A caller that
    omits it means the tractor, which is what every caller predating the other
    three layers meant.
    """
    _require_tractor(vehicle)
    raw = await file.read()
    if not raw:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The uploaded file is empty.",
        )
    if len(raw) > _MAX_DOCUMENT_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"File exceeds the {_MAX_DOCUMENT_BYTES // (1024 * 1024)}MB limit."
            ),
        )
    document = await _store_binder_document(
        db,
        client=client,
        vehicle=vehicle,
        document_type=document_type,
        filename=file.filename or "document",
        layer=layer,
        raw=raw,
        content_type=file.content_type,
        notes=notes,
        uploaded_by_id=current_user.id,
    )
    # A filed document can close the slot's "missing" alert, like any other
    # document write.
    dispatch_compliance_rescan(client.id)
    return {
        "document_id": document.id,
        "document_type": document.document_type,
        "vehicle_id": vehicle.id,
        "unit_number": vehicle.unit_number,
        # The document is in the binder now and Safety has not reviewed it.
        # Named so a reply can say exactly that rather than "done", which a
        # driver would read as the gap being closed on Safety's terms.
        "status": document.status.value
        if hasattr(document.status, "value")
        else str(document.status),
    }


# On the agent surface, because "the shop sent the annual inspections for the
# whole batch" is the same request whether it is typed into Fleet > Binders or
# said to Molly, and the per-truck route called forty times is forty chances to
# stop halfway. The multipart body is no obstacle: the agent transport resolves
# file fields through the surface's file store. The caller still names every
# unit, so this widens no scope by itself — see the confirmation rule in the
# fleet prompt.
@router.post(
    "/documents/upload",
    response_model=BinderBulkUploadResult,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("documents.upload"))],
    operation_id="upload_binder_document_bulk",
    openapi_extra=agent_action(
        "file_document",
        brief="Files ONE uploaded document against many trucks' binders, pending Safety review. Sends nothing. Confirm the unit list first. Per-truck results returned.",
        params={
            "file": "The document to file (PDF or image), at most 25 MB, taken from the user's attachment.",
            "document_type": "Binder document type as this carrier names it, e.g. 'Cab Card' or 'IFTA License'. list_vehicle_binder_documents shows the valid names for each layer.",
            "notes": "Free-text note kept on each document created. Optional.",
        },
    ),
)
async def upload_binder_document_bulk(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    file: UploadFile = File(...),
    document_type: str = Form(...),
    vehicle_ids: str = Form(
        ...,
        description="Comma-separated vehicle ids the file is filed against.",
    ),
    layer: str = Form(
        default="truck",
        description=(
            "Binder layer the type belongs to: truck, trailer, carrier, or "
            "driver. Decides which entity the file is filed against."
        ),
    ),
    notes: str | None = Form(default=None),
) -> Any:
    """File one document against many trucks at once.

    The fleet-wide case this exists for is a document that is genuinely the same
    paper on every unit — an annual inspection sheet a shop issued for a batch,
    a carrier-issued lease addendum.  Each truck gets its **own** document row
    and its own copy of the file rather than a shared one, because a binder
    document is an artifact of that unit's compliance record and deleting the
    original must not empty forty binders.

    Partial success is the normal outcome, not an error: a manager's selection
    may include a unit archived this morning.  Every truck gets a row saying
    what happened to it.
    """
    parsed = _parse_id_list(vehicle_ids)
    tractors = await _carrier_tractors(db, client=client, vehicle_ids=parsed)
    found = {v.id for v in tractors}

    payload = await file.read()
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The uploaded file is empty.",
        )
    if len(payload) > _MAX_DOCUMENT_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"File exceeds the {_MAX_DOCUMENT_BYTES // (1024 * 1024)}MB limit."
            ),
        )

    results: list[dict] = []
    uploaded = 0
    # One document per *owning entity*, not per truck. Forty trucks on the
    # carrier layer name one carrier, and filing forty copies of an operating
    # authority against it would put forty rows in one slot on the Documents
    # tab. On the truck layer every unit resolves to itself, so this maps
    # one-to-one and the fleet-wide case is unchanged.
    filed: dict[tuple[str, int], tuple[int, str]] = {}
    for vehicle_id in parsed:
        if vehicle_id not in found:
            results.append(
                {
                    "vehicle_id": vehicle_id,
                    "unit_number": None,
                    "document_id": None,
                    "status": "skipped",
                    "detail": "Not an active tractor on this carrier.",
                }
            )
            continue

        vehicle = next(v for v in tractors if v.id == vehicle_id)
        try:
            target = await _resolve_binder_target(
                db,
                client=client,
                vehicle=vehicle,
                layer=layer,
                requested=document_type,
            )
        except HTTPException as exc:
            results.append(
                {
                    "vehicle_id": vehicle_id,
                    "unit_number": vehicle.unit_number,
                    "document_id": None,
                    "status": "failed",
                    "detail": str(exc.detail),
                }
            )
            continue

        key = (target.entity_type.value, target.entity_id)
        already = filed.get(key)
        if already is not None:
            document_id, subject = already
            results.append(
                {
                    "vehicle_id": vehicle_id,
                    "unit_number": vehicle.unit_number,
                    "document_id": document_id,
                    "status": "shared",
                    "detail": f"Reads the document already filed against {subject}.",
                }
            )
            continue

        try:
            document = await _store_binder_document(
                db,
                client=client,
                vehicle=vehicle,
                document_type=document_type,
                filename=file.filename or "document",
                layer=layer,
                raw=payload,
                content_type=file.content_type,
                notes=notes,
                uploaded_by_id=current_user.id,
                target=target,
            )
        except HTTPException as exc:
            results.append(
                {
                    "vehicle_id": vehicle_id,
                    "unit_number": vehicle.unit_number,
                    "document_id": None,
                    "status": "failed",
                    "detail": str(exc.detail),
                }
            )
            continue

        uploaded += 1
        filed[key] = (document.id, target.subject)
        results.append(
            {
                "vehicle_id": vehicle_id,
                "unit_number": vehicle.unit_number,
                "document_id": document.id,
                "status": "uploaded",
                "detail": None,
            }
        )

    if uploaded:
        # One scan covers the carrier, however many trucks were filed.
        dispatch_compliance_rescan(client.id)

    failed = sum(1 for r in results if r["status"] in ("failed", "skipped"))
    logger.info(
        "binder_document_bulk_uploaded",
        client_id=client.id,
        user_id=current_user.id,
        document_type=document_type,
        layer=layer,
        uploaded=uploaded,
        failed=failed,
        requested=len(parsed),
    )
    return {
        "document_type": document_type,
        "uploaded": uploaded,
        "failed": failed,
        "results": results,
    }


@router.get(
    "/vehicles/{vehicle_id}/documents/{document_id}/deliver",
    response_model=BinderDocumentDeliveryRead,
    dependencies=[Depends(require_carrier_permission("binder.view"))],
    operation_id="deliver_vehicle_binder_document",
    openapi_extra=agent_brief(
        "Looks up one document in a truck's binder: file key, name, expiry, ready to send. Sends nothing itself. Whole binder: deliver_vehicle_binder.",
        params={
            "vehicle_id": "Id of the tractor (trailers are refused); find it with list_vehicles.",
            "document_id": "Id of a document that is in this truck's binder, from list_vehicle_binder_documents or get_vehicle_binder.",
        },
    ),
)
async def deliver_vehicle_binder_document(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    vehicle: VehicleDep,
    document_id: int,
) -> Any:
    """One binder document, addressed for attachment rather than streamed.

    Answers "send me 7943's cab card".  Returns an S3 key rather than bytes for
    the same reason the delivery route does: the agent's file-delivery tool
    signs an existing object and the REST transport would otherwise decode a
    megabyte of PDF into the model's context.

    Scoped through the binder, not the documents table: a caller reaching this
    with an arbitrary document id gets a 404 unless that document is actually in
    this truck's binder.
    """
    _require_tractor(vehicle)
    binder = await compose_binder(db, vehicle=vehicle, carrier=client)

    document = next((d for d in binder.documents if d.document_id == document_id), None)
    if document is None or not document.files:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="That document is not in this truck's binder.",
        )

    primary = document.files[0]
    reachable = await asyncio.to_thread(get_s3_service().object_exists, primary.s3_key)
    base = f"/api/v1/carriers/{client.id}/binder"
    return {
        "document_id": document.document_id,
        "document_type": document.document_type,
        "display_name": document.display_name,
        # ``None`` rather than the key when the object is gone: a key that
        # downloads as a 404 at the roadside is worse than an honest absence.
        "s3_key": primary.s3_key if reachable else None,
        "filename": primary.filename,
        "mime_type": primary.mime_type or "application/octet-stream",
        "expiry_date": document.expiry_date,
        "download_url": (
            f"{base}/vehicles/{vehicle.id}/documents/{document_id}"
            f"/files/{primary.file_id}"
        ),
    }


@internal_router.get(
    "/vehicles/{vehicle_id}/documents/{document_id}/files/{file_id}",
    dependencies=[Depends(require_carrier_permission("binder.view"))],
    operation_id="download_vehicle_binder_document_file",
    response_class=StreamingResponse,
)
async def download_vehicle_binder_document_file(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    vehicle: VehicleDep,
    document_id: int,
    file_id: int,
) -> Any:
    """Stream one binder document to a manager's browser.

    Proxied rather than presigned so the bytes are governed by the same session
    that fetched the page, and scoped so a caller cannot walk the id space to a
    document this truck's binder does not carry.

    Scoped through ``binder_slots`` rather than ``compose_binder``: this route
    backs the manager's binder-documents dialog, and that dialog lists the slots
    a truck has switched *off* as well as the ones it shows an inspector.  A
    manager looking at "is this the right cab card" before turning the type back
    on has to be able to open it, and a composed binder — which by definition
    omits what was switched off — would 404 the row the screen just drew.
    """
    _require_tractor(vehicle)
    slots = await binder_slots(db, vehicle=vehicle, carrier=client)

    binder_file = next(
        (
            f
            for slot in slots
            for d in slot.documents
            if d.document_id == document_id
            for f in d.files
            if f.file_id == file_id
        ),
        None,
    )
    if binder_file is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="That file is not in this truck's binder.",
        )

    payload = await binder_service.fetch_document_file(binder_file)
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="This document is temporarily unavailable.",
        )

    mime = (binder_file.mime_type or "application/octet-stream").lower()
    return StreamingResponse(
        BytesIO(payload),
        media_type=mime,
        headers={
            "Content-Disposition": (
                f"{'inline' if mime in _INLINE_SAFE else 'attachment'}; "
                f'filename="{binder_file.filename}"'
            ),
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


# ---------------------------------------------------------------------------
# Share links
# ---------------------------------------------------------------------------


@router.post(
    "/vehicles/{vehicle_id}/share",
    response_model=ShareLinkMintRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("binder.share"))],
    operation_id="create_vehicle_binder_share_link",
    openapi_extra=agent_action(
        "other",
        brief="Mints an expiring public link to a frozen copy of a truck's binder for an inspector. Sends nothing; anyone with the link sees it. May alert staff to gaps.",
        params={
            "vehicle_id": "Id of the tractor (trailers are refused); find it with list_vehicles.",
            "body": "Optional. {'channel': ...} only records where the request came from for the audit trail; leave it out.",
        },
    ),
)
async def create_vehicle_binder_share_link(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    vehicle: VehicleDep,
    payload: ShareLinkCreate | None = None,
) -> Any:
    """Freeze this truck's binder behind a fresh expiring link.

    The link is a snapshot on purpose: what the inspector sees is what the
    driver showed them, and a document replaced an hour later does not
    retroactively change the record of the stop.
    """
    _require_tractor(vehicle)
    binder = await compose_binder(db, vehicle=vehicle, carrier=client)

    try:
        link = await create_share_link(
            db,
            binder=binder,
            carrier=client,
            channel=_resolve_channel(
                payload.channel if payload else None,
                default=BinderShareChannel.manager,
            ),
            created_by_user_id=current_user.id,
            created_by_label=_user_label(current_user),
        )
    except ShareLinksDisabled as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from None

    await notify_binder_gaps(db, binder=binder, carrier=client)
    return _mint_payload(link, unit_number=vehicle.unit_number)


@router.get(
    "/vehicles/{vehicle_id}/shares",
    response_model=list[ShareLinkRead],
    dependencies=[Depends(require_carrier_permission("binder.view"))],
    operation_id="list_vehicle_binder_share_links",
    openapi_extra=agent_brief(
        "Lists the share links made for one truck's binder, newest first, with expiry, revoked state and view counts. Never returns the link URL itself.",
        params={
            "vehicle_id": "Id of the vehicle; find it with list_vehicles.",
            "live_only": "true returns only links that are still valid (not expired or revoked). Default false.",
        },
    ),
)
async def list_vehicle_binder_share_links(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    vehicle: VehicleDep,
    live_only: bool = Query(default=False),
) -> Any:
    """Share links minted for this unit, newest first."""
    links = await list_share_links(
        db, client_id=client.id, vehicle_id=vehicle.id, live_only=live_only
    )
    return [_share_payload(link, unit_number=vehicle.unit_number) for link in links]


@router.get(
    "/shares",
    response_model=list[ShareLinkRead],
    dependencies=[Depends(require_carrier_permission("binder.view"))],
    operation_id="list_carrier_binder_share_links",
    openapi_extra=agent_brief(
        "Audit list of every binder share link the carrier has made, across all trucks, newest first. Never returns the link URL itself.",
        params={
            "live_only": "true returns only links that are still valid (not expired or revoked). Default false.",
            "limit": "Maximum links to return, up to 500 (default 100).",
        },
    ),
)
async def list_carrier_binder_share_links(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    live_only: bool = Query(default=False),
    limit: int = Query(default=100, le=500),
) -> Any:
    """Every share link this carrier has minted — the audit list."""
    links = await list_share_links(
        db, client_id=client.id, live_only=live_only, limit=limit
    )
    return [_share_payload(link) for link in links]


@router.get(
    "/shares/{share_id}",
    response_model=ShareLinkDetailRead,
    # ``binder.revoke``, not ``binder.view``: this is the row an operator opens
    # to decide whether to kill a link, and it carries the viewer audit — who
    # scanned it, from where, on what. The roles trusted to end a share are the
    # ones trusted to read who used it.
    dependencies=[Depends(require_carrier_permission("binder.revoke"))],
    operation_id="get_binder_share_link",
    openapi_extra=agent_brief(
        "Shows one binder share link with who opened it (time, IP prefix, device). Needs revoke permission. Cannot revoke; the web app does that.",
        params={
            "share_id": "Id of the share link, from list_vehicle_binder_share_links or list_carrier_binder_share_links.",
        },
    ),
)
async def get_binder_share_link(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    share_id: int,
) -> Any:
    """One share link with its full view history."""
    link = await _get_link(db, client_id=client.id, share_id=share_id)
    views = await list_views(db, client_id=client.id, share_link_id=link.id)
    return {
        **_share_payload(link),
        "views": [
            {
                "id": v.id,
                "viewed_at": v.viewed_at,
                "viewer_ip_prefix": v.viewer_ip_prefix,
                "viewer_device": v.viewer_device,
                "surface": v.surface,
            }
            for v in views
        ],
    }


@internal_router.delete(
    "/shares/{share_id}",
    response_model=ShareLinkRead,
    dependencies=[Depends(require_carrier_permission("binder.revoke"))],
    operation_id="revoke_binder_share_link",
)
async def revoke_binder_share_link_endpoint(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    share_id: int,
) -> Any:
    """Kill a live link now.

    Idempotent — revoking an already-revoked link keeps the original timestamp
    rather than rewriting the audit trail.
    """
    link = await _get_link(db, client_id=client.id, share_id=share_id)
    await revoke_share_link(db, link=link, revoked_by_user_id=current_user.id)
    return _share_payload(link)


@internal_router.post(
    "/vehicles/{vehicle_id}/shares/revoke-all",
    dependencies=[Depends(require_carrier_permission("binder.revoke"))],
    operation_id="revoke_all_binder_share_links",
)
async def revoke_all_binder_share_links(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    vehicle: VehicleDep,
) -> Any:
    """Kill every live link for one unit at once.

    The "a driver lost their phone" button. Off the agent surface for the same
    reason single revocation is: cutting an inspector off mid-stop is a call a
    person makes.
    """
    killed = await revoke_all_for_vehicle(
        db,
        client_id=client.id,
        vehicle_id=vehicle.id,
        revoked_by_user_id=current_user.id,
    )
    logger.info(
        "binder_shares_revoked_all",
        client_id=client.id,
        vehicle_id=vehicle.id,
        revoked=killed,
        user_id=current_user.id,
    )
    return {"revoked": killed}


@internal_router.get(
    "/shares/{share_id}/qr.png",
    dependencies=[Depends(require_carrier_permission("binder.share"))],
    operation_id="get_binder_share_qr",
    response_class=Response,
)
async def get_binder_share_qr(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    share_id: int,
) -> Any:
    """QR image for a share link — what the driver shows the officer."""
    link = await _get_link(db, client_id=client.id, share_id=share_id)
    return Response(
        content=binder_service.share_qr_png(link.token),
        media_type="image/png",
        # Tied to a token that expires; never let a proxy hold it longer than
        # the link itself is good for.
        headers={"Cache-Control": "private, max-age=300"},
    )


# ---------------------------------------------------------------------------
# The QR — the code, and the card it is printed on
# ---------------------------------------------------------------------------


async def _live_or_fresh_link(
    db: AsyncSessionDep,
    *,
    client: Carrier,
    vehicle: Vehicle,
    current_user: CurrentUser,
) -> BinderShareLink:
    """The newest live in-cab card link for this unit, or a fresh one.

    Reuse is the point.  A manager viewing a QR is looking at a card they intend
    to print and laminate to a dash, and minting a new token on every look would
    invalidate the card in the cab the moment somebody opened the screen.  The
    share route below still mints unconditionally — that one exists to hand a
    *specific* frozen snapshot to a *specific* inspector.

    Scoped to the ``qr_card`` channel for that same reason.  A driver's portal
    link is a frozen snapshot of one stop; handing it back as the permanent card
    would pin the cab to whatever the binder looked like the day that driver
    generated it, which is the staleness ``binder_for_link`` exists to undo.
    """
    # With links switched off a card does not resolve (fleetmule-core refuses a
    # ``qr_card`` while ``allow_share_links`` is false), so handing back the
    # live one would print a card that cannot be opened. Same answer as a mint.
    if not resolve_binder_settings(client.settings).allow_share_links:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This carrier has disabled binder share links.",
        )
    existing = await list_share_links(
        db,
        client_id=client.id,
        vehicle_id=vehicle.id,
        channel=BinderShareChannel.qr_card,
        live_only=True,
        limit=1,
    )
    if existing:
        return existing[0]

    binder = await compose_binder(db, vehicle=vehicle, carrier=client)
    try:
        return await create_share_link(
            db,
            binder=binder,
            carrier=client,
            channel=BinderShareChannel.qr_card,
            created_by_user_id=current_user.id,
            created_by_label=_user_label(current_user),
        )
    except ShareLinksDisabled as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from None


@router.post(
    "/vehicles/{vehicle_id}/qr",
    response_model=BinderQrCardRead,
    dependencies=[Depends(require_carrier_permission("binder.share"))],
    operation_id="get_vehicle_binder_qr_card",
    openapi_extra=agent_action(
        "other",
        brief="Returns a truck's in-cab QR card (file keys, share URL), reusing its live QR link or minting one if none. Sends nothing; made to be printed.",
        params={
            "vehicle_id": "Id of the tractor (trailers are refused); find it with list_vehicles.",
        },
    ),
)
async def get_vehicle_binder_qr_card(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    vehicle: VehicleDep,
) -> Any:
    """Everything needed to show, print, or send this truck's QR card.

    Returns the card's *fields* rather than an image, so the web apps can draw
    the card at screen resolution and the print route can render the same
    content as vector — one spec, two renderings, and a phone number that cannot
    differ between them.

    A POST because it may mint a share link.  It reuses a live one when there is
    one, so opening this screen twice does not invalidate the card already taped
    to a dash.
    """
    _require_tractor(vehicle)
    link = await _live_or_fresh_link(
        db, client=client, vehicle=vehicle, current_user=current_user
    )

    binder = await binder_for_link(db, link=link)
    settings = resolve_binder_settings(client.settings)
    cover = cover_payload(binder, carrier=client, settings=settings)
    share_url = binder_service.share_url(link.token)

    qr_key, qr_name = await store_share_qr(
        binder, token=link.token, share_url=share_url
    )
    card_key, card_name = await store_qr_card(
        binder,
        token=link.token,
        cover=cover,
        share_url=share_url,
        logo_s3_key=settings.cover_page.logo_s3_key,
    )

    base = f"/api/v1/carriers/{client.id}/binder"
    return {
        "share": _mint_payload(link, unit_number=vehicle.unit_number),
        "cover": {
            **settings.cover_page.model_dump(exclude={"logo_s3_key"}),
            "has_logo": bool(settings.cover_page.logo_s3_key),
            # The resolved values, not the overrides: the card renders what the
            # cover page resolved to, falling back to the carrier record.
            "company_name": cover["company_name"],
            "address": cover["address"],
            "phone": cover["phone"],
            "email": cover["email"],
            "compliance_note": cover["compliance_note"],
        },
        "unit_number": binder.identity.unit_number,
        "usdot_number": binder.identity.usdot_number,
        "mc_number": binder.identity.mc_number,
        "share_url": share_url,
        "qr_png_url": f"{base}/shares/{link.id}/qr.png",
        "qr_card_pdf_url": f"{base}/shares/{link.id}/qr-card.pdf",
        "qr_s3_key": qr_key,
        "qr_filename": qr_name,
        "qr_card_s3_key": card_key,
        "qr_card_filename": card_name,
    }


@internal_router.get(
    "/shares/{share_id}/qr-card.pdf",
    dependencies=[Depends(require_carrier_permission("binder.share"))],
    operation_id="download_binder_qr_card",
    response_class=StreamingResponse,
)
async def download_binder_qr_card(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    share_id: int,
) -> Any:
    """The printable card: identity, the code, and the FMCSA citation.

    Rendered fresh on every request rather than cached.  It is one page of
    vector drawing around a QR, and it is keyed by a token whose whole purpose
    is to be short-lived — a cache here would be a place for expired cards to
    live.
    """
    link = await _get_link(db, client_id=client.id, share_id=share_id)
    binder = await binder_for_link(db, link=link)
    settings = resolve_binder_settings(client.settings)

    payload, filename = await build_qr_card_pdf(
        binder,
        cover=cover_payload(binder, carrier=client, settings=settings),
        share_url=binder_service.share_url(link.token),
        logo_s3_key=settings.cover_page.logo_s3_key,
    )
    return StreamingResponse(
        BytesIO(payload),
        media_type=binder_service.PDF_MIME,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "private, no-store",
        },
    )


# ---------------------------------------------------------------------------
# The 3 a.m. flow
# ---------------------------------------------------------------------------


@router.post(
    "/drivers/{driver_id}/deliver",
    response_model=BinderDeliveryRead,
    dependencies=[Depends(require_carrier_permission("binder.share"))],
    operation_id="deliver_driver_binder",
    openapi_extra=agent_action(
        "send_external_message",
        brief="Builds a driver's truck binder for sending: mints an expiring public share link, PDF and QR file keys, gap notice; may alert staff. Sends nothing itself.",
        params={
            "driver_id": "Id of the driver asking for their binder; find it with list_drivers. Must be assigned to a tractor.",
        },
    ),
)
async def deliver_driver_binder(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    driver_id: int,
    vehicle_id: int | None = Query(
        default=None,
        description=(
            "Which unit, when the driver is assigned to more than one. Omit "
            "and the single assignment is used."
        ),
    ),
) -> Any:
    """Resolve a driver to their truck and return everything needed to answer them.

    One call on purpose.  This is what Molly invokes when a driver asks for
    their permit book from a scale house: it composes the binder, mints the
    share link, and hands back the PDF URL, the QR, a one-line summary, and —
    when the binder has gaps — a sentence the model can quote to the driver
    verbatim instead of composing from structured fields.

    A driver assigned to several units without ``vehicle_id`` gets a 409 naming
    the candidates, which is the disambiguation prompt Molly turns into
    quick-reply buttons rather than a guess about which truck they are in.
    """
    driver = await Driver.find(db, driver_id)
    if driver is None or driver.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Driver not found"
        )

    vehicles = await resolve_driver_vehicles(db, driver_ids=[driver.id])
    # The assignment join does not carry a tenant predicate, so a stale row
    # pointing at another carrier's unit would otherwise compose that carrier's
    # binder — or name its unit number in the 409. Filter here.
    tractors = [
        v
        for v in vehicles
        if v.type != VehicleType.trailer and v.client_id == client.id
    ]

    if not tractors:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"{driver.first_name} {driver.last_name} is not currently "
                "assigned to a truck, so there is no binder to send."
            ),
        )

    if vehicle_id is not None:
        chosen = next((v for v in tractors if v.id == vehicle_id), None)
        if chosen is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="That unit is not assigned to this driver.",
            )
    elif len(tractors) == 1:
        chosen = tractors[0]
    else:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": "This driver is assigned to more than one unit.",
                "vehicles": [
                    {"vehicle_id": v.id, "unit_number": v.unit_number} for v in tractors
                ],
            },
        )

    return await _deliver(
        db,
        client=client,
        vehicle=chosen,
        channel=BinderShareChannel.molly,
        created_by_user_id=current_user.id,
        created_by_driver_id=driver.id,
        created_by_label=f"{driver.first_name} {driver.last_name}".strip(),
    )


@router.post(
    "/vehicles/{vehicle_id}/deliver",
    response_model=BinderDeliveryRead,
    dependencies=[Depends(require_carrier_permission("binder.share"))],
    operation_id="deliver_vehicle_binder",
    openapi_extra=agent_action(
        "send_external_message",
        brief="Builds a truck's binder for sending by unit: mints an expiring public share link, PDF and QR file keys, gap notice; may alert staff. Sends nothing itself.",
        params={
            "vehicle_id": "Id of the tractor (trailers are refused); find it with list_vehicles.",
        },
    ),
)
async def deliver_vehicle_binder(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    vehicle: VehicleDep,
) -> Any:
    """Same one-call delivery, addressed by unit rather than by driver.

    Dispatch and managers ask for binders by unit number ("send me 7943's
    papers"); drivers ask for "my" binder. Both reach the same payload.
    """
    _require_tractor(vehicle)
    return await _deliver(
        db,
        client=client,
        vehicle=vehicle,
        channel=BinderShareChannel.manager,
        created_by_user_id=current_user.id,
        created_by_label=_user_label(current_user),
    )


async def _deliver(
    db: AsyncSessionDep,
    *,
    client,
    vehicle: Vehicle,
    channel: BinderShareChannel,
    created_by_user_id: int | None = None,
    created_by_driver_id: int | None = None,
    created_by_label: str | None = None,
) -> dict:
    binder = await compose_binder(db, vehicle=vehicle, carrier=client)
    settings = resolve_binder_settings(client.settings)

    try:
        link = await create_share_link(
            db,
            binder=binder,
            carrier=client,
            channel=channel,
            created_by_user_id=created_by_user_id,
            created_by_driver_id=created_by_driver_id,
            created_by_label=created_by_label,
        )
    except ShareLinksDisabled as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from None

    # The reply the driver is about to read says their fleet manager has been
    # told. Make that true before returning it.
    await notify_binder_gaps(db, binder=binder, carrier=client)

    # Render the PDF and store the QR now, and hand back their S3 KEYS rather
    # than URLs. The agent file-delivery tool signs an existing object under the
    # caller's tenant prefix; it cannot fetch a URL and it refuses a key outside
    # ``clients/{client_id}/``. Keys are what makes "Molly sends you the PDF"
    # actually work, so they are produced on this path rather than left for the
    # model to go and find.
    share_link_url = binder_service.share_url(link.token)
    cover = cover_payload(binder, carrier=client, settings=settings)

    pdf_key, pdf_name = await ensure_binder_pdf_stored(binder)
    qr_key, qr_name = await store_share_qr(
        binder, token=link.token, share_url=share_link_url
    )
    # The card as well as the bare code. A driver who asks Molly for "my QR" is
    # usually about to show it to somebody, and the card is the version that
    # carries the FMCSA citation that argument turns on.
    card_key, card_name = await store_qr_card(
        binder,
        token=link.token,
        cover=cover,
        share_url=share_link_url,
        logo_s3_key=settings.cover_page.logo_s3_key,
    )

    base = f"/api/v1/carriers/{client.id}/binder"
    return {
        "binder": binder_payload(binder),
        "share": _mint_payload(link, unit_number=vehicle.unit_number),
        # ``None`` when the object did not land in storage. Absent is honest;
        # a key pointing at nothing would be attached, tapped, and 404 at the
        # roadside. The share URL and summary carry the reply either way.
        "pdf_s3_key": pdf_key,
        "pdf_filename": pdf_name,
        "pdf_mime": "application/pdf" if pdf_key else None,
        "qr_s3_key": qr_key,
        "qr_filename": qr_name,
        "qr_mime": "image/png" if qr_key else None,
        "qr_card_s3_key": card_key,
        "qr_card_filename": card_name,
        "qr_card_mime": "application/pdf" if card_key else None,
        # Browser-facing equivalents, for the web UIs. Not for the agent — it
        # cannot fetch them, and both stream binary.
        "pdf_url": f"{base}/vehicles/{vehicle.id}/pdf",
        "qr_png_url": f"{base}/shares/{link.id}/qr.png",
        "summary": delivery_summary(binder, ttl_hours=settings.share_ttl_hours),
        "gap_notice": gap_sentence(binder),
    }
