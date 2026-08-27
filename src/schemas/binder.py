"""Read schemas for the truck binder.

Two audiences with deliberately different payloads:

*Carrier staff and the driver* get ``BinderRead`` — the full composition,
including ``is_pending_review`` and the gap list, because those are exactly the
things a manager has to act on.

*An inspector* gets ``PublicBinderRead``, built from the same snapshot minus
anything internal.  Review state is a Fleetmule workflow detail; showing an
officer that a document is "pending review" invites a question the driver
cannot answer and the document's validity does not depend on.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class BinderFileRead(BaseModel):
    file_id: int
    filename: str
    mime_type: str
    size_bytes: int
    page_count: int | None = None


class BinderDocumentRead(BaseModel):
    document_id: int
    document_type: str
    display_name: str
    layer: str
    status: str
    issue_date: datetime | None = None
    expiry_date: datetime | None = None
    days_to_expiry: int | None = None
    is_expiring_soon: bool = False
    is_pending_review: bool = False
    files: list[BinderFileRead] = Field(default_factory=list)


class BinderGapRead(BaseModel):
    document_type: str
    display_name: str
    layer: str
    #: ``missing`` (never filed) or ``expired`` (filed, but all copies stale).
    reason: str
    expired_on: datetime | None = None


class BinderSectionRead(BaseModel):
    layer: str
    title: str
    subject: str
    documents: list[BinderDocumentRead] = Field(default_factory=list)
    gaps: list[BinderGapRead] = Field(default_factory=list)


class BinderIdentityRead(BaseModel):
    carrier_name: str
    usdot_number: str | None = None
    mc_number: str | None = None
    unit_number: str
    vin: str | None = None
    license_plate: str | None = None
    license_plate_state: str | None = None
    trailer_unit_number: str | None = None
    driver_name: str | None = None


class BinderRead(BaseModel):
    """The composed binder for one tractor."""

    vehicle_id: int
    trailer_id: int | None = None
    identity: BinderIdentityRead
    sections: list[BinderSectionRead]
    gaps: list[BinderGapRead]
    #: ``complete`` | ``gaps`` | ``expiring``
    status: str
    document_count: int
    gap_count: int
    generated_at: datetime
    fingerprint: str


class ShareLinkCreate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    #: Where the request came from — recorded on the audit trail. Callers that
    #: omit it are treated as acting from the surface they authenticated on.
    channel: str | None = None


class ShareLinkRead(BaseModel):
    id: int
    token: str
    url: str
    vehicle_id: int
    unit_number: str | None = None
    channel: str
    created_at: datetime
    created_by_label: str | None = None
    expires_at: datetime
    revoked_at: datetime | None = None
    is_live: bool
    view_count: int
    last_viewed_at: datetime | None = None
    #: Snapshot summary, so a manager can see what was handed over without
    #: opening the link and adding a view to its own audit trail.
    document_count: int
    gap_count: int


class ShareLinkViewRead(BaseModel):
    id: int
    viewed_at: datetime
    viewer_ip_prefix: str | None = None
    viewer_device: str | None = None
    surface: str | None = None


class ShareLinkDetailRead(ShareLinkRead):
    views: list[ShareLinkViewRead] = Field(default_factory=list)


class BinderDeliveryRead(BaseModel):
    """One message's worth of binder — what Molly answers a driver with.

    Everything needed to reply in a single turn: the composed binder, a live
    share URL, a QR to show an officer, and a plain-language line about gaps
    that the model can quote rather than compose from the structured fields.
    """

    binder: BinderRead
    share: ShareLinkRead

    #: S3 keys, not URLs. The agent's file-delivery tool signs an existing
    #: object under the caller's tenant prefix — it cannot fetch a URL, and a
    #: key outside ``clients/{client_id}/`` is refused outright.
    #: ``None`` when the render or the upload did not land — absent rather than
    #: broken, so nothing attaches a key to an object that is not there.
    pdf_s3_key: str | None = None
    pdf_filename: str
    pdf_mime: str | None = None
    qr_s3_key: str | None = None
    qr_filename: str
    qr_mime: str | None = None

    #: Browser-facing equivalents for the web UIs. Both stream binary, so they
    #: are of no use to an agent.
    pdf_url: str
    qr_png_url: str
    #: Human-readable summary, e.g. "Binder for unit 7943 — 12 documents,
    #: current as of right now. Link expires in 72 hours."
    summary: str
    #: Present only when the binder has gaps, phrased for the driver.
    gap_notice: str | None = None


class VehicleReadinessRead(BaseModel):
    vehicle_id: int
    unit_number: str
    vin: str | None = None
    trailer_id: int | None = None
    trailer_unit_number: str | None = None
    driver_id: int | None = None
    driver_name: str | None = None
    status: str
    documents_ready: int
    documents_required: int
    gap_count: int
    gaps: list[BinderGapRead] = Field(default_factory=list)
    expiring: list[ExpiringDocumentRead] = Field(default_factory=list)


class ExpiringDocumentRead(BaseModel):
    display_name: str
    days: int


class FleetReadinessRead(BaseModel):
    total: int
    complete: int
    gaps: int
    expiring: int
    vehicles: list[VehicleReadinessRead]


class BinderSettingsRead(BaseModel):
    share_ttl_hours: int
    include_driver_documents: bool
    allow_share_links: bool


class BinderSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    share_ttl_hours: int | None = None
    include_driver_documents: bool | None = None
    allow_share_links: bool | None = None


# ``VehicleReadinessRead`` references ``ExpiringDocumentRead`` before it is
# defined, which Pydantic resolves on this call rather than at class creation.
VehicleReadinessRead.model_rebuild()
