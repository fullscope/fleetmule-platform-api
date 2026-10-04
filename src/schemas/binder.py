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
    """One document in a binder.

    A section may carry several of these under one ``document_type`` — four
    state permits, this year's inspection certificate beside last year's.
    Clients group a section's documents by ``document_type`` and lead with the
    one flagged ``is_current``.
    """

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
    #: The newest live document of this type. ``True`` on a snapshot frozen
    #: before a type could hold more than one.
    is_current: bool = True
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
    #: Carried so the cover page can render from a frozen snapshot. ``None`` on
    #: a link minted before these existed — the cover drops the row rather than
    #: failing.
    year: int | None = None
    make: str | None = None
    model: str | None = None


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
    """A share link as it appears on the audit lists.

    Deliberately without ``token`` and ``url``. The lists are gated on
    ``binder.view``, which every viewer holds, and a live token is a bearer
    credential for the whole binder: publishing it here would let the one role
    denied ``binder.share`` hand an inspector a link by reading somebody
    else's. Minting a link stays a separate permission and returns the token
    once, on :class:`ShareLinkMintRead`.
    """

    id: int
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


class ShareLinkMintRead(ShareLinkRead):
    """The one response that carries the credential: what minting returns.

    Gated on ``binder.share`` (or the delivery routes that mint on the
    caller's behalf), so the token reaches the caller that just created it and
    nowhere else.
    """

    token: str
    url: str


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
    #: Minted by this call, so it carries the token and URL.
    share: ShareLinkMintRead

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

    #: The printable in-cab card the QR sits on — carrier identity, the code,
    #: and the FMCSA citation an officer asks for. Same contract as the keys
    #: above: ``None`` when the render or the upload did not land.
    qr_card_s3_key: str | None = None
    qr_card_filename: str | None = None
    qr_card_mime: str | None = None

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


class BinderDocumentRuleRead(BaseModel):
    """One row of the carrier's binder document list."""

    document_type: str
    #: ``truck`` | ``trailer`` | ``carrier`` | ``driver``
    layer: str
    enabled: bool = True
    #: What a human reads — the global-document prefix already stripped. Read
    #: side only; the writer sends ``document_type``.
    display_name: str | None = None
    #: False when this type is no longer in the carrier's required-documents
    #: config and survives only because somebody made a decision about it. The
    #: settings UI greys the row rather than hiding it, so the decision stays
    #: findable.
    is_required: bool = True


class BinderCoverPageRead(BaseModel):
    enabled: bool = True
    #: Whether a logo has been uploaded. The key itself is not published — the
    #: object is served through the API so an expired link leaves no working
    #: image URL behind.
    has_logo: bool = False
    company_name: str | None = None
    address: str | None = None
    phone: str | None = None
    email: str | None = None
    show_vehicle_details: bool = True
    button_label: str
    compliance_note: str | None = None


class BinderCoverPageUpdate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool | None = None
    company_name: str | None = None
    address: str | None = None
    phone: str | None = None
    email: str | None = None
    show_vehicle_details: bool | None = None
    button_label: str | None = None
    compliance_note: str | None = None


class BinderSettingsRead(BaseModel):
    share_ttl_hours: int
    include_driver_documents: bool
    allow_share_links: bool
    #: Every configurable type with its state — seeded from the carrier's
    #: required-documents config, so this is the whole binder rather than only
    #: the rows somebody has already edited.
    documents: list[BinderDocumentRuleRead] = Field(default_factory=list)
    cover_page: BinderCoverPageRead


class BinderDocumentRuleUpdate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    document_type: str = Field(min_length=1, max_length=255)
    layer: str = "truck"
    enabled: bool = True


class BinderSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    share_ttl_hours: int | None = None
    include_driver_documents: bool | None = None
    allow_share_links: bool | None = None
    #: The whole list, not a patch: the settings screen renders every row and
    #: submits every row, and a partial update has no way to express "this type
    #: is no longer configured".
    documents: list[BinderDocumentRuleUpdate] | None = None
    cover_page: BinderCoverPageUpdate | None = None


# ---------------------------------------------------------------------------
# Per-truck document management
# ---------------------------------------------------------------------------


class BinderSlotDocumentRead(BaseModel):
    """One document filling a slot on the manager screen."""

    document_id: int
    status: str
    issue_date: datetime | None = None
    expiry_date: datetime | None = None
    days_to_expiry: int | None = None
    is_expiring_soon: bool = False
    is_pending_review: bool = False
    #: The newest of the slot's live documents — the one the row's summary
    #: reads. Always false on an expired copy.
    is_current: bool = True
    files: list[BinderFileRead] = Field(default_factory=list)


class BinderVehicleDocumentRead(BaseModel):
    """One row of a truck's binder, as the manager screen renders it.

    Deliberately not ``BinderDocumentRead``: that shape describes a document
    that exists, and half of what a manager works from here is the slots that
    do not — the enabled type with nothing behind it, which is the row they are
    about to upload against.

    A row is a *type*, and a type can hold several documents. ``documents``
    carries all of them, newest first; the flat ``document_id`` / ``files`` /
    expiry fields describe the newest one, so a client that only ever shows one
    document per row keeps working unchanged.
    """

    document_type: str
    display_name: str
    layer: str
    enabled: bool
    #: True when this truck carries an explicit decision rather than inheriting
    #: the fleet default. Lets the UI mark the row as overridden.
    is_overridden: bool = False
    #: Every live document of this type, newest first. Empty when the slot is a
    #: gap.
    documents: list[BinderSlotDocumentRead] = Field(default_factory=list)
    #: Copies of this type still on file that no longer count because they
    #: expired, newest first and only the newest few — listed whether or not
    #: the slot is filled. On a gap, the first is the document ``expiry_date``
    #: below comes from. ``None`` where this deploy cannot list them, which is
    #: not the same answer as ``[]``, none on file.
    expired_documents: list[BinderSlotDocumentRead] | None = None
    #: How many expired copies there are in all, listed or not; ``None``
    #: alongside ``expired_documents``.
    expired_document_count: int | None = None
    #: The newest document in the slot, flattened. Absent when the slot is empty.
    document_id: int | None = None
    status: str | None = None
    issue_date: datetime | None = None
    expiry_date: datetime | None = None
    days_to_expiry: int | None = None
    is_expiring_soon: bool = False
    is_pending_review: bool = False
    files: list[BinderFileRead] = Field(default_factory=list)
    #: ``missing`` | ``expired`` | ``None`` when the slot is filled.
    gap_reason: str | None = None


class BinderVehicleDocumentsRead(BaseModel):
    vehicle_id: int
    unit_number: str
    documents: list[BinderVehicleDocumentRead] = Field(default_factory=list)


class BinderDocumentToggleUpdate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    document_type: str = Field(min_length=1, max_length=255)
    layer: str = "truck"
    enabled: bool


class BinderDocumentToggleBulkUpdate(BinderDocumentToggleUpdate):
    #: Which trucks the one decision applies to.
    vehicle_ids: list[int] = Field(min_length=1, max_length=500)


class BinderBulkToggleResult(BaseModel):
    updated: int


class BinderDocumentUploadResult(BaseModel):
    """One document filed against one truck."""

    document_id: int
    document_type: str
    vehicle_id: int
    unit_number: str
    #: Always ``pending_review``. Named rather than implied so a reply can say
    #: so: the file is in the binder, and Safety has not signed off on it yet.
    status: str


class BinderBulkUploadOutcome(BaseModel):
    vehicle_id: int
    unit_number: str | None = None
    document_id: int | None = None
    #: ``uploaded``, ``shared`` (this truck reads the document another truck in
    #: the same batch filed — a carrier-layer type is one piece of paper for the
    #: whole fleet), or the reason it was not filed.
    status: str
    detail: str | None = None


class BinderBulkUploadResult(BaseModel):
    """One file, many trucks — reported per truck.

    Partial success is the normal outcome, not an error: a manager selecting
    forty units may have archived one of them this morning. Every truck gets a
    row, and the caller is told which ones did not take.
    """

    document_type: str
    #: Documents created. A carrier-layer upload across forty trucks creates
    #: one, because the carrier has one operating authority.
    uploaded: int
    #: Trucks the file did not reach. Counted from the outcomes rather than
    #: subtracted from the request, so a truck sharing another's document does
    #: not read as a failure.
    failed: int
    results: list[BinderBulkUploadOutcome] = Field(default_factory=list)


class BinderDocumentDeliveryRead(BaseModel):
    """One binder document, addressed for the agent's file-delivery tool."""

    document_id: int
    document_type: str
    display_name: str
    #: ``None`` when the file is not reachable in storage — absent rather than
    #: broken, for the same reason the delivery payload nulls its keys.
    s3_key: str | None = None
    filename: str
    mime_type: str
    expiry_date: datetime | None = None
    #: Browser-facing route. Streams binary, so it is of no use to an agent.
    download_url: str


# ---------------------------------------------------------------------------
# The QR card
# ---------------------------------------------------------------------------


class BinderQrCardRead(BaseModel):
    """Everything needed to draw or print the in-cab QR card.

    The web apps draw the card from these fields and the server prints it from
    the same ones, so the printed copy and the previewed one cannot disagree
    about a phone number.
    """

    #: Minted or reused by this call, which is gated on ``binder.share`` — and
    #: ``share_url`` below carries the same token anyway.
    share: ShareLinkMintRead
    cover: BinderCoverPageRead
    unit_number: str
    usdot_number: str | None = None
    mc_number: str | None = None
    #: What the QR encodes — the public binder URL.
    share_url: str
    #: Browser-facing routes for the bare code and the printable card.
    qr_png_url: str
    qr_card_pdf_url: str
    #: S3 keys for the agent's file-delivery tool. ``None`` when the object did
    #: not land in storage.
    qr_s3_key: str | None = None
    qr_filename: str
    qr_card_s3_key: str | None = None
    qr_card_filename: str


# ``VehicleReadinessRead`` references ``ExpiringDocumentRead`` before it is
# defined, which Pydantic resolves on this call rather than at class creation.
VehicleReadinessRead.model_rebuild()
