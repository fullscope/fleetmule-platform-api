"""Carrier (tenant) Pydantic schemas — RBAC v2 canonical naming (RBV2.4).

``CarrierCreate`` / ``CarrierRead`` are the canonical names going forward.
The backward-compat aliases ``ClientCreate`` and ``ClientRead`` are re-exported
here so that legacy imports remain valid through RBV2.7 (policy §5).

``CarrierMemberRead``, ``CarrierMemberAssignRole``, ``CarrierMemberInvite``
support the new member-management endpoints.

``CarrierRoleRead``, ``CarrierRoleCreate``, ``CarrierRoleUpdate``,
``CarrierPermissionRead`` support the custom-role management endpoints.
"""

from datetime import datetime

from fleetmule_core.models.carrier import AuthorityStatus, CarrierLifecycleStatus
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlmodel import SQLModel

from src.utils.email_address import normalize_email_field

# ---------------------------------------------------------------------------
# Carrier (tenant) schemas — canonical names
# ---------------------------------------------------------------------------


class CarrierCreate(SQLModel):
    """Body schema for POST /api/v1/carriers."""

    name: str
    usdot_number: str
    mc_number: str | None = None
    address: str | None = None
    city: str | None = None
    state: str | None = None
    zip_code: str | None = None
    phone: str | None = Field(default=None, max_length=32)
    authority_status: AuthorityStatus = AuthorityStatus.active


class OwnerSummary(BaseModel):
    """Lightweight summary of a carrier's single billing owner.

    Nested on :class:`CarrierRead` so the frontend can render "Owned by ..."
    and the Transfer Ownership UI without an extra round trip.
    """

    id: int
    email: str
    first_name: str
    last_name: str | None = None


class CarrierRead(SQLModel):
    """Response schema for carrier endpoints."""

    id: int
    name: str
    usdot_number: str
    mc_number: str | None = None
    address: str | None = None
    city: str | None = None
    state: str | None = None
    zip_code: str | None = None
    phone: str | None = Field(default=None, max_length=32)
    authority_status: AuthorityStatus
    active_driver_count: int = 0
    active_vehicle_count: int = 0
    client_since_date: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    settings: dict | None = None
    owner_id: int | None = None
    owner: OwnerSummary | None = None
    system_automations_pausable: bool = False


# ---------------------------------------------------------------------------
# Member management schemas
# ---------------------------------------------------------------------------


class CarrierMemberRead(SQLModel):
    """Read schema for a carrier member (user + roles)."""

    user_id: int
    email: str
    first_name: str
    last_name: str | None = None
    roles: list[str]
    # ``has_telegram`` means *reachable*, not merely linked: a member whose
    # Telegram account was deleted or who blocked the bot reads False here and
    # True in ``telegram_disconnected``, which is what lets a screen say
    # "disconnected" rather than "not linked". Fill all three with
    # ``utils.telegram_link.telegram_link_fields``.
    has_telegram: bool = False
    telegram_disconnected: bool = False
    telegram_disconnected_reason: str | None = None


class CarrierMemberAssignRole(BaseModel):
    """Body for POST /carriers/{carrier_id}/members/{user_id}/roles."""

    model_config = ConfigDict(extra="ignore")

    carrier_role_name: str


class CarrierMemberInvite(BaseModel):
    """Body for POST /carriers/{carrier_id}/members/invite."""

    model_config = ConfigDict(extra="ignore")

    email: str
    carrier_role_name: str

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, v: object) -> object:
        # Stored and matched trimmed and lowercased (ENG-1023).
        return normalize_email_field(v)


class CarrierTransferOwnership(BaseModel):
    """Body for POST /carriers/{carrier_id}/transfer-ownership."""

    model_config = ConfigDict(extra="ignore")

    new_owner_user_id: int


class CarrierClosedRead(BaseModel):
    """What archiving or deleting a carrier did to its members.

    ``caller_deactivated`` is set when the caller was one of them — a carrier
    owner closing their only carrier — so the client can sign them out rather
    than wait for the next request to 401.
    """

    deactivated_user_ids: list[int]
    caller_deactivated: bool


class AdminCarrierRead(CarrierRead):
    """Extended carrier schema for admin listing with member count."""

    member_count: int = 0
    status: CarrierLifecycleStatus = CarrierLifecycleStatus.active
    archived_at: datetime | None = None
    deleted_at: datetime | None = None


# ---------------------------------------------------------------------------
# Carrier role schemas (custom roles)
# ---------------------------------------------------------------------------


class CarrierRoleRead(BaseModel):
    """Response schema for a carrier role (built-in or custom)."""

    id: int
    name: str
    description: str | None = None
    is_system: bool
    carrier_id: int | None = None
    permissions: list[str]


class CarrierRoleCreate(BaseModel):
    """Body for POST /carriers/{carrier_id}/roles."""

    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1, max_length=50)
    description: str | None = None
    permission_keys: list[str]

    @field_validator("name", mode="before")
    @classmethod
    def strip_and_reject_blank_name(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("name must not be blank or whitespace-only")
        return v

    @field_validator("description", mode="before")
    @classmethod
    def strip_description(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return v.strip() or None


class CarrierRoleUpdate(BaseModel):
    """Body for PUT /carriers/{carrier_id}/roles/{role_id}."""

    model_config = ConfigDict(extra="ignore")

    description: str | None = None
    permission_keys: list[str]


class CarrierPermissionRead(BaseModel):
    """Response schema for a single carrier permission catalog entry."""

    key: str
    description: str | None = None
    category: str


# ---------------------------------------------------------------------------
# Backward-compat aliases (remove in RBV2.7 — policy §5)
# ---------------------------------------------------------------------------

# Legacy code that does ``from src.schemas.carrier import ClientCreate`` keeps working.
ClientCreate = CarrierCreate
ClientRead = CarrierRead
