from datetime import datetime

from fleetmule_core.models.user import SystemRoleEnum
from fleetmule_core.utils.phone import normalize_e164
from pydantic import ConfigDict, field_validator
from sqlmodel import SQLModel


class PermissionRead(SQLModel):
    id: int
    key: str
    name: str
    description: str | None = None
    category: str
    is_active: bool


class RoleRead(SQLModel):
    id: int
    key: str
    name: str
    description: str | None = None
    is_system: bool
    permissions: list[PermissionRead] = []


class RoleCreate(SQLModel):
    key: str
    name: str
    description: str | None = None
    permission_ids: list[int]


class RolePermissionsUpdate(SQLModel):
    permission_ids: list[int]


class UserAdminRead(SQLModel):
    id: int
    email: str
    first_name: str
    last_name: str | None = None
    role: str | None = None
    is_active: bool
    created_at: datetime
    has_google_login: bool
    last_active_at: datetime | None = None


class UserAdminCreate(SQLModel):
    email: str
    first_name: str
    last_name: str | None = None
    role: SystemRoleEnum
    password: str | None = None


class UserAdminUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    role: SystemRoleEnum | None = None
    is_active: bool | None = None
    first_name: str | None = None
    last_name: str | None = None
    whatsapp_phone: str | None = None

    @field_validator("whatsapp_phone", mode="before")
    @classmethod
    def normalize_whatsapp_phone(cls, v: str | None) -> str | None:
        if v is None:
            return None
        try:
            return normalize_e164(v)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc


class PasswordReset(SQLModel):
    new_password: str


class UserClientAssign(SQLModel):
    client_ids: list[int]
    access_scope: str | None = "full"


class UserClientMembershipRead(SQLModel):
    id: int
    user_id: int
    client_id: int
    access_scope: str
    created_at: datetime


class PlatformStatistics(SQLModel):
    """Aggregate platform-wide statistics for the super admin panel."""

    total_carriers: int
    total_users: int
    total_active_drivers: int
    total_active_vehicles: int
