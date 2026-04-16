from uuid import UUID

from fleetmule_core.models.user import UserBase, UserRole
from fleetmule_core.utils.phone import normalize_e164
from pydantic import ConfigDict, field_validator
from sqlmodel import SQLModel


class UserClientMembershipRead(SQLModel):
    client_id: int
    client_name: str
    access_scope: str


class UserPublic(UserBase):
    id: int
    uuid: UUID
    google_picture: str | None
    # DP.7c: role may be NULL once users.role column is dropped.
    role: UserRole | None = None
    permissions: list[str] = []
    system_permissions: list[str] = []
    telegram_chat_id: str | None = None
    client_memberships: list[UserClientMembershipRead] = []
    # DP.7b: junction-computed fields — authoritative source for role checks.
    is_admin: bool = False
    roles: list[str] = []


class UserUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    email: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    password: str | None = None
    current_password: str | None = None
    telegram_chat_id: str | None = None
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
