from uuid import UUID

from fleetmule_core.models.user import UserBase, UserRole
from pydantic import ConfigDict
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
