from uuid import UUID

from pydantic import ConfigDict
from sqlmodel import SQLModel

from src.db.models.user import UserBase, UserRole


class UserPublic(UserBase):
    id: int
    uuid: UUID
    google_picture: str | None
    role: UserRole
    permissions: list[str] = []
    telegram_chat_id: str | None = None


class UserUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    email: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    password: str | None = None
    current_password: str | None = None
    telegram_chat_id: str | None = None
