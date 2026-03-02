from typing import Optional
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


class UserUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    email: Optional[str] = None
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    password: Optional[str] = None
    current_password: Optional[str] = None
