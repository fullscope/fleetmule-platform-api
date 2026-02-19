from uuid import UUID

from src.db.models.user import UserBase


class UserPublic(UserBase):
    id: int
    uuid: UUID
    google_picture: str | None


class UserUpdate(UserBase):
    email: str | None
    first_name: str | None
    last_name: str | None
    password: str | None
