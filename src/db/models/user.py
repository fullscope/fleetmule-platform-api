from typing import Optional
from uuid import UUID, uuid4

from sqlmodel import Field, SQLModel

from .base import CRUDMixin, TimestampMixin
from .enums import CIEnum


class UserRole(CIEnum):
    super_admin = "super_admin"
    admin = "admin"
    manager = "manager"
    recruiter = "recruiter"
    client = "client"
    dispatcher = "dispatcher"
    compliance_officer = "compliance_officer"


class UserBase(SQLModel):
    email: str = Field(unique=True, index=True, nullable=False, max_length=255)
    first_name: str = Field(max_length=100)
    last_name: Optional[str] = Field(default=None, max_length=100)

    is_active: bool = Field(default=True, index=True)
    role: UserRole = Field(default=UserRole.manager)


class User(UserBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "users"

    id: Optional[int] = Field(default=None, primary_key=True)
    uuid: UUID = Field(
        default_factory=uuid4, sa_column_kwargs={"unique": True, "index": True}
    )

    hashed_password: Optional[str] = Field(default=None)
    google_id: Optional[str] = Field(default=None, unique=True, index=True)
    google_picture: Optional[str] = Field(default=None)

    @property
    def is_admin(self) -> bool:
        return self.role in {UserRole.admin, UserRole.super_admin}

    @property
    def is_authenticated(self) -> bool:
        return True
