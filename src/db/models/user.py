from typing import Optional

from sqlmodel import Field, SQLModel

from .base import CRUDMixin, TimestampMixin


class User(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "users"

    id: Optional[int] = Field(default=None, primary_key=True)
    email: str = Field(index=True, unique=True, max_length=255)
