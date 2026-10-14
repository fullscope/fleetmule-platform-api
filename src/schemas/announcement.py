from datetime import datetime

from pydantic import ConfigDict, field_validator
from sqlmodel import Field, SQLModel


class AnnouncementCreate(SQLModel):
    title: str = Field(min_length=1, max_length=255)
    content: str = Field(min_length=1)
    is_published: bool = False


class AnnouncementUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")
    title: str | None = Field(default=None, min_length=1, max_length=255)
    content: str | None = Field(default=None, min_length=1)
    is_published: bool | None = None

    @field_validator("title", "content", "is_published", mode="before")
    @classmethod
    def _reject_null(cls, v):
        # Validators skip omitted fields, so this refuses only an explicit
        # null, which would otherwise reach a NOT NULL column as a 500.
        if v is None:
            raise ValueError("cannot be null; omit the field to leave it unchanged")
        return v


class AnnouncementRead(SQLModel):
    id: int
    title: str
    content: str
    is_published: bool
    published_at: datetime | None = None
    created_by_id: int | None = None
    created_at: datetime
    updated_at: datetime | None = None
    is_viewed: bool = False


class AnnouncementUnreadCountResponse(SQLModel):
    count: int


class AnnouncementImageUploadResponse(SQLModel):
    url: str
    filename: str
