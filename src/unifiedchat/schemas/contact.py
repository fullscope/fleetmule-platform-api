from datetime import datetime

from pydantic import ConfigDict
from sqlmodel import SQLModel


class ContactCreate(SQLModel):
    name: str | None = None
    email: str | None = None
    phone_number: str | None = None
    identifier: str | None = None
    avatar_url: str | None = None
    additional_attributes: dict | None = None
    custom_attributes: dict | None = None


class ContactUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    account_id: int | None = None
    name: str | None = None
    email: str | None = None
    phone_number: str | None = None
    avatar_url: str | None = None
    custom_attributes: dict | None = None


class ContactRead(SQLModel):
    id: int
    account_id: int | None
    name: str | None
    email: str | None
    phone_number: str | None
    identifier: str | None
    avatar_url: str | None
    additional_attributes: dict
    custom_attributes: dict
    created_at: datetime
    updated_at: datetime | None
