from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, model_validator


class ContactType(StrEnum):
    client = "client"
    driver = "driver"


class ContactCreate(BaseModel):
    contact_type: ContactType
    carrier_id: int | None = None
    driver_id: int | None = None
    name: str | None = None
    email: str | None = None
    phone_number: str | None = None
    telegram_id: str | None = None
    telegram_username: str | None = None
    avatar_url: str | None = None
    additional_attributes: dict | None = None
    custom_attributes: dict | None = None

    @model_validator(mode="after")
    def validate_contact_type_id(self):
        if self.contact_type == ContactType.client and not self.carrier_id:
            raise ValueError("carrier_id is required when contact_type is 'client'")
        if self.contact_type == ContactType.driver and not self.driver_id:
            raise ValueError("driver_id is required when contact_type is 'driver'")
        return self


class ContactUpdate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    carrier_id: int | None = None
    driver_id: int | None = None
    name: str | None = None
    email: str | None = None
    phone_number: str | None = None
    telegram_id: str | None = None
    telegram_username: str | None = None
    avatar_url: str | None = None
    is_guest: bool | None = None
    custom_attributes: dict | None = None


class ContactRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    carrier_id: int | None
    driver_id: int | None
    name: str | None
    email: str | None
    phone_number: str | None
    telegram_id: str | None
    telegram_username: str | None
    avatar_url: str | None
    is_blocked: bool
    is_guest: bool
    additional_attributes: dict
    custom_attributes: dict
    created_at: datetime
    updated_at: datetime | None


class ContactMerge(BaseModel):
    """Merge another contact into this one. All conversations from the
    source contact will be reassigned to the target contact."""

    source_contact_id: int
