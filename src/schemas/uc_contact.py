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
    # Populated by conversation endpoints when the linked driver is in a
    # hiring-pipeline lifecycle stage (lead/screening/background_check/
    # offer/onboarding). Frontend uses it to show a "Candidate" badge.
    is_candidate: bool = False
    additional_attributes: dict
    custom_attributes: dict
    created_at: datetime
    updated_at: datetime | None


class ContactMerge(BaseModel):
    """Merge another contact into this one. All conversations from the
    source contact will be reassigned to the target contact."""

    source_contact_id: int


class ContactMergeResponse(BaseModel):
    """Result of merging a source (guest) contact into a target contact.

    `target_conversation_id` identifies the conversation the UI should
    navigate to after the merge. When the target contact already had a
    conversation, this is the ID that the source conversation's messages
    were merged into. When the target had no existing conversations, the
    source conversation is reassigned and its ID is returned.
    """

    contact: ContactRead
    target_conversation_id: int | None = None
