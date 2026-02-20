from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import ConfigDict
from sqlmodel import SQLModel

from src.db.models.application import ApplicationSectionStatus


class ApplicationSectionUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    data: dict
    status: Optional[ApplicationSectionStatus] = ApplicationSectionStatus.incomplete


class ApplicationSectionRead(SQLModel):
    id: int
    driver_id: int
    section_id: str
    data: dict
    status: ApplicationSectionStatus
    is_locked: bool
    locked_at: Optional[datetime] = None
    created_at: datetime
    updated_at: Optional[datetime] = None


class ApplicationSignatureCreate(SQLModel):
    signer_name: str
    signature_data: str


class ApplicationSignatureRead(SQLModel):
    id: int
    driver_id: int
    signer_name: str
    signature_data: str
    ip_address: Optional[str] = None
    signed_at: datetime
    created_at: datetime
