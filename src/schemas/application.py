from datetime import datetime
from typing import Optional

from sqlmodel import SQLModel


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
