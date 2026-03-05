from datetime import datetime

from sqlmodel import SQLModel


class ApplicationSignatureCreate(SQLModel):
    signer_name: str
    signature_data: str | None = None
    send_copy_email: str | None = None


class ApplicationSignatureRead(SQLModel):
    id: int
    driver_id: int
    signer_name: str
    signature_data: str | None = None
    ip_address: str | None = None
    signed_at: datetime
    created_at: datetime
