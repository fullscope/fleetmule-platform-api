from datetime import datetime

from pydantic import field_validator
from sqlmodel import SQLModel

_SIGNATURE_DATA_MAX_LENGTH = 500_000
_SIGNATURE_DATA_PREFIX = "data:image/"


class ApplicationSignatureCreate(SQLModel):
    signer_name: str
    signature_data: str | None = None
    send_copy_email: str | None = None

    @field_validator("signature_data")
    @classmethod
    def validate_signature_data(cls, v: str | None) -> str | None:
        if v is None:
            return v
        if len(v) > _SIGNATURE_DATA_MAX_LENGTH:
            raise ValueError(
                f"signature_data exceeds maximum allowed size of {_SIGNATURE_DATA_MAX_LENGTH} characters"
            )
        if not v.startswith(_SIGNATURE_DATA_PREFIX):
            raise ValueError(
                "signature_data must be a valid image data URI starting with 'data:image/'"
            )
        return v


class ApplicationSignatureRead(SQLModel):
    id: int
    driver_id: int
    signer_name: str
    signature_data: str | None = None
    ip_address: str | None = None
    signed_at: datetime
    created_at: datetime
