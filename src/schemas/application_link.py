"""Schemas for the universal driver application link feature."""

from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    field_validator,
    model_validator,
)


class ApplicationLinkRead(BaseModel):
    """Response schema for the carrier's universal application link."""

    enabled: bool
    token: str
    url: str


class ApplicationLinkUpdate(BaseModel):
    """Body schema for PATCH .../application-link."""

    model_config = ConfigDict(extra="ignore")

    enabled: bool | None = None
    regenerate: bool | None = None


class UniversalApplicationStart(BaseModel):
    """Public intake payload — minimal info to create a lead."""

    first_name: str = Field(min_length=1, max_length=100)
    last_name: str = Field(min_length=1, max_length=100)
    email: EmailStr | None = Field(default=None, max_length=255)
    phone: str | None = Field(default=None, max_length=50)
    sms_consent: bool | None = None

    @field_validator("email", mode="before")
    @classmethod
    def blank_email_to_none(cls, v: str | None) -> str | None:
        """Treat empty/whitespace-only strings as not-provided."""
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("phone", mode="before")
    @classmethod
    def blank_phone_to_none(cls, v: str | None) -> str | None:
        """Treat empty/whitespace-only strings as not-provided."""
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @model_validator(mode="after")
    def require_email_or_phone(self) -> "UniversalApplicationStart":
        if not self.email and not self.phone:
            raise ValueError("At least one of email or phone is required.")
        return self


class UniversalLandingInfo(BaseModel):
    """Response for GET /public/apply/start/{carrier_token}."""

    client_name: str
