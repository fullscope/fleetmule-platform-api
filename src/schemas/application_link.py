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
    #: The bare link, with no attribution tags on it.
    url: str
    #: Custom ``utm_source`` names this carrier has saved, on top of the
    #: presets the dialog offers. Persisted so a recruiter who tags a link
    #: "career-fair-dallas" once can pick it again next month rather than
    #: retyping it and creating "Career Fair Dallas" as a second channel.
    custom_sources: list[str] = Field(default_factory=list)


class ApplicationLinkUpdate(BaseModel):
    """Body schema for PATCH .../application-link."""

    model_config = ConfigDict(extra="ignore")

    enabled: bool | None = None
    regenerate: bool | None = None
    #: Replaces the saved custom source list wholesale (the dialog owns the
    #: whole list, so a partial update would just be a merge the client would
    #: have to compute anyway).
    custom_sources: list[str] | None = Field(default=None, max_length=20)

    @field_validator("custom_sources")
    @classmethod
    def _clean_sources(cls, v: list[str] | None) -> list[str] | None:
        """Trim, drop blanks, and de-duplicate case-insensitively.

        Two spellings of the same channel split its numbers in half, which is
        the one thing this feature exists to prevent.
        """
        if v is None:
            return None
        seen: set[str] = set()
        cleaned: list[str] = []
        for raw in v:
            name = (raw or "").strip()[:100]
            if not name or name.lower() in seen:
                continue
            seen.add(name.lower())
            cleaned.append(name)
        return cleaned


class UniversalApplicationStart(BaseModel):
    """Public intake payload — minimal info to create a lead."""

    first_name: str = Field(min_length=1, max_length=100)
    last_name: str = Field(min_length=1, max_length=100)
    email: EmailStr | None = Field(default=None, max_length=255)
    phone: str | None = Field(default=None, max_length=50)
    sms_consent: bool | None = None

    # What the apply link was tagged with. Optional, and read off the URL by
    # the intake form. Carried here as well as in the driver portal's own apply
    # flow so attribution survives ``APP_DRIVER_PORTAL_APPLY_ENABLED`` being
    # flipped either way — a link printed on a flyer keeps working across that
    # switch, and should keep being attributable too.
    utm_source: str | None = Field(default=None, max_length=100)
    utm_medium: str | None = Field(default=None, max_length=100)
    utm_campaign: str | None = Field(default=None, max_length=100)
    #: Referring driver's account uuid, from the ``ref`` query parameter.
    ref: str | None = Field(default=None, max_length=64)

    def attribution_params(self) -> dict[str, str | None]:
        """The link tags, shaped for ``referral_service.resolve_attribution``."""
        return {
            "utm_source": self.utm_source,
            "utm_medium": self.utm_medium,
            "utm_campaign": self.utm_campaign,
            "ref": self.ref,
        }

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


class PublicApplyConfig(BaseModel):
    """Response for GET /public/apply/config — which flow a link should open.

    Exists so `APP_DRIVER_PORTAL_APPLY_ENABLED` is configured in ONE place.
    The carrier app's `/apply/start/:carrierToken` route has to make the same
    decision this API makes when it builds the link carriers copy, and a
    build-time `VITE_` flag would be a second copy that has to be kept in
    step by hand — set one and not the other and carriers hand out links the
    frontend then contradicts.

    Deliberately carrier-agnostic and unauthenticated: the flag is a global
    kill switch, not a per-carrier preference, so this endpoint takes no token
    and reveals nothing about any carrier. That also keeps it outside the
    `public_application_enabled` gate — a driver holding a link to a carrier
    that has paused hiring still gets routed to the right flow, which then
    tells them applications are closed.
    """

    driver_portal_apply_enabled: bool
    #: Base URL of the driver portal, so the caller doesn't need its own copy.
    driver_portal_base_url: str
