"""Request/response shapes for screening-provider credentials.

Screening keeps its own routes rather than reusing ``CarrierIntegrationCreate``
even though it shares the ``carrier_integrations`` table. That schema is built
around one ``api_token`` plus a growing list of optional provider-specific
columns (``company_name``, ``quickmanage_client_id``, …); routing three more
vendors through it would mean four more optional fields and four more
``if provider == …`` branches — the same one-shape-fits-all overloading that
made the credential vault the wrong home in the first place.

What screening inherits instead is the part that matters: the table, the
``uq_carrier_provider`` constraint, Fernet encryption, and the rule that no
response ever carries a secret. Values are validated against the field specs
in ``fleetmule_core.services.screening_credential_service`` rather than against
a hand-written model per vendor, so adding a vendor is a spec entry.
"""

from __future__ import annotations

from typing import Any

from pydantic import ConfigDict
from sqlmodel import SQLModel


class ScreeningFieldSpecRead(SQLModel):
    """One input the connect form should render."""

    name: str
    label: str
    secret: bool
    required: bool
    placeholder: str = ""
    help: str = ""
    multi: bool = False


class ScreeningProviderSpecRead(SQLModel):
    """A vendor's full field list, for a form the web app generates."""

    provider: str
    label: str
    help: str = ""
    fields: list[ScreeningFieldSpecRead]


class ScreeningCredentialsUpdate(SQLModel):
    """Values for one vendor, keyed by spec field name.

    Free-form because the field set is the spec's to define. The route rejects
    unknown keys rather than silently dropping them — a typo'd field name must
    not look like a successful save.
    """

    model_config = ConfigDict(extra="forbid")

    values: dict[str, Any]


class ScreeningIntegrationRead(SQLModel):
    """A vendor's connection state for one carrier.

    Carries the non-secret config back so the form can be re-opened populated,
    and a ``has_secret`` boolean in place of the secret itself. There is no
    route that returns the secret — unlike ``ClientCredentialDetailRead``,
    which declared ``password: str`` and served it to anyone with
    ``credentials.view``.
    """

    provider: str
    label: str
    connected: bool
    configured: bool
    #: Required spec fields with no usable value yet. Empty when configured.
    missing_fields: list[str] = []
    #: Whether a secret is stored. Never the secret.
    has_secret: bool = False
    #: Non-secret values only, keyed by spec field name.
    config: dict[str, Any] = {}
    status: str | None = None
    last_error: str | None = None


class ScreeningValidateResult(SQLModel):
    """Outcome of a live credential check against the vendor.

    Mirrors the telematics ``ValidateResult`` contract: a failed check is
    ``valid=False`` with an ``error``, never an exception — the route must not
    500 when a vendor rejects a password.
    """

    valid: bool
    error: str | None = None
