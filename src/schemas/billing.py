"""Schemas for the carrier-owner billing (balance / topups / ledger) API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, field_validator, model_validator
from sqlmodel import SQLModel


class BillingAccountCarrierRead(BaseModel):
    """A carrier covered by a billing account, for the account switcher label."""

    carrier_id: int
    carrier_name: str


class BillingAccountRead(BaseModel):
    """One billing account the caller may act on.

    A billing manager delegated by several carrier owners has one of these per
    owner — each with its own balance, subscription and permit-card pool.  The
    settings UI lists them so the person can see *whose* account is on screen
    and switch, instead of silently getting whichever one the API resolved.
    """

    owner_id: int
    owner_name: str
    owner_email: str
    # True for the caller's own account (carriers they fund themselves).
    is_self: bool
    # The non-deleted carriers this account covers for the caller. Named in the
    # UI so "which carrier am I looking at?" is answerable at a glance.
    carriers: list[BillingAccountCarrierRead]


class BalanceRead(BaseModel):
    balance_cents: int
    currency: str = "usd"
    default_payment_method_id: str | None = None
    has_payment_method: bool = False
    min_topup_cents: int
    updated_at: datetime | None = None


class PaymentMethodRead(BaseModel):
    id: str
    brand: str | None = None
    last4: str | None = None
    exp_month: int | None = None
    exp_year: int | None = None
    is_default: bool = False


class TopupCreate(BaseModel):
    amount_cents: int = Field(..., gt=0, description="Top-up amount in cents")
    # A Stripe PaymentMethod id — either a saved card or a token freshly created
    # client-side via Stripe.js (`stripe.createPaymentMethod`). Raw card details
    # never reach the backend.
    payment_method_id: str = Field(..., description="Stripe PaymentMethod id")
    # Save a newly-tokenized card to the customer for future reuse.
    save_card: bool = Field(default=False)


class TopupRead(SQLModel):
    id: int
    user_id: int
    amount_cents: int
    status: str
    is_auto: bool = False
    stripe_payment_intent_id: str | None = None
    card_brand: str | None = None
    card_last4: str | None = None
    receipt_number: str | None = None
    has_receipt: bool = False
    created_at: datetime | None = None


class AutoTopupRead(BaseModel):
    """The owner's auto top-up configuration + last-run status.

    ``enabled`` reflects the raw toggle; ``is_active`` is True only when the
    configuration is complete enough to actually fire (a saved card and a valid
    threshold/amount).  ``last_error`` carries the most recent failure (e.g. a
    declined card) so the UI can prompt the owner to fix it.
    """

    enabled: bool = False
    is_active: bool = False
    threshold_cents: int | None = None
    amount_cents: int | None = None
    payment_method_id: str | None = None
    last_attempt_at: datetime | None = None
    last_error: str | None = None
    min_topup_cents: int


class AutoTopupUpdate(BaseModel):
    """Save the owner's auto top-up configuration.

    When ``enabled`` is True the other fields are required and validated; when
    False they may be omitted (the rule simply won't fire).  ``threshold_cents``
    is the balance at/below which a top-up triggers; ``amount_cents`` is how much
    to add and must clear the platform minimum.

    Turning the rule **off** must always work.  The settings card sends whatever
    is in its fields along with the switch, and a half-typed amount (0, or a
    negative threshold) used to be refused with a 422 — leaving auto top-up on
    while the switch showed off.  So the numbers are only held to their ranges
    when enabling; when disabling, a value out of range is dropped instead.
    """

    enabled: bool
    threshold_cents: int | None = None
    amount_cents: int | None = None
    payment_method_id: str | None = Field(default=None, max_length=255)

    @model_validator(mode="after")
    def _ranges_apply_when_enabling(self) -> AutoTopupUpdate:
        threshold_ok = self.threshold_cents is None or self.threshold_cents >= 0
        amount_ok = self.amount_cents is None or self.amount_cents > 0
        if self.enabled:
            if not threshold_ok:
                raise ValueError("threshold_cents must be 0 or more")
            if not amount_ok:
                raise ValueError("amount_cents must be greater than 0")
        else:
            if not threshold_ok:
                self.threshold_cents = None
            if not amount_ok:
                self.amount_cents = None
        return self


class LedgerEntryRead(SQLModel):
    id: int
    user_id: int
    entry_type: str
    amount_cents: int
    balance_after_cents: int
    description: str
    carrier_id: int | None = None
    # Name of the carrier whose operation triggered this entry (null for direct
    # topups / entries with no carrier).  Resolved from ``carrier_id`` at read
    # time — not a stored column on the ledger row.
    carrier_name: str | None = None
    driver_id: int | None = None
    topup_id: int | None = None
    reference: str | None = None
    created_at: datetime | None = None


class BillingDetailsRead(BaseModel):
    """The owner's saved billing details (the receipt "Bill to" block).

    ``is_saved`` is False when the owner hasn't saved details yet — the fields
    are then a best-effort prefill from the user's profile and the UI shows the
    form in editable mode rather than as a saved record.
    """

    is_saved: bool = False
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    address_line1: str | None = None
    address_line2: str | None = None
    city: str | None = None
    state: str | None = None
    postal_code: str | None = None
    country: str | None = None


class BillingDetailsUpdate(BaseModel):
    """Save/replace the owner's billing details.

    Name + full address are required (line 2, email, and phone are optional);
    values are trimmed so blank-but-present strings don't pass the min-length
    check.
    """

    name: str = Field(..., min_length=1, max_length=255)
    email: str | None = Field(default=None, max_length=255)
    phone: str | None = Field(default=None, max_length=32)
    address_line1: str = Field(..., min_length=1, max_length=255)
    address_line2: str | None = Field(default=None, max_length=255)
    city: str = Field(..., min_length=1, max_length=128)
    state: str = Field(..., min_length=1, max_length=128)
    postal_code: str = Field(..., min_length=1, max_length=32)
    country: str = Field(..., min_length=1, max_length=128)

    @field_validator(
        "name",
        "email",
        "phone",
        "address_line1",
        "address_line2",
        "city",
        "state",
        "postal_code",
        "country",
        mode="before",
    )
    @classmethod
    def _trim(cls, v: object) -> object:
        if isinstance(v, str):
            v = v.strip()
            return v or None
        return v


class ReceiptUrlRead(BaseModel):
    url: str


class BalanceAlert(BaseModel):
    """Inline alert returned by a screening run when the debit left the
    carrier-owner's prepaid balance negative.

    Surfaced in the screening response so the frontend can show a banner to
    whoever ran the query, immediately.  ``can_topup`` is True only when the
    actor is the billing owner whose balance was debited — they see a button to
    :data:`topup_url`.  Everyone else (non-owner members) sees a "Notify owner"
    button that calls ``POST /carriers/{client_id}/billing/notify-owner``.
    """

    balance_cents: int
    is_negative: bool = True
    can_topup: bool = False
    topup_url: str = "/settings/balance"


class NotifyOwnerResult(BaseModel):
    """Result of a member asking the carrier's billing owner to add funds."""

    notified: int
