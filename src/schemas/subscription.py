"""Schemas for the carrier-owner subscription API (plans, checkout, discounts).

Owner-facing (``/users/me/billing/subscription/*``) and super-admin-facing
(``/admin/subscription/*``) request/response models.  Money is integer cents.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Tier catalog
# ---------------------------------------------------------------------------
class SubscriptionTierRead(BaseModel):
    id: int
    position: int
    name: str
    max_trucks: int | None = None
    price_cents: int
    # 0 = this tier isn't offered on that cadence (the plan picker drops it).
    quarterly_price_cents: int = 0
    annual_price_cents: int = 0
    is_enterprise: bool = False
    is_active: bool = True


class SubscriptionTierInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    # The tier this entry edits. Send it back for every tier read from the
    # catalog: it is what lets a rename or a reorder keep the same row, and so
    # keep the subscribers who are on it. Omit it for a new tier.
    id: int | None = Field(default=None, ge=1)
    name: str = Field(min_length=1, max_length=80)
    max_trucks: int | None = Field(default=None, ge=0)
    price_cents: int = Field(ge=0)
    quarterly_price_cents: int = Field(default=0, ge=0)
    annual_price_cents: int = Field(default=0, ge=0)
    is_enterprise: bool = False
    is_active: bool = True


class SubscriptionTiersUpdate(BaseModel):
    tiers: list[SubscriptionTierInput] = Field(min_length=1)


# ---------------------------------------------------------------------------
# Owner subscription
# ---------------------------------------------------------------------------
class ScheduledChange(BaseModel):
    to_tier_id: int | None = None
    to_tier_name: str | None = None
    from_tier_name: str | None = None
    effective_at: datetime | None = None


class FreeUsePeriod(BaseModel):
    """A super-admin-granted window during which no subscription is required."""

    active: bool = False
    start: datetime | None = None
    end: datetime | None = None


class SubscriptionRead(BaseModel):
    status: str
    tier: SubscriptionTierRead | None = None
    # Billing cadence the owner is on ("month" | "quarter" | "year"); drives the
    # current-plan price label and which tier price is charged.
    billing_interval: str = "month"
    current_period_start: datetime | None = None
    current_period_end: datetime | None = None
    started_at: datetime | None = None
    cancel_at_period_end: bool = False

    # Live truck count + the tier it maps to (drives the upgrade banner).
    truck_count: int = 0
    matched_tier: SubscriptionTierRead | None = None

    # Pricing (all cents).  base = tier list price, effective = base - discount;
    # for a custom-priced subscription both are the negotiated custom amount.
    discount_cents: int = 0
    base_price_cents: int = 0
    effective_price_cents: int = 0

    # Super-admin-negotiated absolute custom price offered to this client, if any
    # (cents; null = that interval isn't offered).  Drives the "Your prices"
    # block shown above the standard tiers.  ``is_custom_price`` is true when the
    # current subscription is on the custom price (not a standard tier).
    custom_price_cents: int | None = None
    custom_quarterly_price_cents: int | None = None
    custom_annual_price_cents: int | None = None
    is_custom_price: bool = False

    # Cadences this owner may actually subscribe on, shortest first — the union
    # of the intervals their custom price is set for and the ones at least one
    # standard tier is priced on.  The plan picker offers exactly these, so a
    # cadence nothing is priced for is never selectable.
    available_intervals: list[str] = Field(default_factory=lambda: ["month"])

    scheduled_change: ScheduledChange | None = None

    # Super-admin-granted free-use window (no subscription required while active).
    # Drives the onboarding plan-step skip + the Usage & Billing inline notice.
    free_use: FreeUsePeriod = Field(default_factory=FreeUsePeriod)

    terms_url: str | None = None
    has_payment_method: bool = False
    stripe_configured: bool = True


class CheckoutCreate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    # For a custom-price checkout (``custom=True``) the tier is ignored; default
    # 0 keeps the field optional for that path.
    tier_id: int = 0
    # Billing cadence to subscribe on; "quarter" charges the 3-month price and
    # "year" the annual one.
    billing_interval: Literal["month", "quarter", "year"] = "month"
    terms_accepted: bool = False
    # Subscribe on the client's negotiated custom price instead of a tier.
    custom: bool = False
    # When initiated from the onboarding wizard, the carrier whose onboarding
    # `select_plan` step should be marked complete on return.
    carrier_id: int | None = None


class CheckoutUrlRead(BaseModel):
    # A hosted-Checkout redirect URL for a first-time subscribe.  ``null`` when an
    # existing subscription was changed in place (``updated=True``) — the client
    # just refreshes rather than redirecting.
    url: str | None = None
    updated: bool = False


class SubscriptionPaymentRead(BaseModel):
    id: int
    tier_name: str | None = None
    amount_cents: int
    discount_cents: int = 0
    status: str
    period_start: datetime | None = None
    period_end: datetime | None = None
    paid_at: datetime | None = None
    card_brand: str | None = None
    card_last4: str | None = None
    receipt_number: str | None = None
    has_receipt: bool = False
    created_at: datetime


class ReceiptUrlRead(BaseModel):
    """Presigned download URL for a subscription payment's receipt PDF."""

    url: str


# ---------------------------------------------------------------------------
# Super-admin: per-client discount
# ---------------------------------------------------------------------------
class ClientDiscountRead(BaseModel):
    user_id: int
    discount_cents: int = 0
    # Effective window for the discount (null bound = unbounded on that side).
    discount_start_at: datetime | None = None
    discount_end_at: datetime | None = None
    note: str | None = None
    updated_by: int | None = None
    updated_at: datetime | None = None


class ClientDiscountUpdate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    discount_cents: int = Field(ge=0)
    # Optional effective window; both null = always on (legacy behavior).
    discount_start_at: datetime | None = None
    discount_end_at: datetime | None = None
    note: str | None = Field(default=None, max_length=512)


class ClientCustomPriceRead(BaseModel):
    user_id: int
    custom_price_cents: int | None = None
    custom_quarterly_price_cents: int | None = None
    custom_annual_price_cents: int | None = None
    updated_by: int | None = None
    updated_at: datetime | None = None
    # What the PUT did to the client's live subscription (all false/0 on a GET,
    # and when the client has no live subscription).  Same contract as
    # ``ClientConfigRead`` — see the field notes there.
    canceled_subscription: bool = False
    refunded_cents: int = 0
    repriced_subscription: bool = False
    switched_to_custom: bool = False


class ClientCustomPriceUpdate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    # Absolute custom monthly / quarterly / annual price in cents.  ``null`` or 0
    # clears that interval's offer.
    #
    # All three are **required** — this is a full replace, and clearing the
    # interval a client is billed on now cancels + refunds their subscription, so
    # an omitted key must not read as "clear".  A caller that means to clear one
    # sends it explicitly as ``null``.
    custom_price_cents: int | None = Field(..., ge=0)
    custom_quarterly_price_cents: int | None = Field(..., ge=0)
    custom_annual_price_cents: int | None = Field(..., ge=0)


# ---------------------------------------------------------------------------
# Super-admin: client subscription overview + payment history
# ---------------------------------------------------------------------------
class AdminClientSubscriptionRead(BaseModel):
    user_id: int
    name: str | None = None
    email: str | None = None
    status: str | None = None
    tier_name: str | None = None
    billing_interval: str | None = None
    # True when the current subscription is billed on the negotiated custom price
    # (drives the "clearing custom price cancels the sub" admin confirm).
    is_custom_price: bool = False
    # True when the subscription is backed by a Stripe subscription we can change
    # in place.  With an active/past_due ``status`` this is the client-side
    # mirror of ``_is_live_sub``, so the drawer only confirms billing changes for
    # a save that will actually reach Stripe.
    has_stripe_subscription: bool = False
    truck_count: int = 0
    # ``discount_cents`` is the configured amount; ``discount_active`` reflects
    # whether it is currently within its effective window.
    discount_cents: int = 0
    discount_active: bool = False
    discount_start_at: datetime | None = None
    discount_end_at: datetime | None = None
    base_price_cents: int = 0
    effective_price_cents: int = 0
    custom_price_cents: int | None = None
    custom_quarterly_price_cents: int | None = None
    custom_annual_price_cents: int | None = None
    has_custom_price: bool = False
    # Negotiated prepaid-balance floor (cents, negative).  Null = this client
    # follows the global delinquency flow's balance thresholds.
    min_balance_cents: int | None = None
    # Total-billing columns: lifetime collected (all paid payments) + current MRR
    # (effective recurring amount normalized to monthly; 0 when not active).
    total_collected_cents: int = 0
    current_mrr_cents: int = 0
    # Free-use window.
    free_use_active: bool = False
    free_use_until: datetime | None = None
    current_period_end: datetime | None = None
    # Prepaid top-up balance snapshot.  ``balance_cents`` is null when the owner
    # has no billing account yet (never topped up / ran a paid screening); it may
    # be negative (screenings never block on funds).  ``auto_topup_enabled`` shows
    # whether an off-session recharge rule is armed.
    balance_cents: int | None = None
    auto_topup_enabled: bool = False
    # Delinquency flow stage the owner's balance currently sits in (e.g. "Active",
    # "Grace", "Warning", "Suspended").  Null = no billing account (trivially OK).
    # The two flags mirror the stage's enforcement (no paid screenings / no
    # platform access) so the UI can color by severity.
    delinquency_stage: str | None = None
    delinquency_blocks_charges: bool = False
    delinquency_blocks_platform: bool = False


class AdminClientSubscriptionPage(BaseModel):
    """A page of admin client-subscription rows (mirrors the web PaginatedResponse)."""

    items: list[AdminClientSubscriptionRead] = []
    total: int = 0
    page: int = 1
    size: int = 50
    pages: int = 0


# ---------------------------------------------------------------------------
# Super-admin: consolidated per-client config (drawer)
# ---------------------------------------------------------------------------
class ClientConfigRead(BaseModel):
    """Everything the per-client config drawer edits, in one payload."""

    user_id: int
    name: str | None = None
    email: str | None = None
    discount_cents: int = 0
    discount_start_at: datetime | None = None
    discount_end_at: datetime | None = None
    custom_price_cents: int | None = None
    custom_quarterly_price_cents: int | None = None
    custom_annual_price_cents: int | None = None
    free_use_start_at: datetime | None = None
    free_use_end_at: datetime | None = None
    # Negotiated prepaid-balance floor (cents, ≤ 0); null = global flow.
    min_balance_cents: int | None = None
    note: str | None = None
    updated_by: int | None = None
    updated_at: datetime | None = None
    # Set on the PUT response when clearing the custom price canceled the client's
    # active custom subscription (immediate cancel + prorated card refund).
    canceled_subscription: bool = False
    refunded_cents: int = 0
    # Set on the PUT response when a non-zero custom price was pushed to the
    # client's live subscription — it bills that amount from the next billing
    # date, with the already-paid period untouched (no proration).
    repriced_subscription: bool = False
    # True when that push also moved them off a standard tier onto the custom
    # price (which drops any pending truck-count auto-upgrade).  Always implies
    # ``repriced_subscription``.
    switched_to_custom: bool = False


class ClientConfigUpdate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    discount_cents: int = Field(default=0, ge=0)
    discount_start_at: datetime | None = None
    discount_end_at: datetime | None = None
    # ``null``/0 clears that interval's custom price.
    custom_price_cents: int | None = Field(default=None, ge=0)
    custom_quarterly_price_cents: int | None = Field(default=None, ge=0)
    custom_annual_price_cents: int | None = Field(default=None, ge=0)
    # Both null clears the free-use grant.
    free_use_start_at: datetime | None = None
    free_use_end_at: datetime | None = None
    # How far below $0 this client's prepaid balance may run before their
    # screenings are blocked.  ``null``/0 clears the limit (global flow applies).
    min_balance_cents: int | None = Field(
        default=None,
        le=0,
        description=(
            "Credit limit: how far below $0 this client's prepaid balance may "
            "run before screenings are blocked, in negative cents (e.g. -50000 "
            "for $500). Send null or 0 to clear it and put the client back on "
            "the global delinquency thresholds. This is a SOFT limit — it moves "
            "where the charge block sits, it does not reject the charge that "
            "breaches it: the block reads the account's stored delinquency step, "
            "which only refreshes after a debit or on the daily sweep, so the "
            "breaching screening always completes and concurrent screenings can "
            "overshoot the floor together."
        ),
    )
    note: str | None = Field(default=None, max_length=512)


class AdminCancelSubscriptionRequest(BaseModel):
    """Options for a super-admin cancelling a client's subscription."""

    # Refund the unused part of the current period to the card.  False cancels
    # just as immediately but keeps the money — the client loses the rest of the
    # period they paid for.  Defaults on so a body-less request refunds, as the
    # endpoint always did.
    refund: bool = True


class AdminCancelSubscriptionResult(BaseModel):
    """Outcome of a super-admin cancelling a client's subscription."""

    user_id: int
    status: str
    # Prorated amount refunded to the card (cents); 0 when nothing was refundable.
    refunded_cents: int = 0
    refund_issued: bool = False


class SubscriptionPaymentAdminRead(BaseModel):
    id: int
    user_id: int
    user_name: str | None = None
    user_email: str | None = None
    tier_name: str | None = None
    amount_cents: int
    discount_cents: int = 0
    status: str
    period_start: datetime | None = None
    period_end: datetime | None = None
    paid_at: datetime | None = None
    created_at: datetime


class SubscriptionPaymentMetrics(BaseModel):
    total_collected_cents: int = 0
    payment_count: int = 0
    distinct_clients: int = 0
    failed_count: int = 0


class SubscriptionPaymentsResponse(BaseModel):
    month: str
    metrics: SubscriptionPaymentMetrics
    payments: list[SubscriptionPaymentAdminRead]


# ---------------------------------------------------------------------------
# Owner usage analytics (Usage sub-tab)
# ---------------------------------------------------------------------------
class OwnerUsageCarrier(BaseModel):
    id: int
    name: str


class OwnerUsageCarrierBreakdown(BaseModel):
    carrier_id: int
    carrier_name: str
    active_trucks: int = 0
    active_drivers: int = 0
    driver_applications: int = 0
    mvr_checks: int = 0
    psp_checks: int = 0
    clearinghouse_queries: int = 0
    agreements_signed: int = 0


class OwnerUsageTotals(BaseModel):
    active_trucks: int = 0
    active_drivers: int = 0
    driver_applications: int = 0
    mvr_checks: int = 0
    psp_checks: int = 0
    clearinghouse_queries: int = 0
    agreements_signed: int = 0
    molly_credits: int = 0
    document_ai_credits: int = 0


class OwnerUsageSummary(BaseModel):
    carrier_id: int | None = None
    carrier_name: str | None = None
    month: str
    totals: OwnerUsageTotals
    per_carrier: list[OwnerUsageCarrierBreakdown]
