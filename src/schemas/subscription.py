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
    annual_price_cents: int = 0
    is_enterprise: bool = False
    is_active: bool = True


class SubscriptionTierInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1, max_length=80)
    max_trucks: int | None = Field(default=None, ge=0)
    price_cents: int = Field(ge=0)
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


class SubscriptionRead(BaseModel):
    status: str
    tier: SubscriptionTierRead | None = None
    # Billing cadence the owner is on ("month" | "year"); drives the current-plan
    # price label and which tier price is charged.
    billing_interval: str = "month"
    current_period_start: datetime | None = None
    current_period_end: datetime | None = None
    started_at: datetime | None = None
    cancel_at_period_end: bool = False

    # Live truck count + the tier it maps to (drives the upgrade banner).
    truck_count: int = 0
    matched_tier: SubscriptionTierRead | None = None

    # Pricing (all cents).  base = tier list price, effective = base - discount.
    discount_cents: int = 0
    base_price_cents: int = 0
    effective_price_cents: int = 0

    scheduled_change: ScheduledChange | None = None
    terms_url: str | None = None
    has_payment_method: bool = False
    stripe_configured: bool = True


class CheckoutCreate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    tier_id: int
    # Billing cadence to subscribe on; "year" charges the tier's annual price.
    billing_interval: Literal["month", "year"] = "month"
    terms_accepted: bool = False
    # When initiated from the onboarding wizard, the carrier whose onboarding
    # `select_plan` step should be marked complete on return.
    carrier_id: int | None = None


class CheckoutUrlRead(BaseModel):
    url: str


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
    note: str | None = None
    updated_by: int | None = None
    updated_at: datetime | None = None


class ClientDiscountUpdate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    discount_cents: int = Field(ge=0)
    note: str | None = Field(default=None, max_length=512)


# ---------------------------------------------------------------------------
# Super-admin: client subscription overview + payment history
# ---------------------------------------------------------------------------
class AdminClientSubscriptionRead(BaseModel):
    user_id: int
    name: str | None = None
    email: str | None = None
    status: str | None = None
    tier_name: str | None = None
    truck_count: int = 0
    discount_cents: int = 0
    base_price_cents: int = 0
    effective_price_cents: int = 0
    current_period_end: datetime | None = None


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
