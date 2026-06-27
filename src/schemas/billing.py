"""Schemas for the carrier-owner billing (balance / topups / ledger) API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field
from sqlmodel import SQLModel


class BalanceRead(BaseModel):
    balance_cents: int
    currency: str = "usd"
    stripe_customer_id: str | None = None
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
    stripe_payment_intent_id: str | None = None
    card_brand: str | None = None
    card_last4: str | None = None
    receipt_number: str | None = None
    has_receipt: bool = False
    created_at: datetime | None = None


class LedgerEntryRead(SQLModel):
    id: int
    user_id: int
    entry_type: str
    amount_cents: int
    balance_after_cents: int
    description: str
    carrier_id: int | None = None
    driver_id: int | None = None
    topup_id: int | None = None
    reference: str | None = None
    created_at: datetime | None = None


class ReceiptUrlRead(BaseModel):
    url: str
