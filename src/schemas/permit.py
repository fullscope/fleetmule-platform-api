from datetime import datetime
from typing import Any

from fleetmule_core.models.permit import PermitStatus, PermitType
from pydantic import ConfigDict
from sqlmodel import SQLModel


class VehiclePermitCreate(SQLModel):
    vehicle_id: int
    permit_type: PermitType
    state_code: str | None = None
    notes: str | None = None


class VehiclePermitUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    status: PermitStatus | None = None
    permit_number: str | None = None
    state_code: str | None = None
    notes: str | None = None
    cost_cents: int | None = None
    error_message: str | None = None
    acquired_at: datetime | None = None
    expires_at: datetime | None = None
    renewal_due_at: datetime | None = None
    auto_renew: bool | None = None


class VehiclePermitRead(SQLModel):
    id: int
    client_id: int
    vehicle_id: int
    permit_type: PermitType
    state_code: str | None = None
    status: PermitStatus
    acquired_at: datetime | None = None
    expires_at: datetime | None = None
    renewal_due_at: datetime | None = None
    cost_cents: int | None = None
    error_message: str | None = None
    retry_count: int
    permit_number: str | None = None
    notes: str | None = None
    document_id: int | None = None
    auto_renew: bool = False
    renewed_from_id: int | None = None
    renewal_triggered_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class PermitsSummary(SQLModel):
    """Summary of permit statuses for a vehicle or carrier."""

    pending: int = 0
    triggered: int = 0
    in_progress: int = 0
    completed: int = 0
    failed: int = 0
    expired: int = 0


class VehicleIrpDataRead(SQLModel):
    id: int
    client_id: int
    vehicle_id: int
    document_id: int | None = None
    irp_account_number: str | None = None
    registered_weight_lbs: int | None = None
    registered_states: list[str] | None = None
    cab_card_number: str | None = None
    effective_date: datetime | None = None
    expiry_date: datetime | None = None
    fleet_number: str | None = None
    usdot_number: str | None = None
    extracted_at: datetime | None = None
    extraction_confidence: float | None = None
    raw_extracted_data: dict[str, Any] | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class VehicleIrpDataUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    irp_account_number: str | None = None
    registered_weight_lbs: int | None = None
    registered_states: list[str] | None = None
    cab_card_number: str | None = None
    effective_date: datetime | None = None
    expiry_date: datetime | None = None
    fleet_number: str | None = None
    usdot_number: str | None = None


class ClientPaymentCardCreate(SQLModel):
    card_label: str
    card_last_four: str
    card_holder_name: str
    # TODO: encrypt these before storing using EncryptionService from fleetmule_core.db.encryption
    card_number: str
    card_expiry: str
    card_cvv: str
    billing_zip: str | None = None
    is_default_backup: bool = False


class ClientPaymentCardUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    card_label: str | None = None
    card_holder_name: str | None = None
    billing_zip: str | None = None
    is_default_backup: bool | None = None
    is_active: bool | None = None


class ClientPaymentCardRead(SQLModel):
    id: int
    client_id: int
    card_label: str
    card_last_four: str
    card_holder_name: str
    billing_zip: str | None = None
    is_default_backup: bool
    is_active: bool
    created_at: datetime | None = None
    updated_at: datetime | None = None
