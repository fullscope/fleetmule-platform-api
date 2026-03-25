from typing import Any, Optional

from pydantic import BaseModel, Field


class CarrierDossier(BaseModel):
    dot_number: Optional[str] = None
    mc_number: Optional[str] = None
    ein: Optional[str] = None
    legal_name: Optional[str] = None
    dba_name: Optional[str] = None
    entity_status: Optional[str] = None
    authority_status: Optional[str] = None
    common_authority_status: Optional[str] = None
    contract_authority_status: Optional[str] = None
    broker_authority_status: Optional[str] = None
    total_drivers: Optional[int] = None
    total_power_units: Optional[int] = None
    address: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    zip: Optional[str] = None
    country: Optional[str] = None
    phone: Optional[str] = None
    operation_classification: Optional[str] = None
    is_passenger_carrier: Optional[bool] = None
    cargo_carried: list[str] = Field(default_factory=list)
    # Insurance
    bipd_insurance_on_file: Optional[str] = None
    bipd_insurance_required: Optional[str] = None
    bipd_required_amount: Optional[str] = None
    cargo_insurance_on_file: Optional[str] = None
    cargo_insurance_required: Optional[str] = None
    bond_insurance_on_file: Optional[str] = None
    bond_insurance_required: Optional[str] = None
    # Safety & compliance
    safety_rating: Optional[str] = None
    safety_rating_date: Optional[str] = None
    out_of_service_date: Optional[str] = None
    mcs150_date: Optional[str] = None
    mcs150_mileage: Optional[int] = None
    mcs150_outdated: Optional[str] = None
    iss_score: Optional[str] = None
    # Inspections
    inspections_total: Optional[int] = None
    inspections_vehicle_oos_rate: Optional[float] = None
    inspections_driver_oos_rate: Optional[float] = None
    driver_oos_rate_national_average: Optional[str] = None
    vehicle_oos_rate_national_average: Optional[str] = None
    # Crashes
    crashes_total: Optional[int] = None
    crashes_fatal: Optional[int] = None
    crashes_injury: Optional[int] = None
    crashes_tow: Optional[int] = None
    basics: dict[str, Any] = Field(default_factory=dict)


class CarrierSuggestion(BaseModel):
    legal_name: str | None = None
    dba_name: str | None = None
    dot_number: str | None = None
    mc_number: str | None = None
    phone: str | None = None
    address: str | None = None
    city: str | None = None
    state: str | None = None
    zip: str | None = None
