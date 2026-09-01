from typing import Any

from pydantic import BaseModel, Field


class CarrierDossier(BaseModel):
    dot_number: str | None = None
    mc_number: str | None = None
    ein: str | None = None
    legal_name: str | None = None
    dba_name: str | None = None
    entity_status: str | None = None
    authority_status: str | None = None
    common_authority_status: str | None = None
    contract_authority_status: str | None = None
    broker_authority_status: str | None = None
    total_drivers: int | None = None
    total_power_units: int | None = None
    address: str | None = None
    city: str | None = None
    state: str | None = None
    zip: str | None = None
    country: str | None = None
    phone: str | None = None
    email: str | None = None
    fax: str | None = None
    cell_phone: str | None = None
    operation_classification: str | None = None
    is_passenger_carrier: bool | None = None
    cargo_carried: list[str] = Field(default_factory=list)
    # Insurance
    bipd_insurance_on_file: str | None = None
    bipd_insurance_required: str | None = None
    bipd_required_amount: str | None = None
    cargo_insurance_on_file: str | None = None
    cargo_insurance_required: str | None = None
    bond_insurance_on_file: str | None = None
    bond_insurance_required: str | None = None
    # Safety & compliance
    safety_rating: str | None = None
    safety_rating_date: str | None = None
    out_of_service_date: str | None = None
    mcs150_date: str | None = None
    mcs150_mileage: int | None = None
    mcs150_outdated: str | None = None
    iss_score: str | None = None
    # Inspections
    inspections_total: int | None = None
    inspections_vehicle_oos_rate: float | None = None
    inspections_driver_oos_rate: float | None = None
    driver_oos_rate_national_average: str | None = None
    vehicle_oos_rate_national_average: str | None = None
    # Crashes
    crashes_total: int | None = None
    crashes_fatal: int | None = None
    crashes_injury: int | None = None
    crashes_tow: int | None = None
    basics: dict[str, Any] = Field(default_factory=dict)


class CarrierSuggestion(BaseModel):
    legal_name: str | None = None
    dba_name: str | None = None
    dot_number: str | None = None
    mc_number: str | None = None
    phone: str | None = None
    email: str | None = None
    address: str | None = None
    city: str | None = None
    state: str | None = None
    zip: str | None = None
    operating_status: str | None = None
    mailing_address: str | None = None
    mailing_city: str | None = None
    mailing_state: str | None = None
    mailing_zip: str | None = None
    officer: str | None = None
    out_of_service: bool | None = None
