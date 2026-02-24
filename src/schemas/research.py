from typing import Any, Optional

from pydantic import BaseModel, Field


class CarrierDossier(BaseModel):
    dot_number: Optional[str] = None
    mc_number: Optional[str] = None
    legal_name: Optional[str] = None
    dba_name: Optional[str] = None
    authority_status: Optional[str] = None
    safety_rating: Optional[str] = None
    safety_rating_date: Optional[str] = None
    total_drivers: Optional[int] = None
    total_power_units: Optional[int] = None
    address: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    zip: Optional[str] = None
    phone: Optional[str] = None
    operation_classification: Optional[str] = None
    cargo_carried: list[str] = Field(default_factory=list)
    out_of_service_date: Optional[str] = None
    mcs150_date: Optional[str] = None
    mcs150_mileage: Optional[int] = None
    inspections_total: Optional[int] = None
    inspections_vehicle_oos_rate: Optional[float] = None
    inspections_driver_oos_rate: Optional[float] = None
    crashes_total: Optional[int] = None
    crashes_fatal: Optional[int] = None
    crashes_injury: Optional[int] = None
    crashes_tow: Optional[int] = None
    basics: dict[str, Any] = Field(default_factory=dict)
