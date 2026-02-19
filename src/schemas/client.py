from datetime import datetime
from typing import Optional

from pydantic import ConfigDict
from sqlmodel import SQLModel


class ClientCreate(SQLModel):
    name: str
    usdot_number: str
    mc_number: Optional[str] = None
    address: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    zip_code: Optional[str] = None
    authority_status: str = "Active"
    safety_rating: str = "Satisfactory"


class ClientUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: Optional[str] = None
    usdot_number: Optional[str] = None
    mc_number: Optional[str] = None
    address: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    zip_code: Optional[str] = None
    authority_status: Optional[str] = None
    safety_rating: Optional[str] = None
    driver_count: Optional[int] = None
    vehicle_count: Optional[int] = None


class ClientRead(SQLModel):
    id: int
    name: str
    usdot_number: str
    mc_number: Optional[str] = None
    address: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    zip_code: Optional[str] = None
    authority_status: str
    safety_rating: str
    driver_count: int
    vehicle_count: int
    client_since_date: Optional[datetime] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
