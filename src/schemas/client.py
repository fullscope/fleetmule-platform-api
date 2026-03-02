from datetime import datetime

from pydantic import ConfigDict
from sqlmodel import SQLModel

from src.db.models.client import AuthorityStatus


class ClientCreate(SQLModel):
    name: str
    usdot_number: str
    mc_number: str | None = None
    address: str | None = None
    city: str | None = None
    state: str | None = None
    zip_code: str | None = None
    authority_status: AuthorityStatus = AuthorityStatus.active


class ClientUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    usdot_number: str | None = None
    mc_number: str | None = None
    address: str | None = None
    city: str | None = None
    state: str | None = None
    zip_code: str | None = None
    authority_status: AuthorityStatus | None = None
    driver_count: int | None = None
    vehicle_count: int | None = None


class ClientRead(SQLModel):
    id: int
    name: str
    usdot_number: str
    mc_number: str | None = None
    address: str | None = None
    city: str | None = None
    state: str | None = None
    zip_code: str | None = None
    authority_status: AuthorityStatus
    driver_count: int
    vehicle_count: int
    active_driver_count: int = 0
    active_vehicle_count: int = 0
    client_since_date: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
