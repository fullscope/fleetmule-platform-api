from datetime import datetime

from fleetmule_core.models.carrier_integration import (
    IntegrationRegion,
    IntegrationStatus,
    TelematicsProvider,
)
from pydantic import ConfigDict, Field
from sqlmodel import SQLModel


class CarrierIntegrationCreate(SQLModel):
    provider: TelematicsProvider
    api_token: str = Field(min_length=1)
    region: IntegrationRegion = IntegrationRegion.us
    sync_interval_minutes: int = Field(default=60, ge=1, le=1440)


class CarrierIntegrationUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    api_token: str | None = None
    region: IntegrationRegion | None = None
    sync_interval_minutes: int | None = Field(default=None, ge=1, le=1440)
    status: IntegrationStatus | None = None


class CarrierIntegrationRead(SQLModel):
    id: int
    client_id: int
    provider: TelematicsProvider
    region: IntegrationRegion
    status: IntegrationStatus
    sync_interval_minutes: int
    last_sync_at: datetime | None = None
    last_sync_error: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class ValidateResult(SQLModel):
    valid: bool
    error: str | None = None
