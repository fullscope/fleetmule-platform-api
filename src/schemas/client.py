from datetime import datetime

from fleetmule_core.models.carrier import AuthorityStatus
from fleetmule_core.schemas.pipeline import VALID_STEP_IDS, HiringPipelineStepConfig
from pydantic import ConfigDict, field_validator
from sqlmodel import Field, SQLModel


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
    settings: dict | None = None


class RequiredDocumentsSettings(SQLModel):
    """Per-entity-type required document type lists."""

    driver: list[str] | None = None
    candidate: list[str] | None = None
    vehicle: list[str] | None = None
    carrier: list[str] | None = None

    @field_validator("driver", "candidate", "vehicle", "carrier", mode="before")
    @classmethod
    def deduplicate_and_strip(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return v
        seen: set[str] = set()
        result: list[str] = []
        for item in v:
            stripped = item.strip()
            if stripped and stripped not in seen:
                seen.add(stripped)
                result.append(stripped)
        return result


class TelegramBotSettings(SQLModel):
    """Per-client Telegram bot behavior settings."""

    read_all_messages: bool = False


class HiringPipelineSettings(SQLModel):
    """Per-carrier hiring pipeline configuration for the settings API.

    Re-exports the core schema fields so the API can read/write
    the pipeline config within Carrier.settings["hiring_pipeline"].
    """

    steps: list[HiringPipelineStepConfig] | None = None
    enforce_order: bool = True

    @field_validator("steps")
    @classmethod
    def validate_steps(
        cls,
        v: list[HiringPipelineStepConfig] | None,
    ) -> list[HiringPipelineStepConfig] | None:
        if v is None:
            return v
        ids = [s.id for s in v]
        for step_id in ids:
            if step_id not in VALID_STEP_IDS:
                raise ValueError(f"Unknown pipeline step ID: {step_id}")
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate step IDs in pipeline config")
        positions = [s.position for s in v]
        if len(positions) != len(set(positions)):
            raise ValueError("Duplicate step positions in pipeline config")
        return v


class ClientSettingsRead(SQLModel):
    """Response schema for client settings."""

    required_documents: RequiredDocumentsSettings | None = None
    telegram_bot: TelegramBotSettings | None = None
    hiring_pipeline: HiringPipelineSettings | None = None
    hiring_requirements: str | None = None


class ClientSettingsUpdate(SQLModel):
    """Partial update schema for client settings."""

    model_config = ConfigDict(extra="ignore")
    required_documents: RequiredDocumentsSettings | None = None
    telegram_bot: TelegramBotSettings | None = None
    hiring_pipeline: HiringPipelineSettings | None = None
    hiring_requirements: str | None = Field(default=None, max_length=5000)
