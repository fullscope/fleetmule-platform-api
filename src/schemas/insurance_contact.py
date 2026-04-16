from datetime import datetime

from fleetmule_core.models.insurance_contact import CoverageType
from pydantic import ConfigDict
from sqlmodel import SQLModel


class InsuranceContactCreate(SQLModel):
    agent_name: str
    agent_email: str
    company_name: str
    policy_number: str | None = None
    coverage_type: CoverageType = CoverageType.general
    phone: str | None = None
    notes: str | None = None


class InsuranceContactUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    agent_name: str | None = None
    agent_email: str | None = None
    company_name: str | None = None
    policy_number: str | None = None
    coverage_type: CoverageType | None = None
    phone: str | None = None
    notes: str | None = None


class InsuranceContactRead(SQLModel):
    id: int
    client_id: int
    agent_name: str
    agent_email: str
    company_name: str
    policy_number: str | None = None
    coverage_type: CoverageType
    phone: str | None = None
    notes: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
