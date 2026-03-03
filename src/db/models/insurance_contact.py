import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel

from .base import CRUDMixin, TimestampMixin
from .enums import CIEnum


class CoverageType(CIEnum):
    liability = "liability"
    physical_damage = "physical_damage"
    cargo = "cargo"
    workers_comp = "workers_comp"
    general = "general"


class InsuranceContact(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "insurance_contacts"

    id: int | None = Field(default=None, primary_key=True)
    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    agent_name: str = Field(nullable=False, max_length=255)
    agent_email: str = Field(nullable=False, max_length=255)
    company_name: str = Field(nullable=False, max_length=255)
    policy_number: str | None = Field(default=None, max_length=100)
    coverage_type: CoverageType = Field(default=CoverageType.general)
    phone: str | None = Field(default=None, max_length=50)
    notes: str | None = Field(default=None)
