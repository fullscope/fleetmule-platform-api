import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel

from .base import CRUDMixin, TimestampMixin
from .enums import CIEnum


class DocumentTemplateCategory(CIEnum):
    employment = "employment"
    independent_contractor = "independent_contractor"
    owner_operator_lease = "owner_operator_lease"
    equipment_lease = "equipment_lease"
    trailer_interchange = "trailer_interchange"
    safety_acknowledgment = "safety_acknowledgment"
    drug_alcohol_policy = "drug_alcohol_policy"
    vehicle_use = "vehicle_use"
    fuel_card = "fuel_card"
    payroll_deduction = "payroll_deduction"
    direct_deposit = "direct_deposit"
    escrow_reserve = "escrow_reserve"
    other = "other"


class DocumentTemplateStatus(CIEnum):
    active = "active"
    archived = "archived"
    draft = "draft"


class DocumentTemplate(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "document_templates"

    id: int | None = Field(default=None, primary_key=True)

    name: str = Field(nullable=False, max_length=255)
    category: DocumentTemplateCategory = Field(nullable=False)
    description: str | None = Field(default=None)
    s3_key: str = Field(nullable=False, max_length=500)

    content_html: str | None = Field(
        default=None,
        sa_column=Column("content_html", sa.Text, nullable=True),
    )

    placeholders: list | None = Field(
        default=None,
        sa_column=Column("placeholders", sa.JSON, nullable=True),
    )

    is_global: bool = Field(default=True)

    client_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )

    status: DocumentTemplateStatus = Field(default=DocumentTemplateStatus.active)
    version: int = Field(default=1)

    created_by: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
