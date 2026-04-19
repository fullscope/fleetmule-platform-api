import sqlalchemy as sa
from fleetmule_core.db.mixins import CRUDMixin, TimestampMixin
from sqlalchemy import Column
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, SQLModel


class UcAutomationRule(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "uc_automation_rules"

    id: int | None = Field(default=None, primary_key=True)
    account_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("carriers.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    name: str = Field(max_length=255)
    description: str | None = Field(default=None, sa_type=sa.Text)
    event_name: str = Field(max_length=100)
    conditions: dict = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False, server_default="{}"),
    )
    actions: dict = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False, server_default="{}"),
    )
    active: bool = Field(default=True)
