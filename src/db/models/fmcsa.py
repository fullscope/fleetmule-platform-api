from datetime import date, datetime

import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel, UniqueConstraint

from .base import CRUDMixin, TimestampMixin
from .enums import CIEnum

# ──────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────


class ViolationType(CIEnum):
    driver = "driver"
    vehicle = "vehicle"


class FmcsaDataType(CIEnum):
    inspections = "inspections"
    crashes = "crashes"
    violations = "violations"
    basics = "basics"


class FmcsaSyncStatus(CIEnum):
    success = "success"
    failed = "failed"
    in_progress = "in_progress"


# ──────────────────────────────────────────────
# FmcsaInspection
# ──────────────────────────────────────────────


class FmcsaInspection(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "fmcsa_inspections"

    id: int | None = Field(default=None, primary_key=True)

    client_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    carrier_usdot: str = Field(nullable=False, max_length=20, index=True)
    report_number: str = Field(nullable=False, max_length=50, unique=True, index=True)
    inspection_date: date = Field(nullable=False)
    state: str | None = Field(default=None, max_length=5)
    level: int | None = Field(default=None)
    level_description: str | None = Field(default=None, max_length=255)
    vin: str | None = Field(default=None, max_length=20)
    vin2: str | None = Field(default=None, max_length=20)
    vehicle_make: str | None = Field(default=None, max_length=100)
    vehicle_type: str | None = Field(default=None, max_length=100)
    oos_vehicle: bool = Field(default=False)
    oos_driver: bool = Field(default=False)
    hazmat: bool = Field(default=False)
    total_violations_count: int = Field(default=0)
    vehicle_violations_count: int = Field(default=0)
    driver_violations_count: int = Field(default=0)
    oos_total: int = Field(default=0)
    fmcsa_inspection_id: str | None = Field(default=None, max_length=100, index=True)
    raw_payload: dict | None = Field(
        default=None,
        sa_column=Column("raw_payload", sa.JSON, nullable=True),
    )


# ──────────────────────────────────────────────
# FmcsaViolation
# ──────────────────────────────────────────────


class FmcsaViolation(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "fmcsa_violations"

    id: int | None = Field(default=None, primary_key=True)

    inspection_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("fmcsa_inspections.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    fmcsa_inspection_id: str | None = Field(default=None, max_length=100)
    violation_code: str = Field(nullable=False, max_length=20)
    violation_description: str | None = Field(default=None, max_length=500)
    violation_type: ViolationType = Field(nullable=False)
    oos_status: bool = Field(default=False)
    basic_category: str | None = Field(default=None, max_length=100)
    severity: int | None = Field(default=None)
    citation_number: str | None = Field(default=None, max_length=50)
    unit_number: str | None = Field(default=None, max_length=10)


# ──────────────────────────────────────────────
# FmcsaCrash
# ──────────────────────────────────────────────


class FmcsaCrash(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "fmcsa_crashes"

    id: int | None = Field(default=None, primary_key=True)

    client_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    carrier_usdot: str = Field(nullable=False, max_length=20, index=True)
    report_number: str = Field(nullable=False, max_length=50, unique=True, index=True)
    crash_date: date = Field(nullable=False)
    state: str | None = Field(default=None, max_length=5)
    fatalities: int = Field(default=0)
    injuries: int = Field(default=0)
    tow_away: bool = Field(default=False)
    hazmat_released: bool = Field(default=False)
    vehicle_vin: str | None = Field(default=None, max_length=20)
    vehicle_make: str | None = Field(default=None, max_length=100)
    raw_payload: dict | None = Field(
        default=None,
        sa_column=Column("raw_payload", sa.JSON, nullable=True),
    )


# ──────────────────────────────────────────────
# FmcsaSyncLog
# ──────────────────────────────────────────────


class FmcsaSyncLog(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "fmcsa_sync_logs"
    __table_args__ = (
        UniqueConstraint(
            "client_id", "data_type", name="uq_fmcsa_sync_log_client_data_type"
        ),
    )

    id: int | None = Field(default=None, primary_key=True)

    client_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    data_type: FmcsaDataType = Field(nullable=False)
    last_synced_at: datetime = Field(nullable=False, sa_type=sa.DateTime(timezone=True))
    record_count: int = Field(default=0)
    status: FmcsaSyncStatus = Field(nullable=False)
    error_message: str | None = Field(default=None, max_length=1000)
