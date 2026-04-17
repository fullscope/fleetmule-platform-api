import secrets
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .client import Client
    from .driver_application import DriverApplication

import sqlalchemy as sa
from sqlmodel import Column, Field, Relationship, SQLModel

from .base import CRUDMixin, TimestampMixin
from .enums import CIEnum


class DriverStatus(CIEnum):
    active = "active"
    inactive = "inactive"
    terminated = "terminated"


class DriverType(CIEnum):
    company = "company"
    owner_operator = "owner_operator"
    lease = "lease"


class LifecycleStage(CIEnum):
    lead = "lead"
    screening = "screening"
    background_check = "background_check"
    offer = "offer"
    onboarding = "onboarding"
    active = "active"
    inactive = "inactive"
    terminated = "terminated"


class ApplicationConsentStatus(CIEnum):
    link_sent = "link_sent"
    submitted = "submitted"


class ApplicationStatus(CIEnum):
    not_started = "not_started"
    in_progress = "in_progress"
    submitted = "submitted"
    approved = "approved"


class HiringSource(CIEnum):
    referral = "referral"
    job_board = "job_board"
    walk_in = "walk_in"
    other = "other"


class VehicleType(CIEnum):
    tractor = "tractor"
    trailer = "trailer"


class VehicleStatus(CIEnum):
    active = "active"
    inactive = "inactive"
    maintenance = "maintenance"
    out_of_service = "out_of_service"


class AssignmentRole(CIEnum):
    primary = "primary"
    co_driver = "co_driver"


class AssignmentStatus(CIEnum):
    active = "active"
    ended = "ended"
    on_leave = "on_leave"


class DrugTestStatus(CIEnum):
    pending = "pending"
    scheduled = "scheduled"
    passed = "passed"
    failed = "failed"


class OrientationStatus(CIEnum):
    pending = "pending"
    scheduled = "scheduled"
    completed = "completed"
    no_show = "no_show"


class RoadTestStatus(CIEnum):
    pending = "pending"
    scheduled = "scheduled"
    passed = "passed"
    failed = "failed"


class ContractStatus(CIEnum):
    pending = "pending"
    sent = "sent"
    signed = "signed"
    rejected = "rejected"


class ClearinghouseQueryType(CIEnum):
    full = "full"
    limited = "limited"


class ClearinghouseSubmissionStatus(CIEnum):
    dispatched = "dispatched"
    consent_requested = "consent_requested"
    limited_query_submitted = "limited_query_submitted"
    completed = "completed"
    error = "error"


class ClearinghouseResult(CIEnum):
    not_prohibited = "not_prohibited"
    prohibited = "prohibited"
    not_found = "not_found"
    pending = "pending"


class ClearinghouseStatus(CIEnum):
    """High-level summary of clearinghouse query lifecycle.

    Combines result values (not_prohibited, prohibited, not_found) with
    in-progress states (dispatched, consent_requested, etc.) into a single
    field for UI display.
    """

    not_prohibited = "not_prohibited"
    prohibited = "prohibited"
    not_found = "not_found"
    dispatched = "dispatched"
    consent_requested = "consent_requested"
    limited_query_submitted = "limited_query_submitted"
    completed = "completed"
    error = "error"


class DriverBase(SQLModel):
    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    first_name: str = Field(nullable=False, max_length=100)
    last_name: str = Field(nullable=False, max_length=100)
    middle_name: str | None = Field(default=None, max_length=100)
    email: str | None = Field(default=None, max_length=255)
    phone: str | None = Field(default=None, max_length=50)
    license_number: str | None = Field(default=None, max_length=50)
    license_state: str | None = Field(default=None, max_length=5)
    license_class: str | None = Field(default=None, max_length=10)
    license_expiry: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    date_of_birth: date | None = Field(default=None, sa_type=sa.Date())
    date_of_hire: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    status: DriverStatus = Field(default=DriverStatus.active)
    driver_type: DriverType = Field(default=DriverType.company)
    has_password: bool = Field(default=False)
    notes: str | None = Field(default=None)
    emergency_contact: str | None = Field(default=None)

    # Lifecycle
    lifecycle_stage: LifecycleStage = Field(default=LifecycleStage.lead)
    # lead, screening, background_check, offer, onboarding, active, inactive, terminated

    # Hiring pipeline tracking (nullable, only used pre-hire)
    recruiter_assigned: str | None = None
    contact_attempts: int = Field(default=0)
    last_contact_date: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )

    # Application
    application_token: str | None = Field(
        default_factory=lambda: secrets.token_urlsafe(32), unique=True, index=True
    )
    application_progress: int = Field(default=0)  # 0-100

    application_consent_status: ApplicationConsentStatus | None = None
    application_consent_last_sent_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    application_consent_sent_count: int | None = Field(default=0)
    application_consent_last_sent_via: str | None = Field(default=None)

    application_status: ApplicationStatus | None = None
    application_link_last_sent_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    application_link_sent_count: int | None = Field(default=0)
    application_link_last_sent_via: str | None = Field(default=None)

    # TODO: carefully look and remove this field,
    # we'll be using updated_at (TimestampMixin) from DriverApplication relationship
    application_updated_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )

    # Tests status
    drug_test_status: DrugTestStatus | None = None
    drug_test_notes: dict | None = Field(
        default=None, sa_column=Column("drug_test_notes", sa.JSON, nullable=True)
    )
    orientation_status: OrientationStatus | None = None
    orientation_date: str | None = None
    orientation_notes: dict | None = Field(
        default=None, sa_column=Column("orientation_notes", sa.JSON, nullable=True)
    )
    road_test_status: RoadTestStatus | None = None
    road_test_date: str | None = None
    road_test_notes: dict | None = Field(
        default=None, sa_column=Column("road_test_notes", sa.JSON, nullable=True)
    )
    contract_status: ContractStatus | None = None
    hired_date: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    source: HiringSource | None = None

    # Checkr screening (background check — still via Checkr)
    checkr_candidate_id: str | None = None
    checkr_report_id: str | None = None
    checkr_mvr_status: str | None = None  # legacy — no longer written to
    checkr_mvr_result: str | None = None  # legacy — no longer written to
    checkr_background_status: str | None = None
    checkr_background_result: str | None = None
    checkr_ordered_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )

    # Provider-agnostic MVR screening
    # Switch providers without adding new columns — just update mvr_provider.
    mvr_provider: str | None = None  # "tazworks" | "checkr" | "sambasafety" …
    mvr_order_id: str | None = None  # provider's order/report ID (webhook key)
    mvr_applicant_id: str | None = None  # provider's applicant ID (if applicable)
    mvr_status: str | None = None  # normalized: "pending"|"clear"|"consider"|"error"
    mvr_result: str | None = None  # normalized result: "pass"|"fail"|"review"
    mvr_ordered_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    mvr_completed_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    mvr_report_url: str | None = None  # link to provider's report viewer

    # FMCSA Clearinghouse
    # `clearinghouse_status` is a high-level summary for UI display, combining
    # result + in-progress states into a single ClearinghouseStatus enum.
    clearinghouse_status: ClearinghouseStatus | None = Field(
        default=None, sa_type=sa.String()
    )
    clearinghouse_queried_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    clearinghouse_submission_status: ClearinghouseSubmissionStatus | None = Field(
        default=None, sa_type=sa.String()
    )
    clearinghouse_result: ClearinghouseResult | None = Field(
        default=None, sa_type=sa.String()
    )
    clearinghouse_query_type: ClearinghouseQueryType | None = Field(
        default=None, sa_type=sa.String()
    )
    clearinghouse_requested_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    clearinghouse_completed_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    clearinghouse_query_id: str | None = (
        None  # FMCSA Record ID e.g. "QUERY.3S2JST.D99W"
    )

    # Limited query — tracked independently so both can coexist
    clearinghouse_limited_status: ClearinghouseStatus | None = Field(
        default=None, sa_type=sa.String()
    )
    clearinghouse_limited_result: ClearinghouseResult | None = Field(
        default=None, sa_type=sa.String()
    )
    clearinghouse_limited_submission_status: ClearinghouseSubmissionStatus | None = (
        Field(default=None, sa_type=sa.String())
    )
    clearinghouse_limited_completed_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    clearinghouse_limited_query_id: str | None = None

    # Screenshot S3 keys — updated as query progresses (pending → completed for full)
    clearinghouse_screenshot_s3_key: str | None = None  # full query card screenshot
    clearinghouse_limited_screenshot_s3_key: str | None = (
        None  # limited query result screenshot
    )

    # CDL review
    cdl_review_status: str | None = None
    cdl_review_notes: str | None = None

    # PSP (Pre-Employment Screening Program)
    # Switch providers without adding new columns — just update psp_provider.
    psp_provider: str | None = None  # "fmcsa" | future providers
    psp_order_id: str | None = None  # provider's request ID
    psp_status: str | None = None  # "pending"|"clear"|"review"|"error"|"not-found"
    psp_result: str | None = None  # "pass"|"fail"|"review"
    psp_ordered_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    psp_completed_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    psp_report_url: str | None = None
    psp_inspection_count: int | None = None  # 3 years of inspections
    psp_violation_count: int | None = None
    psp_crash_count: int | None = None  # 5 years of crashes
    psp_oos_rate: float | None = None  # out-of-service rate percentage
    psp_raw_response: dict | None = Field(
        default=None,
        sa_column=Column(sa.JSON, nullable=True),
    )

    # Document references for generated screening PDFs
    psp_report_document_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("entity_documents.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
    mvr_report_document_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("entity_documents.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )


class Driver(DriverBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "drivers"

    id: int | None = Field(default=None, primary_key=True)
    hashed_password: str | None = Field(default=None)
    password_reset_token: str | None = Field(default=None)
    password_reset_expiry: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    last_login_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    archived_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    archived_reason: str | None = Field(default=None)

    client: Optional["Client"] = Relationship(
        back_populates="drivers",
    )
    application: Optional["DriverApplication"] = Relationship(
        back_populates="driver",
        sa_relationship_kwargs={"uselist": False, "cascade": "all, delete-orphan"},
    )

    async def get_application(
        self, db: "sa.ext.asyncio.AsyncSession"
    ) -> "DriverApplication":
        from sqlmodel import select

        from src.db.models.driver_application import DriverApplication

        stmt = select(DriverApplication).where(DriverApplication.driver_id == self.id)
        result = await db.execute(stmt)
        app = result.scalars().first()

        if not app:
            app = DriverApplication(driver_id=self.id)
            app.first_name = self.first_name
            app.last_name = self.last_name
            app.middle_name = self.middle_name
            app.email = self.email
            app.phone = self.phone
            app.license_number = self.license_number
            app.license_state = self.license_state
            app.license_class = self.license_class

            if self.date_of_birth:
                app.date_of_birth = self.date_of_birth

            if self.license_expiry:
                app.license_expiration = (
                    self.license_expiry.date()
                    if hasattr(self.license_expiry, "date")
                    else self.license_expiry
                )

            db.add(app)
            await db.commit()
            await db.refresh(app)

        return app


# ---------- Vehicle ----------


class VehicleBase(SQLModel):
    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    unit_number: str = Field(nullable=False, max_length=50)
    vin: str | None = Field(default=None, max_length=17)
    make: str | None = Field(default=None, max_length=50)
    model: str | None = Field(default=None, max_length=50)
    year: int | None = Field(default=None)
    license_plate: str | None = Field(default=None, max_length=20)
    license_plate_state: str | None = Field(default=None, max_length=5)
    type: VehicleType = Field(default=VehicleType.tractor)
    status: VehicleStatus = Field(default=VehicleStatus.active)
    color: str | None = Field(default=None, max_length=50)
    engine_type: str | None = Field(default=None, max_length=100)
    body_class: str | None = Field(default=None, max_length=100)
    gvwr: str | None = Field(default=None, max_length=50)
    odometer_miles: int | None = Field(default=None)
    registration_expiry: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    inspection_expiry: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    registered_address: str | None = Field(default=None, max_length=255)
    notes: str | None = Field(default=None)
    linked_trailer_id: int | None = Field(
        default=None,
        sa_column=Column(sa.Integer, sa.ForeignKey("vehicles.id"), nullable=True),
    )


class Vehicle(VehicleBase, TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "vehicles"

    id: int | None = Field(default=None, primary_key=True)
    archived_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    archived_reason: str | None = Field(default=None)


class VehicleAssignment(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "vehicle_assignments"
    __table_args__ = (
        # Partial unique index: only one ACTIVE assignment per (driver, vehicle).
        # Historical ended rows are unrestricted — a driver may be re-assigned
        # to the same vehicle after a prior assignment has ended.
        sa.Index(
            "uq_active_driver_vehicle",
            "driver_id",
            "vehicle_id",
            unique=True,
            postgresql_where=sa.text("status = 'active'"),
        ),
    )

    id: int | None = Field(default=None, primary_key=True)
    vehicle_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("vehicles.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    driver_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("drivers.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    client_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    role: AssignmentRole = Field(default=AssignmentRole.primary)
    status: AssignmentStatus = Field(
        default=AssignmentStatus.active, sa_column=Column(sa.String, index=True)
    )
    start_date: datetime = Field(
        default_factory=lambda: datetime.now(UTC), sa_type=sa.DateTime(timezone=True)
    )
    end_date: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))
    ended_by_user_id: int | None = Field(default=None)
    notes: str | None = Field(default=None)
