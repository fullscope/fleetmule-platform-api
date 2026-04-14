from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Optional

import sqlalchemy as sa
from fleetmule_core.db.mixins import CRUDMixin, TimestampMixin
from sqlmodel import Column, Field, Relationship, SQLModel

if TYPE_CHECKING:
    from fleetmule_core.models.driver import Driver


class EmploymentHistory(CRUDMixin, TimestampMixin, SQLModel, table=True):
    __tablename__ = "employment_history"

    id: int | None = Field(default=None, primary_key=True)
    driver_application_id: int = Field(
        foreign_key="driver_applications.id", ondelete="CASCADE"
    )

    employer_name: str | None = Field(default=None, max_length=255)
    employer_email: str | None = Field(default=None, max_length=255)
    employer_phone: str | None = Field(default=None, max_length=20)
    employer_address: str | None = Field(default=None, max_length=255)
    employer_city: str | None = Field(default=None, max_length=100)
    employer_state: str | None = Field(default=None, max_length=100)
    employer_zip: str | None = Field(default=None, max_length=20)
    employer_country: str | None = Field(default=None, max_length=100)

    position_held: str | None = Field(default=None, max_length=100)
    start_date: date | None = Field(default=None)
    end_date: date | None = Field(default=None)
    is_current: bool | None = Field(default=None)

    reason_for_leaving: str | None = Field(default=None)
    subject_to_fmcsr: bool | None = Field(default=None)
    operated_cmv: bool | None = Field(default=None)
    had_accidents: bool | None = Field(default=None)
    may_contact_employer: bool | None = Field(default=None)
    terminated_discharged: bool | None = Field(default=None)

    type_of_equipment: str | None = Field(default=None, max_length=100)
    number_of_states_driven: int | None = Field(default=None)

    application: Optional["DriverApplication"] = Relationship(
        back_populates="employment_history"
    )


class AddressHistory(CRUDMixin, TimestampMixin, SQLModel, table=True):
    __tablename__ = "address_history"

    id: int | None = Field(default=None, primary_key=True)
    driver_application_id: int = Field(
        foreign_key="driver_applications.id", ondelete="CASCADE"
    )

    street_address: str | None = Field(default=None, max_length=255)
    city: str | None = Field(default=None, max_length=100)
    state_province: str | None = Field(default=None, max_length=100)
    zip_postal: str | None = Field(default=None, max_length=20)
    country: str | None = Field(default=None, max_length=100)

    from_date: date | None = Field(default=None)
    to_date: date | None = Field(default=None)

    application: Optional["DriverApplication"] = Relationship(
        back_populates="address_history"
    )


class Violation(CRUDMixin, TimestampMixin, SQLModel, table=True):
    __tablename__ = "violations"

    id: int | None = Field(default=None, primary_key=True)
    driver_application_id: int = Field(
        foreign_key="driver_applications.id", ondelete="CASCADE"
    )

    violation_date: date | None = Field(default=None)
    violation_type: str | None = Field(default=None, max_length=255)
    location: str | None = Field(default=None, max_length=255)
    state_province: str | None = Field(default=None, max_length=100)
    in_commercial_vehicle: bool | None = Field(default=None)
    penalty: str | None = Field(default=None, max_length=255)
    fine_amount: str | None = Field(default=None, max_length=100)

    application: Optional["DriverApplication"] = Relationship(
        back_populates="violations"
    )


class Accident(CRUDMixin, TimestampMixin, SQLModel, table=True):
    __tablename__ = "accidents"

    id: int | None = Field(default=None, primary_key=True)
    driver_application_id: int = Field(
        foreign_key="driver_applications.id", ondelete="CASCADE"
    )

    accident_date: date | None = Field(default=None)
    location: str | None = Field(default=None, max_length=255)
    city: str | None = Field(default=None, max_length=100)
    state_province: str | None = Field(default=None, max_length=100)
    description: str | None = Field(default=None)
    fatalities: int | None = Field(default=None)
    injuries: int | None = Field(default=None)
    hazmat_spill: bool | None = Field(default=None)
    preventable: bool | None = Field(default=None)
    vehicle_towed: bool | None = Field(default=None)
    in_commercial_vehicle: bool | None = Field(default=None)
    dot_recordable: bool | None = Field(default=None)
    ticketed: bool | None = Field(default=None)

    application: Optional["DriverApplication"] = Relationship(
        back_populates="accidents"
    )


class UnemploymentPeriod(CRUDMixin, TimestampMixin, SQLModel, table=True):
    __tablename__ = "unemployment_periods"

    id: int | None = Field(default=None, primary_key=True)
    driver_application_id: int = Field(
        foreign_key="driver_applications.id", ondelete="CASCADE"
    )

    from_date: date | None = Field(default=None)
    to_date: date | None = Field(default=None)
    reason: str | None = Field(default=None)

    application: Optional["DriverApplication"] = Relationship(
        back_populates="unemployment_periods"
    )


class DrivingExperience(CRUDMixin, TimestampMixin, SQLModel, table=True):
    __tablename__ = "driving_experience"

    id: int | None = Field(default=None, primary_key=True)
    driver_application_id: int = Field(
        foreign_key="driver_applications.id", ondelete="CASCADE"
    )

    equipment_type: str | None = Field(default=None, max_length=100)
    date_from: date | None = Field(default=None)
    date_to: date | None = Field(default=None)
    approx_miles: int | None = Field(default=None)

    application: Optional["DriverApplication"] = Relationship(
        back_populates="driving_experience"
    )


class DriverApplication(CRUDMixin, TimestampMixin, SQLModel, table=True):
    __tablename__ = "driver_applications"

    id: int | None = Field(default=None, primary_key=True)
    driver_id: int = Field(foreign_key="drivers.id", unique=True, index=True)
    telegram_chat_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.BigInteger,
            nullable=True,
            index=True,
            unique=True,
        ),
    )

    # Personal Information
    first_name: str | None = Field(default=None, max_length=100)
    middle_name: str | None = Field(default=None, max_length=100)
    last_name: str | None = Field(default=None, max_length=100)
    date_of_birth: date | None = Field(default=None)
    email: str | None = Field(default=None, max_length=255, index=True)
    phone: str | None = Field(default=None, max_length=20)
    secondary_phone: str | None = Field(default=None, max_length=20)
    preferred_contact_method: str | None = Field(default=None, max_length=20)
    best_contact_time: str | None = Field(default=None, max_length=50)
    date_available: date | None = Field(default=None)
    legal_right_to_work: bool | None = Field(default=None)
    emergency_contact_info: str | None = Field(
        default=None, description="Emergency contact name, phone, relationship, etc."
    )

    # Current Address
    street_address: str | None = Field(default=None, max_length=255)
    city: str | None = Field(default=None, max_length=100)
    state_province: str | None = Field(default=None, max_length=100)
    zip_postal: str | None = Field(default=None, max_length=20)
    country: str | None = Field(default=None, max_length=100)

    # SSN - stored encrypted
    ssn_encrypted: str | None = Field(
        default=None,
        max_length=500,
        sa_column_kwargs={"name": "ssn"},
        description="Encrypted SSN",
    )

    # License Information
    license_number: str | None = Field(default=None, max_length=50, index=True)
    license_state: str | None = Field(default=None, max_length=50)
    license_class: str | None = Field(default=None, max_length=10)
    license_expiration: date | None = Field(default=None)
    endorsements: str | None = Field(
        default=None, description="JSON string of endorsement codes"
    )
    is_commercial_license: bool | None = Field(default=None)
    license_country: str | None = Field(default=None, max_length=100)
    has_twic_card: bool | None = Field(default=None)
    is_current_license: bool | None = Field(default=None)

    # Previously Held License
    has_previously_held_license: bool | None = Field(default=None)
    prev_license_state: str | None = Field(default=None, max_length=50)
    prev_license_number: str | None = Field(default=None, max_length=50)
    prev_license_class: str | None = Field(default=None, max_length=10)
    prev_license_endorsements: str | None = Field(default=None)
    prev_license_date_from: date | None = Field(default=None)
    prev_license_date_to: date | None = Field(default=None)

    # Medical Certification
    dot_medical_expiration: date | None = Field(default=None)
    medical_examiner_name: str | None = Field(default=None, max_length=255)
    medical_examiner_registry_number: str | None = Field(default=None, max_length=50)

    # FMCSR Compliance
    has_cmv_disqualification: bool | None = Field(default=None)
    cmv_disqualification_explanation: str | None = Field(default=None)
    has_license_suspension: bool | None = Field(default=None)
    license_suspension_details: str | None = Field(default=None)
    has_license_denial: bool | None = Field(default=None)
    license_denial_details: str | None = Field(default=None)
    has_cmv_criminal_conviction: bool | None = Field(default=None)
    cmv_criminal_conviction_details: str | None = Field(default=None)
    has_law_violation_conviction: bool | None = Field(default=None)
    law_violation_conviction_details: str | None = Field(default=None)
    has_dot_violations: bool | None = Field(default=None)
    dot_violations_details: str | None = Field(default=None)
    has_drug_alcohol_program: bool | None = Field(default=None)
    drug_alcohol_program_details: str | None = Field(default=None)
    drug_alcohol_program_date: date | None = Field(default=None)

    # Military Service
    military_branch: str | None = Field(default=None, max_length=100)
    military_rank: str | None = Field(default=None, max_length=100)
    military_mos: str | None = Field(default=None, max_length=100)
    was_in_military: bool | None = Field(default=None)
    military_country: str | None = Field(default=None, max_length=100)
    military_start_date: date | None = Field(default=None)
    military_end_date: date | None = Field(default=None)
    can_obtain_dd214: bool | None = Field(default=None)
    dd214_discharge_type: str | None = Field(default=None, max_length=100)
    dd214_discharge_date: date | None = Field(default=None)
    is_honorable_discharge: bool | None = Field(default=None)

    # Education
    highest_education: str | None = Field(default=None, max_length=100)
    attended_other_school: bool | None = Field(default=None)
    school_name: str | None = Field(default=None, max_length=255)
    school_start_date: date | None = Field(default=None)
    school_end_date: date | None = Field(default=None)
    school_city: str | None = Field(default=None, max_length=100)
    school_state: str | None = Field(default=None, max_length=100)
    school_country: str | None = Field(default=None, max_length=100)
    school_phone: str | None = Field(default=None, max_length=20)
    school_major: str | None = Field(default=None, max_length=255)
    graduation_date: date | None = Field(default=None)

    # Driving School
    attended_driving_school: bool | None = Field(default=None)
    driving_school_name: str | None = Field(default=None, max_length=255)
    driving_school_address: str | None = Field(default=None, max_length=255)
    driving_school_start_date: date | None = Field(default=None)
    driving_school_end_date: date | None = Field(default=None)
    driving_school_city: str | None = Field(default=None, max_length=100)
    driving_school_state: str | None = Field(default=None, max_length=100)
    driving_school_country: str | None = Field(default=None, max_length=100)
    driving_school_phone: str | None = Field(default=None, max_length=20)
    driving_school_gpa: str | None = Field(default=None, max_length=20)
    driving_school_hours: int | None = Field(default=None)
    driving_school_skills: str | None = Field(
        default=None, description="JSON array of skills"
    )
    driving_school_instructor: str | None = Field(default=None, max_length=100)
    driving_school_certificate_number: str | None = Field(default=None, max_length=100)
    driving_school_graduated: bool | None = Field(default=None)
    driving_school_expected_graduation: date | None = Field(default=None)
    driving_school_subject_to_fmcsr: bool | None = Field(default=None)
    driving_school_safety_sensitive: bool | None = Field(default=None)

    # Previous Orientation
    had_previous_orientation: bool | None = Field(default=None)
    previous_orientation_date: date | None = Field(default=None)
    previous_orientation_location: str | None = Field(default=None, max_length=255)
    previous_orientation_not_hired_reason: str | None = Field(default=None)

    # Legal/Background
    has_felony: bool | None = Field(default=None)
    felony_explanation: str | None = Field(default=None)
    has_misdemeanor: bool | None = Field(default=None)
    misdemeanor_explanation: str | None = Field(default=None)
    failed_drug_test: bool | None = Field(default=None)
    moving_violations_count: int | None = Field(default=None)
    preventable_accidents_count: int | None = Field(default=None)
    reckless_driving_conviction: bool | None = Field(default=None)
    conviction_year: int | None = Field(default=None)

    has_prior_fmcsr_conviction: bool | None = Field(default=None)
    most_recent_conviction_date: date | None = Field(default=None)

    # Address History Context
    residence_3plus_years: bool | None = Field(default=None)

    # Consents
    promotional_communications_consent: bool | None = Field(default=None)
    fcra_consent: bool | None = Field(default=None)
    psp_consent: bool | None = Field(default=None)
    drug_alcohol_consent: bool | None = Field(default=None)
    electronic_signature_consent: bool | None = Field(default=None)
    clearinghouse_consent: bool | None = Field(default=None)
    mvr_release_consent: bool | None = Field(default=None)
    license_compliance_consent: bool | None = Field(default=None)
    other_compensated_work_consent: bool | None = Field(default=None)
    investigation_release_consent: bool | None = Field(default=None)
    drug_alcohol_policy_receipt: bool | None = Field(default=None)

    # Submission
    signature_name: str | None = Field(default=None, max_length=255)
    signature_data: str | None = Field(default=None)  # drawn signature as base64 PNG
    submitted_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    submission_ip: str | None = Field(default=None, max_length=45)

    # Manager modification tracking
    manager_modified: bool = Field(default=False)
    manager_modified_at: datetime | None = Field(
        default=None, sa_type=sa.DateTime(timezone=True)
    )
    manager_modified_by_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )

    # Chat & Application Session Tracking
    messages_history: list[dict] = Field(
        default_factory=list, sa_column=sa.Column(sa.JSON)
    )

    def add_message(
        self, role: str, content: str, pydantic_ai_messages_json: str | None = None
    ):
        """Helper to safely append to the messages_history list. Role should usually be 'user' or 'assistant'."""
        if self.messages_history is None:
            self.messages_history = []
        # Create a new list to ensure sqlalchemy detects the mutation
        new_history = list(self.messages_history)
        new_history.append(
            {
                "role": role,
                "content": content,
                "pydantic_ai_messages_json": pydantic_ai_messages_json,
                "timestamp": datetime.now(UTC).isoformat(),
            }
        )
        self.messages_history = new_history

    def clear_messages(self):
        """Clears the message history."""
        self.messages_history = []

    # Relationships
    driver: Optional["Driver"] = Relationship(back_populates="application")

    employment_history: list["EmploymentHistory"] = Relationship(
        back_populates="application",
        sa_relationship_kwargs={"lazy": "selectin", "cascade": "all, delete-orphan"},
    )
    address_history: list["AddressHistory"] = Relationship(
        back_populates="application",
        sa_relationship_kwargs={"lazy": "selectin", "cascade": "all, delete-orphan"},
    )
    violations: list["Violation"] = Relationship(
        back_populates="application",
        sa_relationship_kwargs={"lazy": "selectin", "cascade": "all, delete-orphan"},
    )
    accidents: list["Accident"] = Relationship(
        back_populates="application",
        sa_relationship_kwargs={"lazy": "selectin", "cascade": "all, delete-orphan"},
    )
    unemployment_periods: list["UnemploymentPeriod"] = Relationship(
        back_populates="application",
        sa_relationship_kwargs={"lazy": "selectin", "cascade": "all, delete-orphan"},
    )
    driving_experience: list["DrivingExperience"] = Relationship(
        back_populates="application",
        sa_relationship_kwargs={"lazy": "selectin", "cascade": "all, delete-orphan"},
    )

    @property
    def ssn_decrypted(self) -> str | None:
        """Decrypt and return the SSN."""
        if not self.ssn_encrypted:
            return None
        try:
            from src.db.encryption import get_encryption_service

            return get_encryption_service().decrypt(self.ssn_encrypted)
        except Exception as e:
            import structlog

            structlog.get_logger().error(
                "ssn_decryption_failed",
                error=str(e),
                has_encrypted_value=bool(self.ssn_encrypted),
            )
            return None

    @ssn_decrypted.setter
    def ssn_decrypted(self, value: str | None) -> None:
        """Encrypt and store the SSN."""
        if not value:
            self.ssn_encrypted = None
            return
        from src.db.encryption import get_encryption_service

        self.ssn_encrypted = get_encryption_service().encrypt(value)

    def get_required_fields(self) -> list[str]:
        """Return a list of fields that are currently required based on conditional logic."""
        required = [
            "first_name",
            "last_name",
            "date_of_birth",
            "email",
            "phone",
            "street_address",
            "city",
            "state_province",
            "zip_postal",
            "license_number",
            "license_state",
            "license_class",
            "license_expiration",
            "is_commercial_license",
            "is_current_license",
            "dot_medical_expiration",
            "has_cmv_disqualification",
            "has_license_suspension",
            "has_license_denial",
            "has_cmv_criminal_conviction",
            "has_law_violation_conviction",
            "has_dot_violations",
            "has_drug_alcohol_program",
            "was_in_military",
            "highest_education",
            "attended_other_school",
            "attended_driving_school",
            "had_previous_orientation",
            "has_felony",
            "has_misdemeanor",
            "failed_drug_test",
            "moving_violations_count",
            "preventable_accidents_count",
            "reckless_driving_conviction",
            "has_prior_fmcsr_conviction",
            "residence_3plus_years",
            "ssn",
            "emergency_contact_info",
        ]

        if self.was_in_military:
            required.extend(
                [
                    "military_branch",
                    "military_rank",
                    "military_mos",
                    "military_start_date",
                    "military_end_date",
                    "can_obtain_dd214",
                    "dd214_discharge_type",
                    "dd214_discharge_date",
                    "is_honorable_discharge",
                ]
            )

        if self.attended_other_school:
            required.extend(
                [
                    "school_name",
                    "school_start_date",
                    "school_end_date",
                    "school_major",
                    "graduation_date",
                ]
            )

        if self.attended_driving_school:
            required.extend(
                [
                    "driving_school_name",
                    "driving_school_address",
                    "driving_school_start_date",
                    "driving_school_end_date",
                    "driving_school_hours",
                    "driving_school_graduated",
                ]
            )

        if self.had_previous_orientation:
            required.extend(
                [
                    "previous_orientation_date",
                    "previous_orientation_location",
                    "previous_orientation_not_hired_reason",
                ]
            )

        if self.has_felony:
            required.append("felony_explanation")

        if self.has_misdemeanor:
            required.append("misdemeanor_explanation")

        if self.has_cmv_disqualification:
            required.append("cmv_disqualification_explanation")

        if self.has_license_suspension:
            required.append("license_suspension_details")

        if self.has_license_denial:
            required.append("license_denial_details")

        if self.has_cmv_criminal_conviction:
            required.append("cmv_criminal_conviction_details")

        if self.has_law_violation_conviction:
            required.append("law_violation_conviction_details")

        if self.has_dot_violations:
            required.append("dot_violations_details")

        if self.has_drug_alcohol_program:
            required.extend(
                ["drug_alcohol_program_details", "drug_alcohol_program_date"]
            )

        return required

    def get_progress(self) -> tuple[int, list[str], list[str]]:
        """Calculate application progress and return (percentage, known_fields, missing_fields)."""
        required_fields = self.get_required_fields()
        known = []
        missing = []

        for field in required_fields:
            if field == "ssn":
                if self.ssn_decrypted or self.ssn_encrypted:
                    known.append("ssn: [Provided]")
                else:
                    missing.append("ssn")
                continue

            val = getattr(self, field, None)
            if val is None:
                missing.append(field)
            elif isinstance(val, str) and not val.strip():
                missing.append(field)
            elif isinstance(val, list) and len(val) == 0:
                missing.append(field)
            elif isinstance(val, bool) and not val and field.endswith("_consent"):
                missing.append(field)
            else:
                known.append(f"{field}: {val}")

        # Validate Employment History
        if not self.employment_history:
            missing.append("employment_history")
        else:
            invalid_emps = []
            for i, emp in enumerate(self.employment_history):
                # Basic validation for an employment entry
                is_valid = all(
                    [
                        emp.employer_name and emp.employer_name.strip(),
                        emp.employer_city and emp.employer_city.strip(),
                        emp.employer_state and emp.employer_state.strip(),
                        emp.start_date,
                    ]
                )
                if not is_valid:
                    invalid_emps.append(i + 1)

            if invalid_emps:
                for idx in invalid_emps:
                    missing.append(f"employment_entry_{idx}_details")
            else:
                known.append(
                    f"employment_history: {len(self.employment_history)} entries"
                )

        # Validate Address History (if required)
        if self.residence_3plus_years is False:
            if not self.address_history:
                missing.append("address_history")
            else:
                invalid_addr = []
                for i, addr in enumerate(self.address_history):
                    is_valid = all(
                        [
                            addr.street_address and addr.street_address.strip(),
                            addr.city and addr.city.strip(),
                            addr.state_province and addr.state_province.strip(),
                            addr.from_date,
                            addr.to_date,
                        ]
                    )
                    if not is_valid:
                        invalid_addr.append(i + 1)

                if invalid_addr:
                    for idx in invalid_addr:
                        missing.append(f"address_history_entry_{idx}_details")
                else:
                    known.append(
                        f"address_history: {len(self.address_history)} entries"
                    )

        total = len(known) + len(missing)
        # Ensure progress is 100 only if missing is empty
        if not missing:
            progress = 100
        else:
            progress = min(99, int((len(known) / total) * 100)) if total > 0 else 0

        return progress, known, missing

    def get_section_progress(self) -> dict[str, dict]:
        """Calculate per-section progress for the structured agent prompt."""
        from src.services.agents.application_agent.models import APPLICATION_SECTIONS

        result: dict[str, dict] = {}

        for section_key, section_info in APPLICATION_SECTIONS.items():
            label = section_info["label"]
            base_fields: list[str] = list(section_info.get("fields", []))
            conditional_fields_map: dict[str, list[str]] = section_info.get(
                "conditional_fields", {}
            )
            is_collection: bool = section_info.get("is_collection", False)

            # --- Collection sections ---
            if is_collection:
                if section_key == "employment_history":
                    entries = self.employment_history or []
                    if not entries:
                        result[section_key] = {
                            "label": label,
                            "status": "not_started",
                            "known": [],
                            "missing": ["employment_history"],
                        }
                    else:
                        invalid_idxs = []
                        for i, emp in enumerate(entries):
                            is_valid = all(
                                [
                                    emp.employer_name and emp.employer_name.strip(),
                                    emp.employer_city and emp.employer_city.strip(),
                                    emp.employer_state and emp.employer_state.strip(),
                                    emp.start_date,
                                ]
                            )
                            if not is_valid:
                                invalid_idxs.append(i + 1)

                        if invalid_idxs:
                            result[section_key] = {
                                "label": label,
                                "status": "in_progress",
                                "known": [],
                                "missing": [
                                    f"employment_entry_{idx}_details"
                                    for idx in invalid_idxs
                                ],
                            }
                        else:
                            result[section_key] = {
                                "label": label,
                                "status": "complete",
                                "known": [
                                    f"employment_history: {len(entries)} entries"
                                ],
                                "missing": [],
                            }
                    continue

                if section_key == "address_history":
                    # Not required if residence_3plus_years is True
                    if self.residence_3plus_years is True:
                        result[section_key] = {
                            "label": label,
                            "status": "complete",
                            "known": [
                                "address_history: not required (3+ years at current address)"
                            ],
                            "missing": [],
                        }
                        continue

                    # Not yet determined — don't show as missing until
                    # residence_3plus_years question is answered
                    if self.residence_3plus_years is None:
                        result[section_key] = {
                            "label": label,
                            "status": "complete",
                            "known": [],
                            "missing": [],
                        }
                        continue

                    entries = self.address_history or []
                    if not entries:
                        result[section_key] = {
                            "label": label,
                            "status": "not_started",
                            "known": [],
                            "missing": ["address_history"],
                        }
                    else:
                        invalid_idxs = []
                        for i, addr in enumerate(entries):
                            is_valid = all(
                                [
                                    addr.street_address and addr.street_address.strip(),
                                    addr.city and addr.city.strip(),
                                    addr.state_province and addr.state_province.strip(),
                                    addr.from_date,
                                    addr.to_date,
                                ]
                            )
                            if not is_valid:
                                invalid_idxs.append(i + 1)

                        if invalid_idxs:
                            result[section_key] = {
                                "label": label,
                                "status": "in_progress",
                                "known": [],
                                "missing": [
                                    f"address_history_entry_{idx}_details"
                                    for idx in invalid_idxs
                                ],
                            }
                        else:
                            result[section_key] = {
                                "label": label,
                                "status": "complete",
                                "known": [f"address_history: {len(entries)} entries"],
                                "missing": [],
                            }
                    continue

            # --- Regular (non-collection) sections ---
            # Build full field list: base + applicable conditional fields
            all_fields = list(base_fields)
            for gate_field, cond_fields in conditional_fields_map.items():
                gate_val = getattr(self, gate_field, None)
                if gate_val is True:
                    all_fields.extend(cond_fields)

            known: list[str] = []
            missing: list[str] = []

            for field in all_fields:
                if field == "ssn":
                    if self.ssn_decrypted or self.ssn_encrypted:
                        known.append("ssn: [Provided]")
                    else:
                        missing.append("ssn")
                    continue

                val = getattr(self, field, None)
                if val is None:
                    missing.append(field)
                elif isinstance(val, str) and not val.strip():
                    missing.append(field)
                elif isinstance(val, list) and len(val) == 0:
                    missing.append(field)
                else:
                    known.append(f"{field}: {val}")

            if not missing:
                status = "complete"
            elif not known:
                status = "not_started"
            else:
                status = "in_progress"

            result[section_key] = {
                "label": label,
                "status": status,
                "known": known,
                "missing": missing,
            }

        return result
