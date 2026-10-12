from datetime import date, datetime
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    EmailStr,
    Field,
    field_validator,
)

_SIGNATURE_DATA_MAX_LENGTH = 500_000
_SIGNATURE_DATA_PREFIX = "data:image/"


def parse_flexible_date(value):
    """Parse dates in any reasonable format (natural language, various date formats)."""
    if value is None:
        return None
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        if not value.strip():
            return None
        from dateutil import parser as date_parser

        try:
            return date_parser.parse(value).date()
        except (ValueError, TypeError):
            return None  # Let Pydantic handle the None → validation will pass since field is Optional
    return value


FlexibleDate = Annotated[date | None, BeforeValidator(parse_flexible_date)]


class PersonalInfoUpdate(BaseModel):
    first_name: str | None = Field(default=None, description="The driver's first name")
    middle_name: str | None = Field(
        default=None, description="The driver's middle name"
    )
    last_name: str | None = Field(default=None, description="The driver's last name")
    date_of_birth: FlexibleDate = Field(
        default=None, description="The driver's date of birth"
    )
    email: str | None = Field(default=None, description="The driver's email address")
    phone: str | None = Field(
        default=None, description="The driver's primary phone number"
    )
    secondary_phone: str | None = Field(
        default=None, description="The driver's secondary phone number"
    )
    preferred_contact_method: str | None = Field(
        default=None,
        description="Preferred method of contact (Primary Phone/Cell Phone/Email/Text)",
    )
    best_contact_time: str | None = Field(
        default=None,
        description="Best time to contact the driver (Any/Morning/Afternoon/Night)",
    )
    date_available: FlexibleDate = Field(
        default=None, description="The date the driver is available to start work"
    )
    legal_right_to_work: bool | None = Field(
        default=None,
        description="Does the driver have legal right to work in the US?",
    )
    emergency_contact_name: str | None = Field(
        default=None, description="Name of the emergency contact", max_length=100
    )
    emergency_contact_info: str | None = Field(
        default=None, description="Emergency contact phone number or email"
    )
    emergency_contact_relationship: str | None = Field(
        default=None, description="Relationship to emergency contact", max_length=50
    )
    ssn: str | None = Field(
        default=None, description="The driver's Social Security Number (SSN) or SIN"
    )


class AddressUpdate(BaseModel):
    street_address: str | None = Field(
        default=None, description="Current street address"
    )
    city: str | None = Field(default=None, description="Current city")
    state_province: str | None = Field(
        default=None, description="Current state or province"
    )
    zip_postal: str | None = Field(
        default=None, description="Current zip or postal code"
    )
    country: str | None = Field(default=None, description="Current country")
    residence_3plus_years: bool | None = Field(
        default=None,
        description="Has the driver lived at this address for 3 or more years?",
    )


class LicenseUpdate(BaseModel):
    license_number: str | None = Field(
        default=None, description="Driver's license number"
    )
    license_state: str | None = Field(
        default=None, description="State or province that issued the license"
    )
    license_class: str | None = Field(
        default=None, description="License class (e.g., A, B, C)"
    )
    license_expiration: FlexibleDate = Field(
        default=None, description="License expiration date"
    )
    endorsements: str | None = Field(
        default=None,
        description="Comma-separated list of endorsements (e.g., Tanker, HazMat, Doubles/Triples, X)",
    )
    is_commercial_license: bool | None = Field(
        default=None, description="Is this a commercial driver's license (CDL)?"
    )
    license_country: str | None = Field(
        default=None, description="Country that issued the license"
    )
    has_twic_card: bool | None = Field(
        default=None, description="Does the driver have a TWIC card?"
    )
    is_current_license: bool | None = Field(
        default=None, description="Is this the driver's current license?"
    )
    has_previously_held_license: bool | None = Field(
        default=None,
        description="Has the driver ever held any license other than the one listed?",
    )
    prev_license_state: str | None = Field(
        default=None, description="State of previously held license"
    )
    prev_license_number: str | None = Field(
        default=None, description="Previously held license number"
    )
    prev_license_class: str | None = Field(
        default=None, description="Previously held license class"
    )
    prev_license_endorsements: str | None = Field(
        default=None, description="Previously held license endorsements"
    )
    prev_license_date_from: FlexibleDate = Field(
        default=None, description="Start date of previously held license"
    )
    prev_license_date_to: FlexibleDate = Field(
        default=None, description="End date of previously held license"
    )


class MedicalUpdate(BaseModel):
    dot_medical_expiration: FlexibleDate = Field(
        default=None, description="DOT Medical Card expiration date"
    )
    medical_examiner_name: str | None = Field(
        default=None, description="Name of the medical examiner"
    )
    medical_examiner_registry_number: str | None = Field(
        default=None, description="Medical examiner registry number"
    )


class FmcsrUpdate(BaseModel):
    has_cmv_disqualification: bool | None = Field(
        default=None,
        description="Is the driver currently disqualified from driving a CMV? (FMCSR 391.15)",
    )
    cmv_disqualification_explanation: str | None = Field(
        default=None, description="Explanation for CMV disqualification if applicable"
    )
    has_license_suspension: bool | None = Field(
        default=None,
        description="Has the driver's license ever been suspended or revoked?",
    )
    license_suspension_details: str | None = Field(
        default=None, description="Details and dates of license suspension/revocation"
    )
    has_license_denial: bool | None = Field(
        default=None, description="Has the driver ever been denied a license or permit?"
    )
    license_denial_details: str | None = Field(
        default=None, description="Details of license denial"
    )
    has_cmv_criminal_conviction: bool | None = Field(
        default=None,
        description="Ever been convicted of any criminal act involving the use of a CMV or while driving a CMV?",
    )
    cmv_criminal_conviction_details: str | None = Field(
        default=None, description="Details of CMV-related criminal conviction"
    )
    has_law_violation_conviction: bool | None = Field(
        default=None,
        description="Ever been convicted of any law violation? (Include ANY pleas of Guilty or No Contest except minor traffic)",
    )
    law_violation_conviction_details: str | None = Field(
        default=None, description="Details of law violation conviction"
    )
    has_dot_violations: bool | None = Field(
        default=None,
        description="Any DOT drug and alcohol testing violations, refusals, or positive tests?",
    )
    dot_violations_details: str | None = Field(
        default=None, description="Details of any DOT testing violations"
    )
    has_drug_alcohol_program: bool | None = Field(
        default=None,
        description="Tested positive, or refused to test, on a pre-employment drug/alcohol test in the past two years?",
    )
    drug_alcohol_program_details: str | None = Field(
        default=None,
        description="Explanation of positive pre-employment drug/alcohol test",
    )
    drug_alcohol_program_date: FlexibleDate = Field(
        default=None,
        description="Date of the last positive or refusal for pre-employment drug/alcohol test",
    )


class LegalUpdate(BaseModel):
    has_felony: bool | None = Field(
        default=None,
        description="Has the driver been convicted of any FMCSR 391.15 felony during on-duty time in the past 3 years?",
    )
    felony_explanation: str | None = Field(
        default=None, description="Details of any felony convictions"
    )
    has_misdemeanor: bool | None = Field(
        default=None,
        description="Any prior/separate felony convictions preceding the past 3 years? (Yes/No)",
    )
    misdemeanor_explanation: str | None = Field(
        default=None, description="Details of those prior convictions"
    )
    failed_drug_test: bool | None = Field(
        default=None, description="Has the driver failed a drug test?"
    )
    moving_violations_count: int | None = Field(
        default=None, description="Number of moving violations in the past 3 years"
    )
    preventable_accidents_count: int | None = Field(
        default=None, description="Number of preventable accidents in the past 3 years"
    )
    reckless_driving_conviction: bool | None = Field(
        default=None, description="Has the driver been convicted of reckless driving?"
    )
    conviction_year: int | None = Field(
        default=None, description="Year of the most recent conviction, if applicable"
    )
    has_prior_fmcsr_conviction: bool | None = Field(
        default=None,
        description="In the three years before the conviction, had you been convicted on a separate occasion of either the same offense or one of the other offenses listed?",
    )
    most_recent_conviction_date: FlexibleDate = Field(
        default=None, description="Date of most recent conviction identified"
    )


class ConsentsUpdate(BaseModel):
    promotional_communications_consent: bool | None = Field(
        default=None, description="Consent to receive promotional communications"
    )
    fcra_consent: bool | None = Field(
        default=None, description="Consent for FCRA background checks"
    )
    psp_consent: bool | None = Field(
        default=None, description="Consent for FMCSA PSP background reports"
    )
    drug_alcohol_consent: bool | None = Field(
        default=None, description="Consent for DOT Drug and Alcohol release"
    )
    electronic_signature_consent: bool | None = Field(
        default=None, description="Consent to use an electronic signature"
    )
    clearinghouse_consent: bool | None = Field(
        default=None, description="Consent for FMCSA Clearinghouse queries"
    )
    mvr_release_consent: bool | None = Field(
        default=None, description="Consent for release of Motor Vehicle Records"
    )
    license_compliance_consent: bool | None = Field(
        default=None,
        description="Certification of compliance with driver license requirements",
    )
    other_compensated_work_consent: bool | None = Field(
        default=None,
        description="Certification regarding other compensated work",
    )
    investigation_release_consent: bool | None = Field(
        default=None,
        description="Application certification and investigation release",
    )
    drug_alcohol_policy_receipt: bool | None = Field(
        default=None,
        description="Drug and alcohol policy certificate of receipt",
    )
    sms_consent: bool | None = Field(
        default=None, description="Consent for SMS/text message communications"
    )


class ConsentSubmission(BaseModel):
    fcra_consent: bool | None = None
    psp_consent: bool | None = None
    drug_alcohol_consent: bool | None = None
    clearinghouse_consent: bool | None = None
    electronic_signature_consent: bool | None = None
    mvr_release_consent: bool | None = None
    license_compliance_consent: bool | None = None
    other_compensated_work_consent: bool | None = None
    investigation_release_consent: bool | None = None
    drug_alcohol_policy_receipt: bool | None = None
    sms_consent: bool | None = None
    signature_name: str | None = Field(default=None, max_length=255)
    signature_data: str | None = None
    #: Where the signed forms are emailed, SSN included — so an address, not
    #: whatever string arrived.
    send_copy_email: EmailStr | None = None
    phone: str | None = Field(default=None, max_length=20)

    @field_validator("send_copy_email", mode="before")
    @classmethod
    def blank_copy_email_is_none(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("signature_data")
    @classmethod
    def validate_signature_data(cls, v: str | None) -> str | None:
        if v is None:
            return v
        if len(v) > _SIGNATURE_DATA_MAX_LENGTH:
            raise ValueError(
                f"signature_data exceeds maximum allowed size of {_SIGNATURE_DATA_MAX_LENGTH} characters"
            )
        if not v.startswith(_SIGNATURE_DATA_PREFIX):
            raise ValueError(
                "signature_data must be a valid image data URI starting with 'data:image/'"
            )
        return v


class MilitaryUpdate(BaseModel):
    was_in_military: bool | None = Field(
        default=None, description="Was the driver ever in the military?"
    )
    military_country: str | None = Field(
        default=None, description="Country of military service"
    )
    military_branch: str | None = Field(default=None, description="Branch of service")
    military_start_date: FlexibleDate = Field(
        default=None, description="Start date of military service"
    )
    military_end_date: FlexibleDate = Field(
        default=None, description="End date of military service"
    )
    military_rank: str | None = Field(default=None, description="Rank at discharge")
    military_mos: str | None = Field(
        default=None, description="Military occupational specialty"
    )
    can_obtain_dd214: bool | None = Field(
        default=None, description="Can the driver obtain their DD214 documentation?"
    )
    dd214_discharge_type: str | None = Field(
        default=None, description="The discharge type shown on the DD214"
    )
    dd214_discharge_date: FlexibleDate = Field(
        default=None, description="The date of discharge shown on the DD214"
    )
    is_honorable_discharge: bool | None = Field(
        default=None, description="Was this an honorable discharge?"
    )


class EducationUpdate(BaseModel):
    attended_other_school: bool | None = Field(
        default=None,
        description="Has the driver attended another school (not truck-related) in the last 3 years?",
    )
    school_name: str | None = Field(default=None, description="Name of the school")
    school_start_date: FlexibleDate = Field(
        default=None, description="Start date of schooling"
    )
    school_end_date: FlexibleDate = Field(
        default=None, description="End date of schooling"
    )
    school_city: str | None = Field(
        default=None, description="City where the school is located"
    )
    school_state: str | None = Field(
        default=None, description="State where the school is located"
    )
    school_country: str | None = Field(
        default=None, description="Country where the school is located"
    )
    school_phone: str | None = Field(
        default=None, description="Phone number of the school"
    )
    school_major: str | None = Field(
        default=None,
        description="What the driver studied (e.g., accounting, mechanics)",
    )
    highest_education: str | None = Field(
        default=None,
        description="The highest level of education successfully completed",
    )
    graduation_date: FlexibleDate = Field(
        default=None, description="Date of graduation, if applicable"
    )


class DrivingSchoolUpdate(BaseModel):
    attended_driving_school: bool | None = Field(
        default=None,
        description="Has the driver attended a commercial driver training school?",
    )
    driving_school_name: str | None = Field(
        default=None, description="Name of the truck driving school"
    )
    driving_school_address: str | None = Field(
        default=None, description="Address of the truck driving school"
    )
    driving_school_start_date: FlexibleDate = Field(
        default=None, description="Start date at the driving school"
    )
    driving_school_end_date: FlexibleDate = Field(
        default=None, description="End date at the driving school"
    )
    driving_school_city: str | None = Field(
        default=None, description="City where the truck school is located"
    )
    driving_school_state: str | None = Field(
        default=None, description="State/Province where the truck school is located"
    )
    driving_school_country: str | None = Field(
        default=None, description="Country where the truck school is located"
    )
    driving_school_phone: str | None = Field(
        default=None, description="Phone number for the truck school"
    )
    driving_school_gpa: str | None = Field(
        default=None, description="GPA at the truck school"
    )
    driving_school_hours: int | None = Field(
        default=None, description="Hours of instruction received"
    )
    driving_school_skills: str | None = Field(
        default=None,
        description="Skills trained (e.g., Border Crossing, Log Books, FMCSR, HazMat)",
    )
    driving_school_instructor: str | None = Field(
        default=None, description="Name of the instructor"
    )
    driving_school_certificate_number: str | None = Field(
        default=None, description="Certificate number"
    )
    driving_school_graduated: bool | None = Field(
        default=None, description="Did the driver graduate from the truck school?"
    )
    driving_school_expected_graduation: FlexibleDate = Field(
        default=None, description="Expected graduation date, if not yet graduated"
    )
    driving_school_subject_to_fmcsr: bool | None = Field(
        default=None,
        description="Subject to FMCSR/Transport Canada safety regs while at truck school?",
    )
    driving_school_safety_sensitive: bool | None = Field(
        default=None,
        description="Performed safety-sensitive functions regulated by DOT while in school?",
    )


class PreviousOrientationUpdate(BaseModel):
    had_previous_orientation: bool | None = Field(
        default=None,
        description="Been employed, contracted, or attended a company orientation in the last 3 years?",
    )
    previous_orientation_location: str | None = Field(
        default=None, description="Location of the previous orientation"
    )
    previous_orientation_date: FlexibleDate = Field(
        default=None, description="Date of the previous orientation"
    )
    previous_orientation_not_hired_reason: str | None = Field(
        default=None, description="Reason for not being hired (if applicable)"
    )


class EmploymentHistoryCreate(BaseModel):
    employer_name: str | None = Field(default=None, description="Name of the employer")
    start_date: FlexibleDate = Field(
        default=None, description="Start date of employment"
    )
    end_date: FlexibleDate = Field(default=None, description="End date of employment")
    employer_address: str | None = Field(
        default=None, description="Employer's street address"
    )
    employer_city: str | None = Field(default=None, description="Employer's city")
    employer_state: str | None = Field(
        default=None, description="Employer's state/province"
    )
    employer_zip: str | None = Field(
        default=None, description="Employer's zip/postal code"
    )
    employer_country: str | None = Field(default=None, description="Employer's country")
    employer_phone: str | None = Field(
        default=None, description="Employer's phone number"
    )
    employer_email: str | None = Field(
        default=None, description="Employer's email address"
    )
    employer_dot: str | None = Field(
        default=None, max_length=20, description="Employer USDOT number when known"
    )
    # max_length mirrors the employment_history column widths. SQLModel disables
    # validation on table=True models, so without these an overlong value is a
    # Postgres StringDataRightTruncation (500) instead of a 422.
    employer_mc: str | None = Field(
        default=None, max_length=20, description="Employer MC number when known"
    )
    employer_dba: str | None = Field(
        default=None, max_length=255, description="Employer DBA name when known"
    )
    employer_officer: str | None = Field(
        default=None,
        max_length=255,
        description="Company officer name from carrier census",
    )
    employer_mailing_address: str | None = Field(
        default=None, max_length=255, description="Employer mailing street address"
    )
    employer_mailing_city: str | None = Field(
        default=None, max_length=100, description="Employer mailing city"
    )
    employer_mailing_state: str | None = Field(
        default=None, max_length=100, description="Employer mailing state"
    )
    employer_mailing_zip: str | None = Field(
        default=None, max_length=20, description="Employer mailing zip"
    )
    employer_operating_status: str | None = Field(
        default=None,
        max_length=40,
        description="FMCSA census operating status (ACTIVE/INACTIVE), not authority",
    )
    employer_out_of_service: bool | None = Field(
        default=None, description="Whether the employer has an active OOS order"
    )
    position_held: str | None = Field(
        default=None, description="Position held by the driver"
    )
    reason_for_leaving: str | None = Field(
        default=None, description="Reason the driver left this employer"
    )
    terminated_discharged: bool | None = Field(
        default=None, description="Was the driver terminated, discharged, or laid off?"
    )
    is_current: bool | None = Field(
        default=None, description="Is this the driver's current employer?"
    )
    may_contact_employer: bool | None = Field(
        default=None, description="May we contact this employer at this time?"
    )
    operated_cmv: bool | None = Field(
        default=None,
        description="Did the driver operate a commercial motor vehicle (CMV) here?",
    )
    subject_to_fmcsr: bool | None = Field(
        default=None, description="Was the driver subject to FMCSR regulations here?"
    )
    had_accidents: bool | None = Field(
        default=None,
        description="Did the driver have any accidents while employed here?",
    )
    type_of_equipment: str | None = Field(
        default=None, description="Type of equipment driven"
    )
    number_of_states_driven: int | None = Field(
        default=None, description="Number of states driven in"
    )


class AddressHistoryCreate(BaseModel):
    street_address: str | None = Field(
        default=None, description="Previous street address"
    )
    city: str | None = Field(default=None, description="Previous city")
    state_province: str | None = Field(
        default=None, description="Previous state or province"
    )
    zip_postal: str | None = Field(
        default=None, description="Previous zip or postal code"
    )
    country: str | None = Field(default=None, description="Previous country")
    from_date: FlexibleDate = Field(
        default=None, description="Date the driver moved in"
    )
    to_date: FlexibleDate = Field(default=None, description="Date the driver moved out")


class ViolationCreate(BaseModel):
    violation_date: FlexibleDate = Field(
        default=None, description="Date of the moving violation or traffic conviction"
    )
    violation_type: str | None = Field(
        default=None, description="Charge or description of the violation"
    )
    location: str | None = Field(
        default=None, description="City/location of the violation"
    )
    state_province: str | None = Field(
        default=None, description="State or province where the violation occurred"
    )
    in_commercial_vehicle: bool | None = Field(
        default=None,
        description="Was the driver in a commercial vehicle during the violation?",
    )
    penalty: str | None = Field(
        default=None,
        description="Penalty or fine types (Fine/Suspension/Revocation/Community Service/Other)",
    )
    fine_amount: str | None = Field(
        default=None, description="Amount of the fine (if applicable)"
    )


class AccidentCreate(BaseModel):
    accident_date: FlexibleDate = Field(
        default=None, description="Date of the accident/incident"
    )
    location: str | None = Field(
        default=None, description="General location or intersection of the accident"
    )
    city: str | None = Field(
        default=None, description="City where the accident occurred"
    )
    state_province: str | None = Field(
        default=None, description="State/Province where the accident occurred"
    )
    description: str | None = Field(
        default=None, description="Detailed description of the accident"
    )
    fatalities: int | None = Field(
        default=None, description="Number of fatalities in the accident"
    )
    injuries: int | None = Field(
        default=None, description="Number of injuries in the accident"
    )
    hazmat_spill: bool | None = Field(
        default=None,
        description="Did the accident involve a hazardous materials spill?",
    )
    preventable: bool | None = Field(
        default=None, description="Was the accident deemed preventable?"
    )
    vehicle_towed: bool | None = Field(
        default=None, description="Was any vehicle towed from the scene?"
    )
    in_commercial_vehicle: bool | None = Field(
        default=None, description="Was the driver operating a commercial vehicle?"
    )
    dot_recordable: bool | None = Field(
        default=None, description="Was this a DOT recordable accident?"
    )
    ticketed: bool | None = Field(
        default=None, description="Was the driver ticketed for the accident?"
    )


class UnemploymentPeriodCreate(BaseModel):
    from_date: FlexibleDate = Field(
        default=None, description="Start date of unemployment"
    )
    to_date: FlexibleDate = Field(default=None, description="End date of unemployment")
    reason: str | None = Field(default=None, description="Reason for unemployment")


class EmploymentHistoryUpdate(EmploymentHistoryCreate):
    """Update an existing employment history entry by its ID."""

    id: int = Field(description="ID of the employment entry to update")


class AddressHistoryUpdate(AddressHistoryCreate):
    """Update an existing address history entry by its ID."""

    id: int = Field(description="ID of the address entry to update")


class ViolationUpdate(ViolationCreate):
    """Update an existing violation entry by its ID."""

    id: int = Field(description="ID of the violation entry to update")


class AccidentUpdate(AccidentCreate):
    """Update an existing accident entry by its ID."""

    id: int = Field(description="ID of the accident entry to update")


class UnemploymentPeriodUpdate(UnemploymentPeriodCreate):
    """Update an existing unemployment period entry by its ID."""

    id: int = Field(description="ID of the unemployment period entry to update")


class EmploymentHistoryRead(EmploymentHistoryCreate):
    id: int
    source: str | None = None


class PspEmployerRefRead(BaseModel):
    dot: str
    carrier_name: str


class PspEmploymentMismatchRead(BaseModel):
    missing_from_application: list[PspEmployerRefRead] = Field(default_factory=list)
    extra_on_application: list[EmploymentHistoryRead] = Field(default_factory=list)


class PspIncompleteEmploymentEntryRead(BaseModel):
    id: int
    employer_name: str | None = None
    employer_dot: str | None = None
    missing_start_date: bool = False
    missing_end_date: bool = False


class PspEmploymentStatusRead(BaseModel):
    available: bool = False
    matches: bool | None = None
    mismatches: PspEmploymentMismatchRead = Field(
        default_factory=PspEmploymentMismatchRead
    )
    incomplete_psp_entries: list[PspIncompleteEmploymentEntryRead] = Field(
        default_factory=list
    )


class PspPevMismatchRead(BaseModel):
    missing_from_pev: list[PspEmployerRefRead] = Field(default_factory=list)


class PspPevComparisonStatusRead(BaseModel):
    available: bool = False
    matches: bool | None = None
    mismatches: PspPevMismatchRead = Field(default_factory=PspPevMismatchRead)


class PspPevAddEmployerRequest(BaseModel):
    dot: str = Field(min_length=1, max_length=20)
    carrier_name: str = Field(min_length=1, max_length=255)


class PspPevAddEmployerResponse(BaseModel):
    employment_entry: EmploymentHistoryRead
    message: str = "Employer added to application and PEV"


class AddressHistoryRead(AddressHistoryCreate):
    id: int


class ViolationRead(ViolationCreate):
    id: int


class AccidentRead(AccidentCreate):
    id: int


class UnemploymentPeriodRead(UnemploymentPeriodCreate):
    id: int


class DrivingExperienceCreate(BaseModel):
    equipment_type: str | None = Field(
        default=None,
        description="Type of equipment operated (e.g., Van, Tank, Flat, Straight Truck)",
    )
    date_from: FlexibleDate = Field(
        default=None,
        description="Approximate start date of experience with this equipment",
    )
    date_to: FlexibleDate = Field(
        default=None,
        description="Approximate end date of experience with this equipment",
    )
    approx_miles: int | None = Field(
        default=None,
        description="Approximate miles driven with this equipment type",
    )


class DrivingExperienceRead(DrivingExperienceCreate):
    id: int


class PortalProgressRead(BaseModel):
    """How far a driver portal applicant has got, before they apply (ENG-924).

    Which questions they have answered — never the answers, which stay on
    the driver's own profile until they sign and submit. ``fields`` uses this
    schema's field names (``ssn_last_four`` for the SSN). A question asked
    only after a "yes" is never listed: its gate question stands for it, and
    counts as answered once it is answered and, if "yes", followed up.
    Violations and accidents are not reported at all.
    """

    progress: int = Field(
        description="The percentage the driver portal shows the driver (0-100)."
    )
    fields: dict[str, bool] = Field(
        default_factory=dict,
        description="Application field -> whether the driver has answered it.",
    )
    employment_history: bool = Field(
        default=False, description="Whether the employment history is complete."
    )
    address_history: bool = Field(
        default=False,
        description="Whether the address history is complete or not required.",
    )
    started_at: datetime | None = Field(
        default=None, description="When the driver first opened the apply link."
    )
    updated_at: datetime | None = Field(
        default=None, description="When the progress last changed."
    )


class DriverApplicationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    driver_id: int

    # Personal
    first_name: str | None = None
    middle_name: str | None = None
    last_name: str | None = None
    date_of_birth: date | None = None
    email: str | None = None
    phone: str | None = None
    secondary_phone: str | None = None
    preferred_contact_method: str | None = None
    best_contact_time: str | None = None
    date_available: date | None = None
    legal_right_to_work: bool | None = None
    emergency_contact_name: str | None = None
    emergency_contact_info: str | None = None
    emergency_contact_relationship: str | None = None
    # SSN — only last 4 digits are exposed to carriers
    ssn_last_four: str | None = None

    # Address
    street_address: str | None = None
    city: str | None = None
    state_province: str | None = None
    zip_postal: str | None = None
    country: str | None = None
    residence_3plus_years: bool | None = None

    # Employment — true lets an empty employment history count as complete
    no_previous_employment: bool | None = None

    # License
    license_number: str | None = None
    license_state: str | None = None
    license_class: str | None = None
    license_expiration: date | None = None
    endorsements: str | None = None
    is_commercial_license: bool | None = None
    license_country: str | None = None
    has_twic_card: bool | None = None
    is_current_license: bool | None = None
    has_previously_held_license: bool | None = None
    prev_license_state: str | None = None
    prev_license_number: str | None = None
    prev_license_class: str | None = None
    prev_license_endorsements: str | None = None
    prev_license_date_from: date | None = None
    prev_license_date_to: date | None = None

    # Medical
    dot_medical_expiration: date | None = None
    medical_examiner_name: str | None = None
    medical_examiner_registry_number: str | None = None

    # FMCSR
    has_cmv_disqualification: bool | None = None
    cmv_disqualification_explanation: str | None = None
    has_license_suspension: bool | None = None
    license_suspension_details: str | None = None
    has_license_denial: bool | None = None
    license_denial_details: str | None = None
    has_cmv_criminal_conviction: bool | None = None
    cmv_criminal_conviction_details: str | None = None
    has_law_violation_conviction: bool | None = None
    law_violation_conviction_details: str | None = None
    has_dot_violations: bool | None = None
    dot_violations_details: str | None = None
    has_drug_alcohol_program: bool | None = None
    drug_alcohol_program_details: str | None = None
    drug_alcohol_program_date: date | None = None

    # Military
    was_in_military: bool | None = None
    military_country: str | None = None
    military_branch: str | None = None
    military_start_date: date | None = None
    military_end_date: date | None = None
    military_rank: str | None = None
    military_mos: str | None = None
    can_obtain_dd214: bool | None = None
    dd214_discharge_type: str | None = None
    dd214_discharge_date: date | None = None
    is_honorable_discharge: bool | None = None

    # Education
    highest_education: str | None = None
    attended_other_school: bool | None = None
    school_name: str | None = None
    school_start_date: date | None = None
    school_end_date: date | None = None
    school_city: str | None = None
    school_state: str | None = None
    school_country: str | None = None
    school_phone: str | None = None
    school_major: str | None = None
    graduation_date: date | None = None

    # Driving School
    attended_driving_school: bool | None = None
    driving_school_name: str | None = None
    driving_school_address: str | None = None
    driving_school_start_date: date | None = None
    driving_school_end_date: date | None = None
    driving_school_city: str | None = None
    driving_school_state: str | None = None
    driving_school_country: str | None = None
    driving_school_phone: str | None = None
    driving_school_gpa: str | None = None
    driving_school_hours: int | None = None
    driving_school_skills: str | None = None
    driving_school_instructor: str | None = None
    driving_school_certificate_number: str | None = None
    driving_school_graduated: bool | None = None
    driving_school_expected_graduation: date | None = None
    driving_school_subject_to_fmcsr: bool | None = None
    driving_school_safety_sensitive: bool | None = None

    # Previous Orientation
    had_previous_orientation: bool | None = None
    previous_orientation_date: date | None = None
    previous_orientation_location: str | None = None
    previous_orientation_not_hired_reason: str | None = None

    # Legal
    has_felony: bool | None = None
    felony_explanation: str | None = None
    has_misdemeanor: bool | None = None
    misdemeanor_explanation: str | None = None
    failed_drug_test: bool | None = None
    moving_violations_count: int | None = None
    preventable_accidents_count: int | None = None
    reckless_driving_conviction: bool | None = None
    conviction_year: int | None = None
    has_prior_fmcsr_conviction: bool | None = None
    most_recent_conviction_date: date | None = None

    # Consents
    promotional_communications_consent: bool | None = None
    fcra_consent: bool | None = None
    psp_consent: bool | None = None
    drug_alcohol_consent: bool | None = None
    electronic_signature_consent: bool | None = None
    clearinghouse_consent: bool | None = None
    mvr_release_consent: bool | None = None
    license_compliance_consent: bool | None = None
    other_compensated_work_consent: bool | None = None
    investigation_release_consent: bool | None = None
    drug_alcohol_policy_receipt: bool | None = None
    sms_consent: bool | None = Field(
        default=None, description="Consent for SMS/text message communications"
    )

    # Submission
    signature_name: str | None = None
    signature_data: str | None = None
    submitted_at: datetime | None = None
    updated_at: datetime | None = None
    submission_ip: str | None = None

    messages_history: list[dict] = Field(default_factory=list)

    # Manager modification tracking
    manager_modified: bool = False
    manager_modified_at: datetime | None = None
    manager_modified_by_id: int | None = None

    # Relationships
    employment_history: list[EmploymentHistoryRead] = []
    address_history: list[AddressHistoryRead] = []
    violations: list[ViolationRead] = []
    accidents: list[AccidentRead] = []
    unemployment_periods: list[UnemploymentPeriodRead] = []
    driving_experience: list[DrivingExperienceRead] = []

    # Filled in on the driver portal but not yet submitted; None otherwise.
    portal_progress: PortalProgressRead | None = None


class DriverApplicationUpdate(BaseModel):
    # Personal
    first_name: str | None = Field(
        default=None, description="Applicant's legal first name."
    )
    middle_name: str | None = Field(
        default=None, description="Applicant's middle name or initial."
    )
    last_name: str | None = Field(
        default=None, description="Applicant's legal last name."
    )
    date_of_birth: date | None = Field(
        default=None, description="Applicant's date of birth. ISO date (YYYY-MM-DD)."
    )
    ssn: str | None = Field(
        default=None,
        description="Social Security number, write-only: the number is never shown back, and a blank keeps the one on file. Needs hiring permission.",
    )
    email: str | None = Field(
        default=None,
        description="Applicant's email address; application and consent links are sent here.",
    )
    phone: str | None = Field(
        default=None, description="Applicant's main phone number, with area code."
    )
    secondary_phone: str | None = Field(
        default=None, description="A second phone number for the applicant."
    )
    preferred_contact_method: str | None = Field(
        default=None,
        description="How the applicant prefers to be reached, e.g. phone, text or email.",
    )
    best_contact_time: str | None = Field(
        default=None,
        description="When the applicant is easiest to reach, in their words, e.g. 'after 5pm CT'.",
    )
    date_available: date | None = Field(
        default=None,
        description="First day the applicant could start work. ISO date (YYYY-MM-DD).",
    )
    legal_right_to_work: bool | None = Field(
        default=None,
        description="True if the applicant is legally authorized to work in the US.",
    )
    emergency_contact_name: str | None = Field(
        default=None,
        max_length=100,
        description="Name of the applicant's emergency contact.",
    )
    emergency_contact_info: str | None = Field(
        default=None,
        description="Phone number or other contact details of the emergency contact.",
    )
    emergency_contact_relationship: str | None = Field(
        default=None,
        max_length=50,
        description="How the emergency contact is related to the applicant, e.g. spouse.",
    )

    # Address
    street_address: str | None = Field(
        default=None,
        description="Applicant's street address including any unit, on one line. City, state and ZIP go in their own fields.",
    )
    city: str | None = Field(default=None, description="City the applicant lives in.")
    state_province: str | None = Field(
        default=None,
        description="State the applicant LIVES in, not the state that issued the licence (that is license_state).",
    )
    zip_postal: str | None = Field(
        default=None, description="ZIP or postal code of the applicant's address."
    )
    country: str | None = Field(
        default=None, description="Country of the applicant's address."
    )
    residence_3plus_years: bool | None = Field(
        default=None,
        description="True if the applicant has lived at this address for three years or more; false means the address history must be filled in.",
    )

    # Employment — true lets an empty employment history count as complete
    no_previous_employment: bool | None = Field(
        default=None,
        description="True if the applicant has no previous employment to list, so an empty employment history counts as complete.",
    )

    # License
    license_number: str | None = Field(
        default=None,
        description="Driver's licence number exactly as printed on the CDL.",
    )
    license_state: str | None = Field(
        default=None,
        description="Two-letter code of the state that issued the licence, e.g. TX.",
    )
    license_class: str | None = Field(default=None, description="CDL class: A, B or C.")
    license_expiration: date | None = Field(
        default=None,
        description="Expiration date of the driver's LICENCE (CDL), not the DOT medical card (that is dot_medical_expiration). ISO date (YYYY-MM-DD).",
    )
    endorsements: str | None = Field(
        default=None, description="CDL endorsements as letters, e.g. 'H, N, T'."
    )
    is_commercial_license: bool | None = Field(
        default=None,
        description="True if the licence is a commercial driver's licence.",
    )
    license_country: str | None = Field(
        default=None, description="Country that issued the licence."
    )
    has_twic_card: bool | None = Field(
        default=None, description="True if the applicant holds a TWIC card."
    )
    is_current_license: bool | None = Field(
        default=None,
        description="True if this is the applicant's current, valid licence.",
    )
    has_previously_held_license: bool | None = Field(
        default=None,
        description="True if the applicant held another licence in the past; then the prev_license_* fields apply.",
    )
    prev_license_state: str | None = Field(
        default=None, description="State that issued the previous licence."
    )
    prev_license_number: str | None = Field(
        default=None, description="Number of the previous licence."
    )
    prev_license_class: str | None = Field(
        default=None, description="Class of the previous licence."
    )
    prev_license_endorsements: str | None = Field(
        default=None, description="Endorsements on the previous licence."
    )
    prev_license_date_from: date | None = Field(
        default=None,
        description="When the previous licence was first held. ISO date (YYYY-MM-DD).",
    )
    prev_license_date_to: date | None = Field(
        default=None,
        description="When the previous licence stopped being held. ISO date (YYYY-MM-DD).",
    )

    # Medical
    dot_medical_expiration: date | None = Field(
        default=None,
        description="Expiration date of the DOT medical examiner's certificate (medical card), not the licence (that is license_expiration). ISO date (YYYY-MM-DD).",
    )
    medical_examiner_name: str | None = Field(
        default=None,
        description="Name of the medical examiner on the DOT medical certificate.",
    )
    medical_examiner_registry_number: str | None = Field(
        default=None, description="National Registry number of the medical examiner."
    )

    # FMCSR
    has_cmv_disqualification: bool | None = Field(
        default=None,
        description="True if the applicant was ever disqualified from driving a commercial motor vehicle; explain in cmv_disqualification_explanation.",
    )
    cmv_disqualification_explanation: str | None = Field(
        default=None, description="Explanation of the CMV disqualification."
    )
    has_license_suspension: bool | None = Field(
        default=None,
        description="True if any licence of the applicant was ever suspended or revoked; details in license_suspension_details.",
    )
    license_suspension_details: str | None = Field(
        default=None, description="Details of the licence suspension or revocation."
    )
    has_license_denial: bool | None = Field(
        default=None,
        description="True if the applicant was ever denied a licence or permit; details in license_denial_details.",
    )
    license_denial_details: str | None = Field(
        default=None, description="Details of the licence denial."
    )
    has_cmv_criminal_conviction: bool | None = Field(
        default=None,
        description="True if the applicant was convicted of a criminal offence while driving a CMV; details in cmv_criminal_conviction_details.",
    )
    cmv_criminal_conviction_details: str | None = Field(
        default=None, description="Details of the CMV criminal conviction."
    )
    has_law_violation_conviction: bool | None = Field(
        default=None,
        description="True if the applicant was convicted of any law violation (other than parking) in the period asked; details in law_violation_conviction_details.",
    )
    law_violation_conviction_details: str | None = Field(
        default=None, description="Details of the law-violation conviction."
    )
    has_dot_violations: bool | None = Field(
        default=None,
        description="True if the applicant has DOT violations on record; details in dot_violations_details.",
    )
    dot_violations_details: str | None = Field(
        default=None, description="Details of the DOT violations."
    )
    has_drug_alcohol_program: bool | None = Field(
        default=None,
        description="True if the applicant was ever in a DOT drug and alcohol rehabilitation program; details below.",
    )
    drug_alcohol_program_details: str | None = Field(
        default=None, description="Details of the drug and alcohol program."
    )
    drug_alcohol_program_date: date | None = Field(
        default=None,
        description="When the drug and alcohol program took place. ISO date (YYYY-MM-DD).",
    )

    # Military
    was_in_military: bool | None = Field(
        default=None,
        description="True if the applicant served in the military; then the military_* fields apply.",
    )
    military_country: str | None = Field(
        default=None, description="Country whose military the applicant served in."
    )
    military_branch: str | None = Field(
        default=None, description="Branch of service, e.g. Army, Navy."
    )
    military_start_date: date | None = Field(
        default=None, description="Start of military service. ISO date (YYYY-MM-DD)."
    )
    military_end_date: date | None = Field(
        default=None, description="End of military service. ISO date (YYYY-MM-DD)."
    )
    military_rank: str | None = Field(default=None, description="Rank at discharge.")
    military_mos: str | None = Field(
        default=None, description="Military occupational specialty (MOS) or job code."
    )
    can_obtain_dd214: bool | None = Field(
        default=None,
        description="True if the applicant can provide a DD-214 discharge document.",
    )
    dd214_discharge_type: str | None = Field(
        default=None, description="Type of discharge on the DD-214."
    )
    dd214_discharge_date: date | None = Field(
        default=None, description="Discharge date on the DD-214. ISO date (YYYY-MM-DD)."
    )
    is_honorable_discharge: bool | None = Field(
        default=None, description="True if the discharge was honorable."
    )

    # Education
    highest_education: str | None = Field(
        default=None,
        description="Highest level of education completed, e.g. 'High school diploma', 'Bachelor's'.",
    )
    attended_other_school: bool | None = Field(
        default=None,
        description="True if the applicant attended a school other than a driving school; then the school_* fields apply.",
    )
    school_name: str | None = Field(default=None, description="Name of the school.")
    school_start_date: date | None = Field(
        default=None,
        description="When the applicant started at the school. ISO date (YYYY-MM-DD).",
    )
    school_end_date: date | None = Field(
        default=None,
        description="When the applicant left the school. ISO date (YYYY-MM-DD).",
    )
    school_city: str | None = Field(default=None, description="City of the school.")
    school_state: str | None = Field(default=None, description="State of the school.")
    school_country: str | None = Field(
        default=None, description="Country of the school."
    )
    school_phone: str | None = Field(
        default=None, description="Phone number of the school."
    )
    school_major: str | None = Field(default=None, description="Field of study.")
    graduation_date: date | None = Field(
        default=None, description="Graduation date. ISO date (YYYY-MM-DD)."
    )

    # Driving School
    attended_driving_school: bool | None = Field(
        default=None,
        description="True if the applicant attended a truck-driving school; then the driving_school_* fields apply.",
    )
    driving_school_name: str | None = Field(
        default=None, description="Name of the driving school."
    )
    driving_school_address: str | None = Field(
        default=None, description="Street address of the driving school."
    )
    driving_school_start_date: date | None = Field(
        default=None,
        description="When the applicant started at the driving school. ISO date (YYYY-MM-DD).",
    )
    driving_school_end_date: date | None = Field(
        default=None,
        description="When the applicant finished at the driving school. ISO date (YYYY-MM-DD).",
    )
    driving_school_city: str | None = Field(
        default=None, description="City of the driving school."
    )
    driving_school_state: str | None = Field(
        default=None, description="State of the driving school."
    )
    driving_school_country: str | None = Field(
        default=None, description="Country of the driving school."
    )
    driving_school_phone: str | None = Field(
        default=None, description="Phone number of the driving school."
    )
    driving_school_gpa: str | None = Field(
        default=None, description="Grade or GPA at the driving school, as stated."
    )
    driving_school_hours: int | None = Field(
        default=None, description="Total training hours completed, a whole number."
    )
    driving_school_skills: str | None = Field(
        default=None,
        description="Skills or equipment the applicant trained on, free text.",
    )
    driving_school_instructor: str | None = Field(
        default=None, description="Name of the instructor."
    )
    driving_school_certificate_number: str | None = Field(
        default=None, description="Certificate number issued by the driving school."
    )
    driving_school_graduated: bool | None = Field(
        default=None, description="True if the applicant graduated."
    )
    driving_school_expected_graduation: date | None = Field(
        default=None,
        description="Expected graduation date if still enrolled. ISO date (YYYY-MM-DD).",
    )
    driving_school_subject_to_fmcsr: bool | None = Field(
        default=None,
        description="True if the applicant was subject to the FMCSRs while at the school.",
    )
    driving_school_safety_sensitive: bool | None = Field(
        default=None,
        description="True if the applicant performed safety-sensitive functions while at the school.",
    )

    # Previous Orientation
    had_previous_orientation: bool | None = Field(
        default=None,
        description="True if the applicant attended an orientation with this carrier before.",
    )
    previous_orientation_date: date | None = Field(
        default=None,
        description="When the previous orientation was. ISO date (YYYY-MM-DD).",
    )
    previous_orientation_location: str | None = Field(
        default=None, description="Where the previous orientation was held."
    )
    previous_orientation_not_hired_reason: str | None = Field(
        default=None,
        description="Why the applicant was not hired after that orientation.",
    )

    # Legal
    has_felony: bool | None = Field(
        default=None,
        description="True if the applicant has a felony conviction; explain in felony_explanation.",
    )
    felony_explanation: str | None = Field(
        default=None, description="Explanation of the felony conviction."
    )
    has_misdemeanor: bool | None = Field(
        default=None,
        description="True if the applicant has a misdemeanor conviction; explain in misdemeanor_explanation.",
    )
    misdemeanor_explanation: str | None = Field(
        default=None, description="Explanation of the misdemeanor conviction."
    )
    failed_drug_test: bool | None = Field(
        default=None,
        description="True if the applicant ever failed or refused a DOT drug or alcohol test.",
    )
    moving_violations_count: int | None = Field(
        default=None,
        description="Number of moving violations in the period asked, a whole number.",
    )
    preventable_accidents_count: int | None = Field(
        default=None,
        description="Number of preventable accidents in the period asked, a whole number.",
    )
    reckless_driving_conviction: bool | None = Field(
        default=None,
        description="True if the applicant was convicted of reckless driving.",
    )
    conviction_year: int | None = Field(
        default=None, description="Year of the most recent conviction, four digits."
    )
    has_prior_fmcsr_conviction: bool | None = Field(
        default=None,
        description="True if the applicant has a prior FMCSR violation conviction.",
    )
    most_recent_conviction_date: date | None = Field(
        default=None,
        description="Date of the most recent conviction. ISO date (YYYY-MM-DD).",
    )

    # Consents
    promotional_communications_consent: bool | None = None
    fcra_consent: bool | None = None
    psp_consent: bool | None = None
    drug_alcohol_consent: bool | None = None
    electronic_signature_consent: bool | None = None
    clearinghouse_consent: bool | None = None
    mvr_release_consent: bool | None = None
    license_compliance_consent: bool | None = None
    other_compensated_work_consent: bool | None = None
    investigation_release_consent: bool | None = None
    drug_alcohol_policy_receipt: bool | None = None
    sms_consent: bool | None = None


class ApplicationScanResult(BaseModel):
    """Result of scanning a CDL or Medical Card on the public application.

    ``fields`` maps DriverApplication field names to suggested values for the
    applicant to review before saving — it is NOT persisted to the application.
    """

    document_id: int
    document_type: str
    confidence_score: float
    quality_issues: list[str] = Field(default_factory=list)
    fields: dict[str, Any] = Field(default_factory=dict)
