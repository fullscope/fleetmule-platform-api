"""Candidate schemas — domain schemas re-exported from core."""

from datetime import datetime
from typing import Literal

from fleetmule_core.schemas.candidate import (  # noqa: F401
    CandidateActivityRead,
    CdlReviewUpdate,
    ClearinghouseQueryRequest,
    ClearinghouseTaskStatusResponse,
    DrugTestResultRequest,
    DrugTestScheduleRequest,
    HiringFlagCreate,
    HiringFlagRead,
    InsuranceNotificationResponseRequest,
    MarkStepCompleteRequest,
    OrientationResultRequest,
    OrientationScheduleRequest,
    RoadTestResultRequest,
    RoadTestScheduleRequest,
    SendApplicationRequest,
    SendConsentsRequest,
    SendInsuranceNotificationRequest,
    SendSmsRequest,
    StageUpdate,
    VerificationResult,
)
from sqlmodel import Field, SQLModel

from src.schemas.application_question import (
    CandidateQuestionAnswerRead,
    CandidateReferralRead,
)
from src.schemas.driver import DriverRead
from src.schemas.resource_tag import TagRead


class MedStopLoginTestResponse(SQLModel):
    """Result of probing MedStop employer-portal login for a carrier."""

    success: bool
    message: str
    category: str | None = None
    credential_source: str | None = None
    expires_at: str | None = None
    mid: str | None = None


class MedStopApplicantMatchItem(SQLModel):
    """A MedStop applicant search hit returned for UI display."""

    id: str
    employee: str
    license: str | None = None
    city: str | None = None
    state: str | None = None
    status: str | None = None


class MedStopFindApplicantResponse(SQLModel):
    """Result of Phase-2 MedStop applicant search + resolve."""

    status: Literal[
        "found",
        "not_found",
        "ambiguous",
        "login_failed",
        "missing_credentials",
        "validation_error",
        "error",
    ]
    message: str
    category: str | None = None
    credential_source: str | None = None
    applicant_id: str | None = None
    employee: str | None = None
    license: str | None = None
    matches: list[MedStopApplicantMatchItem] = []
    # On ``found``: the CDL matched but MedStop's name differs from the candidate's.
    name_mismatch: bool = False
    candidate_name: str | None = None


class MedStopRegistrationFieldGap(SQLModel):
    key: str
    label: str
    missing_on: Literal["driver", "application", "both"]


class MedStopRegistrationPrefillResponse(SQLModel):
    """FleetMule → MedStop registration form defaults (Phase 3)."""

    lname: str = ""
    fname: str = ""
    mname: str = ""
    birthdate: str | None = None
    gender: Literal["MALE", "FEMALE"] = "MALE"
    # Always "": the full SSN stays server-side. Registering with a blank SSN
    # uses the one on file; ``ssn_last_four`` is what the form shows.
    ssn: str = ""
    ssn_last_four: str = ""
    address: str = ""
    address1: str = ""
    zip: str = ""
    city: str = ""
    state: str = ""
    country: str = "US"
    phone1: str = ""
    email: str = ""
    emergencycontact: str = ""
    license: str = ""
    licensestate: str = ""
    licenseclass: str = ""
    licenseexpiration: str | None = None
    medexpiration: str | None = None
    missing_required: list[str] = []
    field_gaps: list[MedStopRegistrationFieldGap] = []


AccuSourceDrugReason = Literal[
    "DVN",
    "FFD",
    "FWU",
    "OTR",
    "PDM",
    "PRE",
    "PRM",
    "PSA",
    "RND",
    "RSC",
    "RTD",
    "TRF",
]
AccuSourceDotAuthority = Literal[
    "HHS",
    "FAA",
    "FMCSA",
    "FRA",
    "FTA",
    "NRC",
    "PHMSA",
    "USCG",
]


class AccuSourceDrugPrefillResponse(SQLModel):
    """Fleetmule → AccuSource full-profile drug order form defaults."""

    first_name: str = ""
    middle_name: str = ""
    no_middle_flag: bool = True
    last_name: str = ""
    suffix: int | None = None
    dob: str | None = None
    ssn: str = ""
    no_ssn_flag: bool = False
    identification_country: str = "US"
    country_identification_number: str = ""
    gender: int = 3
    mothers_maiden_name: str = "Unknown"
    email: str = ""
    daytime_phone: str = ""
    evening_phone: str = ""
    street_address: str = ""
    city: str = ""
    state: str = ""
    zip_postal: str = ""
    country: str = "US"
    drug_zip: str = ""
    job_position: str = ""
    ecoc_email: str = ""
    drug_screen_reason: AccuSourceDrugReason = "PRE"
    dot: bool = False
    testing_authority: AccuSourceDotAuthority = "FMCSA"
    drug_screen_automatic_scheduling: bool = True
    drug_screen_applicant_scheduling: bool = False
    missing_required: list[str] = []


class AccuSourceDrugOrderBody(SQLModel):
    """Optional full-profile overrides for AccuSource drug order."""

    first_name: str | None = None
    middle_name: str | None = None
    no_middle_flag: bool | None = None
    last_name: str | None = None
    suffix: int | None = None
    dob: str | None = None  # YYYY-MM-DD
    ssn: str | None = None
    no_ssn_flag: bool | None = None
    identification_country: str | None = None
    country_identification_number: str | None = None
    gender: int | None = None
    mothers_maiden_name: str | None = None
    email: str | None = None
    daytime_phone: str | None = None
    evening_phone: str | None = None
    street_address: str | None = None
    city: str | None = None
    state: str | None = None
    zip_postal: str | None = None
    drug_zip: str | None = None
    job_position: str | None = None
    ecoc_email: str | None = None
    drug_screen_reason: AccuSourceDrugReason | None = None
    dot: bool | None = None
    testing_authority: AccuSourceDotAuthority | None = None
    drug_screen_automatic_scheduling: bool | None = None
    drug_screen_applicant_scheduling: bool | None = None
    save_to_fleetmule: bool = False


class AccuSourceDrugOrderResponse(SQLModel):
    """Order response including AccuSource create-profile request/response.

    ``accusource_request`` / ``accusource_response`` are redacted (SSN masked).
    They are also persisted on ``candidate.drug_test_notes``.
    Catalog fields are resolved from AccuSource company APIs for this order.
    """

    candidate: DriverRead
    accusource_request: dict = Field(default_factory=dict)
    accusource_response: dict | None = None
    mvr_service_id: int | None = None
    drug_service_id: int | None = None
    accounting_code: str | None = None
    accounting_code_id: int | None = None


class QuestDrugPrefillResponse(SQLModel):
    """Fleetmule → Quest ESP admin order form defaults."""

    first_name: str = ""
    middle_name: str = ""
    last_name: str = ""
    dob: str | None = None
    primary_id: str = ""
    phone: str = ""
    email: str = ""
    is_dot: bool = True
    testing_authority: str = "FMCSA"
    reason_for_test: str = "Pre-Employment"
    unit_codes: list[str] = Field(default_factory=list)
    collection_site_id: str = ""
    postal_code: str = ""
    end_datetime: str | None = None
    end_datetime_timezone_id: str = "1"
    lab_account: str = ""
    csl: str = ""
    expiration_hours: int = 48


class QuestDrugOrderBody(SQLModel):
    """Optional overrides for Quest ESP CreateOrder."""

    first_name: str | None = None
    middle_name: str | None = None
    last_name: str | None = None
    dob: str | None = None  # YYYY-MM-DD
    primary_id: str | None = None
    phone: str | None = None
    email: str | None = None
    is_dot: bool | None = None
    testing_authority: str | None = None  # ESP §4.47 when DOT
    unit_codes: list[str] | None = None
    collection_site_id: str | None = None
    end_datetime: str | None = None  # wall-clock ISO without TZ (YYYY-MM-DDTHH:MM)
    end_datetime_timezone_id: str | None = None  # Quest §4.17 (1–8)
    observation: str | None = None
    email_authorization_addresses: list[str] | None = None
    save_to_fleetmule: bool = False


class QuestDrugOrderResponse(SQLModel):
    candidate: DriverRead
    quest_order_id: str | None = None
    reference_test_id: str | None = None


class I3ScreenDrugPrefillResponse(SQLModel):
    """Fleetmule → i3screen admin order form defaults."""

    first_name: str = ""
    last_name: str = ""
    dob: str | None = None
    license_state: str = ""
    license_number: str = ""
    phone: str = ""
    email: str = ""
    address: str = ""
    city: str = ""
    region: str = ""
    postal_code: str = ""
    org_id: str = ""
    location_code: str = ""
    package_code: str = ""
    order_reason: str = "PRE-EMPLOYMENT"
    dot_agency: str = "FMCSA"
    expiration_date_time: str | None = None
    report_message: str = ""
    lab_location_code: str = ""
    observed_collection: bool = False
    scheduling_mode: str = "participant"
    credentials_configured: bool = False
    environment: str = "dev"
    api_base_url: str = ""
    missing_required: list[str] = Field(default_factory=list)


class I3ScreenDrugOrderBody(SQLModel):
    """i3screen Create Order form payload. Backend normalizes to the API spec."""

    org_id: str | None = None
    location_code: str | None = None
    package_code: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    license_state: str | None = None
    license_number: str | None = None
    dob: str | None = None  # YYYY-MM-DD
    phone: str | None = None
    email: str | None = None
    address: str | None = None
    city: str | None = None
    region: str | None = None
    postal_code: str | None = None
    order_reason: str | None = None
    expiration_date_time: str | None = None  # YYYY-MM-DD HH:MM[:SS] or ISO
    dot_agency: str | None = None
    report_message: str | None = None
    lab_location_code: str | None = None
    observed_collection: bool | None = None
    scheduling_mode: str | None = None  # participant | client_api
    save_to_fleetmule: bool = False


class I3ScreenDrugOrderResponse(SQLModel):
    candidate: DriverRead
    case_number: str | None = None
    cases: list[str] = Field(default_factory=list)
    scheduling_url: str | None = None
    expiration: str | None = None
    order_reference_number: str | None = None


class I3ScreenSiteSearchBody(SQLModel):
    """Collection-site search filters.

    A blank ZIP falls back to the candidate, then the carrier. An explicit
    ZIP is ZIP-only unless street/city/state are also sent — omitted address
    fields are not filled from the candidate.
    """

    postal_code: str | None = None
    search_radius: int | None = None  # snapped to 5/10/15/20/25/30/40/50/100
    address: str | None = None
    municipality: str | None = None
    province: str | None = None  # two-letter state code
    show_price: bool = True


class I3ScreenSiteHoursItem(SQLModel):
    """One day of operating hours. ``open_24_hours`` supersedes open/close."""

    day: str
    opens: str | None = None
    closes: str | None = None
    closed_for_lunch: bool = False
    open_24_hours: bool = False


class I3ScreenSiteItem(SQLModel):
    """One collection-site/vendor pairing.

    ``collection_site_link_id`` is the identity used to schedule — a single
    physical site appears once per lab it works with.
    """

    collection_site_link_id: str
    collection_site_id: str | None = None
    name: str | None = None
    address: str | None = None
    address2: str | None = None
    city: str | None = None
    state: str | None = None
    postal_code: str | None = None
    phone: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    distance_miles: float | None = None
    resulting_vendor_name: str | None = None
    collection_type_name: str | None = None
    is_electronic_ordering: bool | None = None
    dot_collection: bool | None = None
    contract_price: str | None = None
    hours: list[I3ScreenSiteHoursItem] = Field(default_factory=list)


class I3ScreenSiteListResponse(SQLModel):
    """Site search outcome.

    ``success`` false with a ``message`` is a normal, actionable result (case
    expired / already scheduled / not schedulable), not a transport error.
    """

    success: bool = True
    message: str | None = None
    reason: str | None = None
    case_number: str | None = None
    search_radius: int | None = None
    sites: list[I3ScreenSiteItem] = Field(default_factory=list)


class I3ScreenScheduleBody(SQLModel):
    """Booking request. Site fields are the picked row, stored for display."""

    collection_site_link_id: str
    site: I3ScreenSiteItem | None = None


class I3ScreenScheduleResponse(SQLModel):
    candidate: DriverRead
    case_number: str | None = None
    collection_site_link_id: str | None = None


class QuestUiUrlResponse(SQLModel):
    """Short-lived Quest DisplayURL from GetOrderDetails (open immediately)."""

    display_url: str
    quest_order_id: str | None = None
    reference_test_id: str | None = None


class QuestCollectionSiteItem(SQLModel):
    site_code: str
    name: str | None = None
    address1: str | None = None
    city: str | None = None
    state: str | None = None
    postal_code: str | None = None
    phone: str | None = None
    nida_collections: bool = False
    sap_collections: bool = False
    open_to_public: bool = True
    is_active: bool = True
    collection_site_type_id: str | None = None


class QuestCollectionSiteListResponse(SQLModel):
    sites: list[QuestCollectionSiteItem] = Field(default_factory=list)


class AccuSourceMvrOrderResponse(SQLModel):
    """AccuSource MVR order response (mirrors drug order shape).

    ``accusource_request`` / ``accusource_response`` are the MVR create-profile
    payloads (SSN redacted on request when persisted via hiring extras).
    Catalog fields are resolved from AccuSource company APIs for this order.
    """

    candidate: DriverRead
    accusource_request: dict = Field(default_factory=dict)
    accusource_response: dict | None = None
    mvr_service_id: int | None = None
    drug_service_id: int | None = None
    accounting_code: str | None = None
    accounting_code_id: int | None = None


class AccuSourceMvrPrefillResponse(SQLModel):
    """Fleetmule → AccuSource MVR order form defaults."""

    first_name: str = ""
    middle_name: str = ""
    no_middle_flag: bool = True
    last_name: str = ""
    suffix: int | None = None
    dob: str | None = None
    ssn: str = ""
    no_ssn_flag: bool = False
    identification_country: str = "US"
    country_identification_number: str = ""
    gender: int = 3
    mothers_maiden_name: str = ""
    email: str = ""
    daytime_phone: str = ""
    evening_phone: str = ""
    street_address: str = ""
    city: str = ""
    state: str = ""
    zip_postal: str = ""
    country: str = "US"
    license_number: str = ""
    license_state: str = ""
    missing_required: list[str] = []


class AccuSourceMvrOrderBody(SQLModel):
    """Optional full-profile overrides for AccuSource MVR order."""

    first_name: str | None = None
    middle_name: str | None = None
    no_middle_flag: bool | None = None
    last_name: str | None = None
    suffix: int | None = None
    dob: str | None = None  # YYYY-MM-DD
    ssn: str | None = None
    no_ssn_flag: bool | None = None
    identification_country: str | None = None
    country_identification_number: str | None = None
    gender: int | None = None
    mothers_maiden_name: str | None = None
    email: str | None = None
    daytime_phone: str | None = None
    evening_phone: str | None = None
    street_address: str | None = None
    city: str | None = None
    state: str | None = None
    zip_postal: str | None = None
    license_number: str | None = None
    license_state: str | None = None
    save_to_fleetmule: bool = False


class MedStopZipLookupRequest(SQLModel):
    zip: str = Field(min_length=1, max_length=20)
    country: str = Field(default="US", max_length=2)


class MedStopZipLookupResponse(SQLModel):
    success: bool
    message: str
    category: str | None = None
    zip: str | None = None
    city: str | None = None
    state: str | None = None
    country: str | None = None
    latitude: str | None = None
    longitude: str | None = None


class MedStopRegisterApplicantRequest(SQLModel):
    """UI-confirmed payload for MedStop New Applicant wizard."""

    lname: str
    fname: str
    birthdate: str  # YYYY-MM-DD
    gender: Literal["MALE", "FEMALE"] = "MALE"
    address: str
    zip: str
    city: str
    state: str
    phone1: str
    license: str
    licensestate: str
    licenseclass: str
    licenseexpiration: str  # YYYY-MM-DD
    mname: str = ""
    ssn: str = ""
    address1: str = ""
    country: str = "US"
    email: str = ""
    emergencycontact: str = ""
    medexpiration: str | None = None
    zip_validated: bool = False
    save_to_fleetmule: bool = False


class MedStopRegisterApplicantResponse(SQLModel):
    success: bool
    message: str
    category: str | None = None
    credential_source: str | None = None
    applicant_id: str | None = None
    employee_id: str | None = None
    employee: str | None = None


class MedStopSchedulePrefillRequest(SQLModel):
    applicant_id: str
    employee: str | None = None


class MedStopSchedulePrefillResponse(SQLModel):
    applicant_id: str
    employee_display: str = ""
    phone: str = ""
    email: str = ""
    default_zip: str = ""
    sendsms: Literal["Y", "N"] = "Y"
    sendemail: Literal["Y", "N"] = "Y"
    missing_required: list[str] = []
    field_gaps: list[MedStopRegistrationFieldGap] = []


class MedStopLocationSearchRequest(SQLModel):
    applicant_id: str
    zip: str = Field(min_length=1, max_length=20)
    request_date: str | None = None  # YYYY-MM-DD optional


class MedStopLocationItem(SQLModel):
    id: str
    name: str
    text: str = ""
    address: str = ""
    city: str = ""
    state: str = ""
    zip: str = ""
    pref: str = ""
    rating: str = ""
    requests: int = 0


class MedStopLocationSearchResponse(SQLModel):
    success: bool
    message: str
    category: str | None = None
    formatted_address: str | None = None
    lat: float | None = None
    lng: float | None = None
    locations: list[MedStopLocationItem] = []


class MedStopLocationHoursRow(SQLModel):
    daynum: int = 0
    day: str = ""
    hours: str = ""


class MedStopLocationDetailResponse(SQLModel):
    success: bool
    message: str
    category: str | None = None
    id: str | None = None
    name: str | None = None
    address: str | None = None
    city: str | None = None
    state: str | None = None
    zip: str | None = None
    phone: str | None = None
    hours_html: str | None = None
    hours: list[MedStopLocationHoursRow] = []
    company: str | None = None
    timezone: str | None = None
    lat: str | None = None
    lng: str | None = None


class MedStopCreateTestRequestBody(SQLModel):
    applicant_id: str
    location_id: str
    request_date: str  # YYYY-MM-DD
    request_time: str  # e.g. 10:47 AM or 10:47
    search_zip: str
    loc: str = ""
    employee_display: str = ""
    sendsms: Literal["Y", "N"] = "Y"
    tosms: str = ""
    sendemail: Literal["Y", "N"] = "Y"
    toemail: str = ""
    save_to_fleetmule: bool = False
    use_payment_card: bool = False
    billing_address_id: str = ""
    location_state: str = ""
    location_zip: str = ""


class MedStopCreateTestRequestResponse(SQLModel):
    success: bool
    message: str
    category: str | None = None
    credential_source: str | None = None
    request_id: str | None = None
    reference_id: str | None = None
    location_name: str | None = None
    location_id: str | None = None
    request_date: str | None = None
    request_time: str | None = None
    drugpanel: str | None = None
    tamount: str | None = None
    payment_mode: str | None = None
    creditok: str | None = None
    creditamount: str | None = None
    creditrequest: str | None = None
    employer_id: str | None = None
    default_address_id: str | None = None
    has_payment_card: bool = False
    payment_card_label: str | None = None
    payment_card_last_four: str | None = None
    payment_card_holder: str | None = None
    provider: str | None = None
    lab_reference_id: str | None = None
    authorization_pdf_url: str | None = None


class MedStopBillingAddressItem(SQLModel):
    id: str
    label: str
    is_new: bool = False


class MedStopBillingAddressListResponse(SQLModel):
    success: bool
    message: str = ""
    category: str | None = None
    employer_id: str | None = None
    addresses: list[MedStopBillingAddressItem] = []


class MedStopCancelTestRequestBody(SQLModel):
    comment: str = ""


class MedStopCancelTestRequestResponse(SQLModel):
    success: bool
    message: str
    category: str | None = None
    credential_source: str | None = None
    request_id: str | None = None


MedStopTrackingStage = Literal[
    "scheduled", "collected", "at_lab", "mro_review", "final", "cancelled"
]


class MedStopTrackingStep(SQLModel):
    key: MedStopTrackingStage
    label: str
    state: Literal["done", "current", "upcoming"]
    at: datetime | None = None  # UTC; when the stage was reached


class MedStopTrackingEvent(SQLModel):
    at: datetime | None = None  # UTC
    source: Literal["request", "test"]
    status: str
    title: str
    detail: str = ""


class MedStopTrackingOutcome(SQLModel):
    """MRO-verified result; present only once MedStop has released it."""

    kind: Literal["negative", "positive", "cancelled", "other"]
    result: str
    reason: str = ""
    mro_remarks: str = ""
    reviewed_date: str | None = None
    mro: str = ""
    laboratory: str = ""
    specimen_id: str = ""


class MedStopTrackingResponse(SQLModel):
    """Where the candidate's MedStop test stands. Read-only.

    ``success=False`` means MedStop could not be read (``message`` says why),
    never that the order has no status.
    """

    success: bool
    message: str
    category: str | None = None
    checked_at: datetime | None = None
    request_id: str | None = None
    request_status: str | None = None
    stage: MedStopTrackingStage | None = None
    stage_label: str | None = None
    stage_detail: str = ""
    can_cancel: bool = False
    location: str = ""
    # Site-local wall clock, as MedStop shows it; not converted.
    appointment_date: str | None = None
    appointment_time: str | None = None
    test_id: str | None = None
    test_status: str | None = None
    collected_date: str | None = None
    collected_time: str | None = None
    outcome: MedStopTrackingOutcome | None = None
    steps: list[MedStopTrackingStep] = []
    timeline: list[MedStopTrackingEvent] = []


AccuSourceTrackingStage = Literal[
    "ordered",
    "registered",
    "collected",
    "at_lab",
    "mro_review",
    "report_ready",
    "cancelled",
]


class AccuSourceTrackingStep(SQLModel):
    key: AccuSourceTrackingStage
    label: str
    state: Literal["done", "current", "upcoming"]
    at: datetime | None = None  # UTC; when the stage was reached


class AccuSourceTrackingEvent(SQLModel):
    at: datetime | None = None  # UTC
    # order: an order status · vendor: the drug vendor's own event ·
    # service / report / outcome: AccuSource finishing the drug screen.
    source: str
    status: str = ""
    title: str
    detail: str = ""


class AccuSourceTrackingResponse(SQLModel):
    """Where the candidate's AccuSource drug test stands.

    Built from what AccuSource has told us (webhooks, the hourly poll, a
    refresh). ``success=False`` means the candidate has no AccuSource drug
    order. ``refreshed`` / ``message`` report a refresh: False with a message
    when AccuSource could not be read, in which case the rest is the state as
    last known.
    """

    success: bool
    message: str = ""
    refreshed: bool | None = None
    profile_id: str | None = None
    stage: AccuSourceTrackingStage | None = None
    stage_label: str | None = None
    stage_detail: str = ""
    # The latest order status AccuSource reported: in_progress, on_hold, …
    order_state: str | None = None
    order_status: str | None = None
    outcome: Literal["completed", "cancelled"] | None = None
    checked_at: datetime | None = None
    updated_at: datetime | None = None
    lab: str = ""
    registration_id: str = ""
    steps: list[AccuSourceTrackingStep] = []
    timeline: list[AccuSourceTrackingEvent] = []


class WithdrawRequest(SQLModel):
    """Request body for withdraw-application and withdraw-consents endpoints."""

    reason: str | None = Field(default=None, max_length=500)


class RejectApplicationRequest(SQLModel):
    """Request body for reject-application endpoint."""

    reason: str | None = Field(default=None, max_length=500)


class CandidateTransferRequest(SQLModel):
    """Request body for the cross-carrier transfer endpoint."""

    target_carrier_id: int


class SendApplicationResponse(SQLModel):
    candidate: DriverRead
    warnings: list[str] = []


class SendConsentsResponse(SQLModel):
    candidate: DriverRead
    warnings: list[str] = []


class DatatruckHireResult(SQLModel):
    """Outcome of pushing a newly hired driver to Datatruck."""

    attempted: bool = False
    created: bool = False
    datatruck_id: int | None = None
    error: str | None = None


class AdvanceResult(SQLModel):
    """Response for the candidate advance endpoint.

    ``driver`` is the updated candidate/driver record; ``datatruck`` carries
    the Datatruck push outcome when creation was requested (else ``None``).
    """

    driver: DriverRead
    datatruck: DatatruckHireResult | None = None


class InsuranceResponseRead(SQLModel):
    """An insurance agent's captured email reply to a new-hire notice."""

    id: int
    insurance_notification_id: int
    from_email: str | None = None
    from_name: str | None = None
    subject: str | None = None
    body_text: str | None = None
    received_at: datetime
    task_id: int | None = None
    task_status: str | None = None  # "todo" | "in_progress" | "done" | "removed"
    # "Molly AI" analysis of the reply.
    ai_verdict: str | None = None  # "confirmed" | "declined" | "unclear"
    ai_recommend_record: bool | None = None
    ai_summary: str | None = None
    created_at: datetime


class InsuranceNotificationRead(SQLModel):
    """One new-hire insurance notice sent to one insurance contact."""

    id: int
    driver_id: int
    insurance_contact_id: int | None = None
    contact_email: str | None = None
    contact_name: str | None = None
    method: str  # "manual" | "auto"
    trigger_step: str | None = None
    triggered_by_user_id: int | None = None
    send_count: int
    sent_at: datetime
    success: bool
    error_message: str | None = None
    created_at: datetime
    responses: list[InsuranceResponseRead] = []


class CandidateDetailRead(DriverRead):
    activities: list[CandidateActivityRead] = []
    # Per-email insurance notification history (manual + auto sends) with the
    # insurance agents' captured replies. Newest first.
    insurance_notifications: list[InsuranceNotificationRead] = []
    # The carrier's own extra application questions, with what this candidate
    # answered. Empty when the carrier asks none, or when the candidate came
    # from somewhere other than the driver portal (answers are keyed to a
    # portable driver account, which only a portal applicant has).
    question_answers: list[CandidateQuestionAnswerRead] = []
    # Where they came from — the apply link's UTM tags and the referring
    # driver, resolved to a name. Null when nothing was captured.
    referral: CandidateReferralRead | None = None
    # Whether an SSN is on file — never the number, which is write-only
    # (``ssn`` on the update). The edit form shows this in its place.
    ssn_on_file: bool = False
    #: The candidate's tags, alphabetical by key. Null where the route did not
    #: look them up, so it never reads as "no tags".
    tags: list[TagRead] | None = None


class CdlDocumentItem(SQLModel):
    """Single CDL document file with presigned URL."""

    document_type: str
    file_id: int
    url: str
    filename: str
    mime_type: str


class ScreeningReviewResponse(SQLModel):
    """AI screening review result."""

    summary: str
    decision: Literal["pass", "flag_for_review"]
    key_findings: list[str]
    risk_factors: list[str]


class AiReviewAcceptedResponse(SQLModel):
    """Response when an async AI review is queued."""

    status: str
    message: str
