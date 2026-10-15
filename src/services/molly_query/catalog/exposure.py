"""The exposure rules for Molly Query (MQ-01).

Molly acts as the user, so a column is visible exactly when the app already
shows it to that user through RBAC. The rules, in the order they apply:

* A table is queryable only if it has an :class:`EntityDef` below. Every other
  table is in :data:`EXCLUDED_TABLES` with a reason, so nothing is dropped
  silently (a test compares the metadata against both).
* ``ALLOWED``: the column is a field of one of the entity's read schemas
  (``EntityDef.schemas``: the Read models the GET endpoints return, the detail
  model where list and detail differ). Derived mechanically by the builder.
* ``REQUIRES:<perm>``: the column is returned by the app only under another
  carrier permission today (``EntityDef.requires_from``: a read schema served
  behind that permission). Same key the app checks.
* ``NEVER``: everything else. That is every column no read schema returns
  (including every column a model gains later), plus what the app never
  returns to anyone: password hashes, portal credentials
  (``fleetmule_core.constants.credential_secrets``), TOTP/MFA, tokens and API
  keys, raw storage keys and signed URLs, raw extracted/OCR/JSON blobs and
  internal job state. SSN and date of birth are NEVER here too: they are not
  returned in bulk queries and stay readable one record at a time through the
  existing tools.

Permission keys are carrier-tier keys from ``fleetmule_core.rbac.seed``.
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from sqlalchemy.sql import ColumnElement, FromClause

from src.services.molly_query.types import TenantScope

# --------------------------------------------------------------------------
# Name patterns that are NEVER readable, with the reason shown in the review.
# --------------------------------------------------------------------------

NEVER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), reason)
    for pattern, reason in (
        (
            r"(^|_)(ssn|tin)(_|$)",
            "SSN: not returned in bulk queries (single record only)",
        ),
        (
            r"(^|_)(dob|birth\w*)(_|$)|date_of_birth",
            "date of birth: not returned in bulk queries (single record only)",
        ),
        (r"password|passwd", "password material"),
        (r"secret", "secret"),
        (r"token", "token / credential"),
        (r"totp|(^|_)mfa(_|$)|backup_codes", "MFA / TOTP"),
        (r"api_?key", "API key"),
        (r"_urls?$|^url$", "signed or report URL"),
        (r"s3_key|(^|_)s3(_|$)", "storage key"),
        (r"extracted|(^|_)ocr(_|$)", "raw document extraction / OCR"),
        (r"(^|_)raw(_|$)|payload", "raw provider payload"),
        (r"ip_address|(^|_)ip(_|$)|ip_prefix", "IP address"),
        (r"signature", "signature data"),
        (r"card_number|cvv|card_expiry|account_number|routing", "payment data"),
        (r"encrypted", "encrypted secret"),
        (
            r"celery|task_id$|^error(_message)?$|failure_summary|last_error|parse_error",
            "internal job state",
        ),
    )
)


def never_reason(column_name: str) -> str | None:
    """Why ``column_name`` is NEVER by name alone, or None."""
    if column_name in _login_secret_fields():
        return "portal credential secret"
    for pattern, reason in NEVER_PATTERNS:
        if pattern.search(column_name):
            return reason
    return None


def _login_secret_fields() -> frozenset[str]:
    from fleetmule_core.constants.credential_secrets import ALL_LOGIN_SECRET_FIELDS

    return frozenset(ALL_LOGIN_SECRET_FIELDS)


# --------------------------------------------------------------------------
# Rows every query excludes (soft-deleted, archived, merged duplicates).
# --------------------------------------------------------------------------

_EMPLOYED = ("active", "inactive", "terminated")
_HIRING = ("lead", "screening", "background_check", "offer", "onboarding")


def _bf_drivers(t: FromClause) -> ColumnElement[bool]:
    import sqlalchemy as sa

    return sa.and_(t.c.status.in_(_EMPLOYED), t.c.merged_into_driver_id.is_(None))


def _bf_candidates(t: FromClause) -> ColumnElement[bool]:
    import sqlalchemy as sa

    return sa.and_(t.c.status.in_(_HIRING), t.c.merged_into_driver_id.is_(None))


def _bf_archived_at(t: FromClause) -> ColumnElement[bool]:
    return t.c.archived_at.is_(None)


def _bf_carriers(t: FromClause) -> ColumnElement[bool]:
    return t.c.deleted_at.is_(None)


BASE_FILTERS: dict[str, Callable[[FromClause], ColumnElement[bool]]] = {
    "drivers": _bf_drivers,
    "candidates": _bf_candidates,
    "archived_at": _bf_archived_at,  # vehicles, esign agreements and packages
    "carriers": _bf_carriers,
}


# --------------------------------------------------------------------------
# Entities
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class EntityDef:
    """One queryable entity and where its exposure comes from."""

    table: str
    name: str
    permission: str
    description: str
    tenant: TenantScope
    #: ``module:Class`` read schemas whose fields are ALLOWED.
    schemas: tuple[str, ...]
    label: str | None = None
    prefer_label: str | None = None  # used instead of ``label`` when derived has it
    desc: Mapping[str, str] = field(default_factory=dict)
    base_filter: str | None = None
    select: tuple[str, ...] = ()
    #: (read schema, permission): its extra fields are REQUIRES:permission.
    requires_from: tuple[tuple[str, str], ...] = ()
    #: FK column -> (relation name, target entity) where the default parent is wrong.
    parents: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    #: How parents refer to this entity ("assignments"); default is ``name``.
    relation_name: str | None = None


T_CLIENT = TenantScope(column="client_id")
T_CARRIER = TenantScope(column="carrier_id")


def via(relation: str) -> TenantScope:
    return TenantScope(via=relation)


_CORE = "fleetmule_core.schemas."
_API = "src.schemas."
_CAND = _API + "candidate:CandidateDetailRead"
_DRV = _API + "driver:DriverDetailRead"
_CAND_PARENT = {"driver_id": ("candidate", "candidates")}

ENTITY_DEFS: tuple[EntityDef, ...] = (
    EntityDef(
        table="drivers",
        name="drivers",
        permission="drivers.view",
        description="Employed drivers (active, inactive, terminated); archived and merged records are left out.",
        tenant=T_CLIENT,
        schemas=(_DRV, _CORE + "driver:DriverRead"),
        requires_from=((_CAND, "hiring.view"),),
        label="last_name",
        prefer_label="full_name",
        base_filter="drivers",
        desc={
            "status": "Pipeline / employment status",
            "license_expiry": "CDL expiry date",
        },
        select=("id", "first_name", "last_name", "status", "driver_type"),
    ),
    EntityDef(
        table="drivers",
        name="candidates",
        permission="hiring.view",
        description="People in the hiring pipeline (lead to onboarding); archived and merged records are left out.",
        tenant=T_CLIENT,
        schemas=(_CAND,),
        requires_from=((_DRV, "drivers.view"),),
        label="last_name",
        prefer_label="full_name",
        base_filter="candidates",
        select=("id", "first_name", "last_name", "status", "application_status"),
    ),
    EntityDef(
        table="hiring_flags",
        name="hiring_flags",
        permission="hiring.view",
        description="Flags raised on candidates during hiring.",
        tenant=via("candidate"),
        schemas=(_CORE + "candidate:HiringFlagRead",),
        parents=_CAND_PARENT,
    ),
    EntityDef(
        table="candidate_activities",
        name="candidate_activities",
        permission="hiring.view",
        description="Timeline events of a candidate.",
        tenant=via("candidate"),
        schemas=(_CORE + "candidate:CandidateActivityRead",),
        parents=_CAND_PARENT,
    ),
    EntityDef(
        table="driver_applications",
        name="driver_applications",
        permission="hiring.view",
        description="Submitted driver applications.",
        tenant=via("candidate"),
        schemas=(_API + "driver_application:DriverApplicationRead",),
        parents=_CAND_PARENT,
    ),
    EntityDef(
        table="employment_history",
        name="employment_history",
        permission="hiring.view",
        description="Previous employers a candidate listed on the application.",
        tenant=via("driver_application"),
        schemas=(_API + "driver_application:EmploymentHistoryRead",),
    ),
    EntityDef(
        table="driving_experience",
        name="driving_experience",
        permission="hiring.view",
        description="Equipment types and miles a candidate reported on the application.",
        tenant=via("driver_application"),
        schemas=(_API + "driver_application:DrivingExperienceRead",),
    ),
    EntityDef(
        table="pev_requests",
        name="employment_verifications",
        permission="hiring.view",
        description="Previous-employer verification requests and their progress.",
        tenant=T_CLIENT,
        schemas=(_API + "pev:PevRequestDetailRead",),
        parents=_CAND_PARENT,
    ),
    EntityDef(
        table="driver_evaluation_resets",
        name="driver_evaluation_resets",
        permission="drivers.view",
        description="Points where a driver's safety evaluation was reset.",
        tenant=T_CLIENT,
        schemas=(_API + "safety_event:EvaluationResetRead",),
    ),
    EntityDef(
        table="insurance_notifications",
        name="insurance_notifications",
        permission="hiring.view",
        description="Notices sent to the insurer about a driver.",
        tenant=T_CLIENT,
        schemas=(_API + "candidate:InsuranceNotificationRead",),
    ),
    EntityDef(
        table="vehicles",
        name="vehicles",
        permission="fleet.view",
        description="Tractors and trailers; archived units are left out.",
        tenant=T_CLIENT,
        schemas=(_API + "vehicle:VehicleRead",),
        label="unit_number",
        base_filter="archived_at",
        desc={
            "type": "tractor or trailer",
            "inspection_expiry": "Annual inspection expiry date",
            "has_chains": "Winter chains on board",
            "linked_trailer_id": "Trailer paired with this tractor",
        },
        select=("id", "unit_number", "type", "status", "make", "model", "year"),
    ),
    EntityDef(
        table="vehicle_assignments",
        name="vehicle_assignments",
        permission="fleet.view",
        description="Which driver is assigned to which unit, current and past.",
        tenant=T_CLIENT,
        schemas=(_CORE + "vehicle:VehicleAssignmentRead",),
        relation_name="assignments",
    ),
    EntityDef(
        table="vehicle_equipment",
        name="vehicle_equipment",
        permission="fleet.view",
        description="ELD tablets and toll transponders on a unit.",
        tenant=T_CLIENT,
        schemas=(_API + "vehicle_equipment:VehicleEquipmentRead",),
        relation_name="equipment",
    ),
    EntityDef(
        table="vehicle_permits",
        name="vehicle_permits",
        permission="permits.view",
        description="State permits per unit with status and expiry.",
        tenant=T_CLIENT,
        schemas=(_API + "permit:VehiclePermitRead",),
        relation_name="permits",
    ),
    EntityDef(
        table="vehicle_irp_data",
        name="vehicle_irp_data",
        permission="permits.view",
        description="IRP registration facts read from a unit's cab card.",
        tenant=T_CLIENT,
        schemas=(_API + "permit:VehicleIrpDataRead",),
    ),
    EntityDef(
        table="work_orders",
        name="work_orders",
        permission="fleet.view",
        description="Maintenance work orders.",
        tenant=T_CLIENT,
        schemas=(_API + "fleet_maintenance:WorkOrderRead",),
        label="work_order_number",
    ),
    EntityDef(
        table="work_order_status_events",
        name="work_order_events",
        permission="fleet.view",
        description="Status changes of a work order.",
        tenant=via("work_order"),
        schemas=(_API + "fleet_maintenance:WorkOrderStatusEventRead",),
    ),
    EntityDef(
        table="maintenance_records",
        name="maintenance_records",
        permission="fleet.view",
        description="Completed services on a unit.",
        tenant=via("vehicle"),
        schemas=(_API + "fleet_maintenance:MaintenanceRecordRead",),
    ),
    EntityDef(
        table="maintenance_service_types",
        name="maintenance_service_types",
        permission="fleet.view",
        description="Kinds of service the carrier tracks.",
        tenant=T_CLIENT,
        schemas=(_API + "fleet_maintenance:ServiceTypeRead",),
        label="name",
    ),
    EntityDef(
        table="pm_schedules",
        name="pm_schedules",
        permission="fleet.view",
        description="Preventive-maintenance schedules per unit.",
        tenant=T_CLIENT,
        schemas=(_API + "fleet_maintenance:PMScheduleRead",),
        label="service_name",
    ),
    EntityDef(
        table="maintenance_alerts",
        name="maintenance_alerts",
        permission="fleet.view",
        description="Maintenance alerts (due, overdue) per unit.",
        tenant=T_CLIENT,
        schemas=(_API + "fleet_maintenance:MaintenanceAlertRead",),
        label="title",
    ),
    EntityDef(
        table="odometer_events",
        name="odometer_events",
        permission="fleet.view",
        description="Odometer readings per unit.",
        tenant=via("vehicle"),
        schemas=(_API + "fleet_maintenance:OdometerEventRead",),
    ),
    EntityDef(
        table="dvir_reports",
        name="dvir_reports",
        permission="fleet.view",
        description="Driver vehicle inspection reports.",
        tenant=T_CLIENT,
        schemas=(_API + "fleet_maintenance:DVIRReportRead",),
    ),
    EntityDef(
        table="dvir_defects",
        name="dvir_defects",
        permission="fleet.view",
        description="Defects found on inspection reports.",
        tenant=T_CLIENT,
        schemas=(_API + "fleet_maintenance:DVIRDefectRead",),
    ),
    EntityDef(
        table="dvir_items",
        name="dvir_items",
        permission="fleet.view",
        description="Checklist items of an inspection report.",
        tenant=via("dvir"),
        schemas=(_API + "fleet_maintenance:DVIRItemRead",),
    ),
    EntityDef(
        table="fmcsa_inspections",
        name="inspections",
        permission="compliance.view",
        description="Roadside inspections from FMCSA data.",
        tenant=T_CLIENT,
        schemas=(
            _API + "compliance:InspectionRead",
            _CORE + "dispute:FmcsaInspectionRead",
        ),
        label="report_number",
        desc={
            "oos_vehicle": "Vehicle placed out of service",
            "oos_driver": "Driver placed out of service",
        },
    ),
    EntityDef(
        table="fmcsa_violations",
        name="violations",
        permission="compliance.view",
        description="Violations found in a roadside inspection.",
        tenant=via("inspection"),
        schemas=(
            _API + "compliance:ViolationRead",
            _CORE + "dispute:FmcsaViolationRead",
        ),
        label="violation_code",
    ),
    EntityDef(
        table="fmcsa_crashes",
        name="crashes",
        permission="compliance.view",
        description="Crashes from FMCSA data.",
        tenant=T_CLIENT,
        schemas=(_API + "compliance:CrashRead",),
        label="report_number",
    ),
    EntityDef(
        table="fmcsa_insurance",
        name="carrier_insurance",
        permission="compliance.view",
        description="Insurance filings on record with FMCSA.",
        tenant=T_CLIENT,
        schemas=(_API + "compliance:InsuranceRecordRead",),
        label="insurance_carrier_name",
    ),
    EntityDef(
        table="alerts",
        name="alerts",
        permission="compliance.view",
        description="Compliance alerts (expiring documents, violations, authority).",
        tenant=T_CLIENT,
        schemas=(_API + "compliance:AlertRead",),
        label="title",
    ),
    EntityDef(
        table="safety_events",
        name="safety_events",
        permission="safety.view",
        description="Telematics safety events (harsh braking, speeding) per driver.",
        tenant=T_CLIENT,
        schemas=(_API + "safety_event:SafetyEventRead",),
    ),
    EntityDef(
        table="driver_safety_score_snapshots",
        name="driver_safety_scores",
        permission="safety.view",
        description="Telematics safety score snapshots per driver and period.",
        tenant=T_CLIENT,
        schemas=(_API + "safety_event:ScoreSnapshotRead",),
    ),
    EntityDef(
        table="incidents",
        name="incidents",
        permission="incidents.view",
        description="Accidents and incidents.",
        tenant=T_CLIENT,
        schemas=(_API + "incident:IncidentDetailRead",),
        label="incident_number",
    ),
    EntityDef(
        table="incident_claims",
        name="claims",
        permission="incidents.view",
        description="Insurance claims opened on incidents.",
        tenant=via("incident"),
        schemas=(_API + "incident:IncidentClaimRead",),
    ),
    EntityDef(
        table="claim_estimates",
        name="claim_estimates",
        permission="incidents.view",
        description="Cost estimates on a claim.",
        tenant=via("claim"),
        schemas=(_API + "incident:ClaimEstimateRead",),
    ),
    EntityDef(
        table="incident_vehicles",
        name="incident_vehicles",
        permission="incidents.view",
        description="Units involved in an incident.",
        tenant=via("incident"),
        schemas=(_API + "incident:IncidentVehicleRead",),
    ),
    EntityDef(
        table="disputes",
        name="disputes",
        permission="compliance.disputes.view",
        description="DataQs-style disputes on violations and inspections.",
        tenant=T_CLIENT,
        schemas=(_CORE + "dispute:DisputeDetailRead",),
    ),
    EntityDef(
        table="lawyers",
        name="lawyers",
        permission="compliance.lawyers.manage",
        description="Lawyers the carrier works with.",
        tenant=T_CLIENT,
        schemas=(_CORE + "dispute:LawyerRead",),
        label="name",
    ),
    EntityDef(
        table="insurance_contacts",
        name="insurance_contacts",
        permission="settings.view",
        description="The carrier's insurance agents and companies.",
        tenant=T_CLIENT,
        schemas=(_API + "insurance_contact:InsuranceContactRead",),
        label="company_name",
    ),
    EntityDef(
        table="entity_documents",
        name="documents",
        permission="documents.view",
        description="Documents on file for drivers, units, inspections and the carrier.",
        tenant=T_CLIENT,
        schemas=(_CORE + "document:EntityDocumentRead",),
        label="document_type",
        desc={
            "entity_type": "What the document belongs to: driver, vehicle, carrier or inspection",
            "entity_id": "Id of the driver, vehicle or inspection it belongs to",
            "expiry_date": "Expiry date of the document",
        },
        select=(
            "id",
            "document_type",
            "entity_type",
            "entity_id",
            "status",
            "expiry_date",
        ),
    ),
    EntityDef(
        table="entity_document_files",
        name="document_files",
        permission="documents.view",
        description="Stored files of a document.",
        tenant=via("document"),
        schemas=(_CORE + "document:EntityDocumentFileRead",),
    ),
    EntityDef(
        table="document_requests",
        name="document_requests",
        permission="documents.view",
        description="Requests sent to drivers to upload documents.",
        tenant=T_CLIENT,
        schemas=(_API + "document_request:DocumentRequestRead",),
    ),
    EntityDef(
        table="document_templates",
        name="document_templates",
        permission="templates.view",
        description="The carrier's own document templates.",
        tenant=T_CLIENT,
        schemas=(_API + "document_template:DocumentTemplateRead",),
        label="name",
    ),
    EntityDef(
        table="esign_templates",
        name="esign_templates",
        permission="esign.manage",
        description="The carrier's own e-signature templates.",
        tenant=T_CLIENT,
        schemas=(_API + "esign:EsignTemplateRead",),
        label="name",
    ),
    EntityDef(
        table="esign_agreements",
        name="esign_agreements",
        permission="esign.manage",
        description="E-signature agreements; archived ones are left out.",
        tenant=T_CLIENT,
        schemas=(_API + "esign:EsignAgreementRead",),
        label="name",
        base_filter="archived_at",
    ),
    EntityDef(
        table="esign_packages",
        name="esign_packages",
        permission="esign.manage",
        description="Bundles of e-signature agreements sent together; archived ones are left out.",
        tenant=T_CLIENT,
        schemas=(_API + "esign:EsignPackageRead",),
        label="name",
        base_filter="archived_at",
    ),
    EntityDef(
        table="esign_signers",
        name="esign_signers",
        permission="esign.manage",
        description="People who must sign an agreement, and whether they did.",
        tenant=via("agreement"),
        schemas=(_API + "esign:EsignSignerRead",),
        label="name",
        relation_name="signers",
    ),
    EntityDef(
        table="scheduled_tasks",
        name="automations",
        permission="automations.view",
        description="Scheduled automations and reminders.",
        tenant=T_CLIENT,
        schemas=(_API + "scheduled_task:ScheduledTaskRead",),
        label="name",
    ),
    EntityDef(
        table="scheduled_task_runs",
        name="automation_runs",
        permission="automations.view",
        description="Runs of automations.",
        tenant=T_CLIENT,
        schemas=(_API + "scheduled_task:ScheduledTaskRunRead",),
        parents={"scheduled_task_id": ("automation", "automations")},
        relation_name="runs",
    ),
    EntityDef(
        table="chains_outreach",
        name="chains_outreach",
        permission="fleet.view",
        description="Winter-chain questions sent to drivers and their reply status.",
        tenant=T_CLIENT,
        schemas=("src.api.v1.endpoints.chains_outreach:ChainsOutreachRow",),
    ),
    EntityDef(
        table="uc_conversations",
        name="conversations",
        permission="inboxes.manage",
        description="Inbox conversations.",
        tenant=T_CARRIER,
        schemas=(_API + "uc_conversation:ConversationRead",),
    ),
    EntityDef(
        table="uc_messages",
        name="messages",
        permission="inboxes.manage",
        description="Inbox messages.",
        tenant=T_CARRIER,
        schemas=(_API + "uc_message:MessageRead",),
    ),
    EntityDef(
        table="uc_inboxes",
        name="inboxes",
        permission="inboxes.manage",
        description="The carrier's inboxes (email, phone, Telegram).",
        tenant=T_CARRIER,
        schemas=(_API + "uc_inbox:InboxReadWithChannels",),
        label="name",
    ),
    EntityDef(
        table="uc_message_classifications",
        name="message_classifications",
        permission="autopilot.view",
        description="How inbox autopilot classified inbound messages (category and confidence).",
        tenant=T_CARRIER,
        schemas=(_API + "autopilot:MessageClassificationRead",),
    ),
    EntityDef(
        table="alert_acknowledgments",
        name="alert_acknowledgments",
        permission="compliance.view",
        description="Acknowledgments of compliance alerts.",
        tenant=T_CLIENT,
        schemas=(_API + "compliance:AlertAcknowledgmentRead",),
    ),
    EntityDef(
        table="claim_stakeholders",
        name="claim_stakeholders",
        permission="incidents.view",
        description="People and companies involved in a claim.",
        tenant=via("claim"),
        schemas=(_API + "incident:ClaimStakeholderRead",),
    ),
    EntityDef(
        table="claim_events",
        name="claim_events",
        permission="incidents.view",
        description="Timeline of a claim.",
        tenant=via("claim"),
        schemas=(_API + "incident:ClaimEventRead",),
    ),
    EntityDef(
        table="claim_event_attachments",
        name="claim_event_attachments",
        permission="incidents.view",
        description="Files attached to claim events.",
        tenant=via("event"),
        schemas=(_API + "incident:ClaimEventAttachmentRead",),
    ),
    EntityDef(
        table="incident_adjusters",
        name="incident_adjusters",
        permission="incidents.view",
        description="Adjusters on an incident.",
        tenant=via("incident"),
        schemas=(_API + "incident:IncidentAdjusterRead",),
    ),
    EntityDef(
        table="incident_notes",
        name="incident_notes",
        permission="incidents.view",
        description="Notes on an incident.",
        tenant=via("incident"),
        schemas=(_API + "incident:IncidentNoteRead",),
    ),
    EntityDef(
        table="incident_other_participants",
        name="incident_other_participants",
        permission="incidents.view",
        description="Other parties involved in an incident.",
        tenant=via("incident"),
        schemas=(_API + "incident:IncidentOtherParticipantRead",),
    ),
    EntityDef(
        table="incident_attachments",
        name="incident_attachments",
        permission="incidents.view",
        description="Files attached to an incident.",
        tenant=via("incident"),
        schemas=(_API + "incident:IncidentAttachmentRead",),
    ),
    EntityDef(
        table="dispute_events",
        name="dispute_events",
        permission="compliance.disputes.view",
        description="Timeline of a dispute.",
        tenant=via("dispute"),
        schemas=(_CORE + "dispute:DisputeEventRead",),
    ),
    EntityDef(
        table="dispute_documents",
        name="dispute_documents",
        permission="compliance.disputes.view",
        description="Files attached to a dispute.",
        tenant=via("dispute"),
        schemas=(_CORE + "dispute:DisputeDocumentRead",),
    ),
    EntityDef(
        table="pev_attempts",
        name="verification_attempts",
        permission="hiring.view",
        description="Attempts to reach a previous employer.",
        tenant=via("pev_request"),
        schemas=(_API + "pev:PevAttemptRead",),
    ),
    EntityDef(
        table="pev_responses",
        name="verification_responses",
        permission="hiring.view",
        description="Replies from previous employers.",
        tenant=via("pev_request"),
        schemas=(_API + "pev:PevResponseRead",),
    ),
    EntityDef(
        table="insurance_responses",
        name="insurance_responses",
        permission="hiring.view",
        description="Replies from the insurer to a driver notice.",
        tenant=via("insurance_notification"),
        schemas=(_API + "candidate:InsuranceResponseRead",),
    ),
    EntityDef(
        table="uc_contacts",
        name="contacts",
        permission="inboxes.manage",
        description="Inbox contacts.",
        tenant=T_CARRIER,
        schemas=(_API + "uc_contact:ContactRead",),
    ),
    EntityDef(
        table="fmcsa_carrier_profiles",
        name="fmcsa_profiles",
        permission="compliance.view",
        description="The carrier FMCSA registration profile.",
        tenant=T_CLIENT,
        schemas=(_API + "compliance:CarrierProfileRead",),
    ),
    EntityDef(
        table="accidents",
        name="application_accidents",
        permission="hiring.view",
        description="Accidents a candidate reported on the application.",
        tenant=via("driver_application"),
        schemas=(_API + "driver_application:AccidentRead",),
    ),
    EntityDef(
        table="violations",
        name="application_violations",
        permission="hiring.view",
        description="Violations a candidate reported on the application.",
        tenant=via("driver_application"),
        schemas=(_API + "driver_application:ViolationRead",),
    ),
    EntityDef(
        table="address_history",
        name="address_history",
        permission="hiring.view",
        description="Addresses a candidate listed on the application.",
        tenant=via("driver_application"),
        schemas=(_API + "driver_application:AddressHistoryRead",),
    ),
    EntityDef(
        table="unemployment_periods",
        name="unemployment_periods",
        permission="hiring.view",
        description="Gaps in employment a candidate listed on the application.",
        tenant=via("driver_application"),
        schemas=(_API + "driver_application:UnemploymentPeriodRead",),
    ),
    EntityDef(
        table="carrier_application_questions",
        name="application_questions",
        permission="applications.read",
        description="The carrier own application questions.",
        tenant=T_CLIENT,
        schemas=(_API + "application_question:ApplicationQuestionRead",),
    ),
    EntityDef(
        table="lead_prequal_questions",
        name="prequal_questions",
        permission="hiring.view",
        description="Pre-qualification questions asked of every lead.",
        tenant=T_CLIENT,
        schemas=(_API + "lead_prequal:LeadPrequalQuestionRead",),
    ),
    EntityDef(
        table="carriers",
        name="carriers",
        permission="settings.view",
        description="The carrier company itself (name, USDOT, MC, authority and stored counts).",
        tenant=TenantScope(column="id"),
        schemas=(_API + "carrier:CarrierRead", _API + "client:ClientRead"),
        label="name",
        base_filter="carriers",
        desc={
            "driver_count": "Stored count; may lag the real roster",
            "vehicle_count": "Stored count; may lag the real fleet",
        },
    ),
)


# --------------------------------------------------------------------------
# Tables that are not entities, each with the reason.
# --------------------------------------------------------------------------

EXCLUDED_TABLES: dict[str, str] = {}


def _exclude(reason: str, tables: str) -> None:
    for table in tables.split():
        EXCLUDED_TABLES[table] = reason


_exclude(
    "connector OAuth client registrations (credentials), not carrier data",
    "mcp_oauth_clients",
)
_exclude(
    "examiner verification records arrived with core 1.1.0 and are not "
    "reviewed for Molly Query yet; the document reads still show them",
    "medical_examiner_verifications",
)
_exclude(
    "user accounts, roles and auth state",
    "users user_carrier_roles user_client_memberships carrier_roles "
    "carrier_permissions carrier_role_permissions system_roles system_permissions "
    "system_role_permissions driver_accounts driver_consents driver_record_claims "
    "user_connections user_mcp_connectors",
)
_exclude(
    "per-user preferences and private state, not carrier data",
    "user_chat_preferences user_digest_preferences user_inbox_channel_preferences "
    "user_memories user_notification_preferences user_notifications "
    "user_onboarding_states carrier_onboarding_states announcements "
    "announcement_views",
)
_exclude(
    "credentials, portal logins, integration tokens and share links",
    "client_credentials carrier_screening_accounts carrier_integrations "
    "carrier_permit_configs carrier_permit_cards portal_login_setup_sessions "
    "bot_group_connect_tokens binder_share_links binder_share_views "
    "bot_allowed_dms bot_allowed_groups",
)
_exclude(
    "billing, payment and subscription data",
    "client_payment_cards user_payment_cards ledger_entries topups "
    "user_billing_accounts carrier_subscriptions subscription_payments "
    "subscription_tiers client_discounts delinquency_steps usage_records "
    "carrier_usage_limits",
)
_exclude(
    "audit log, domain event outbox, webhook and tool-usage records",
    "audit_logs domain_events mcp_tool_usage motive_webhook_events "
    "samsara_webhook_events quest_webhook_events delivered_messages",
)
_exclude(
    "job, sync and Celery state",
    "permit_inventory_fetches permit_portal_health_checks permit_portal_vehicles "
    "permit_retry_jobs permit_runs fmcsa_sync_logs pev_scheduled_sends "
    "driver_profile_imports driver_application_starts",
)
_exclude(
    "agent, autopilot and chat internals (prompts, payloads, policies, memory)",
    "agent_action_request_bodies agent_actions agent_autonomy_corrections "
    "agent_digests carrier_agent_policies carrier_autopilot_configs "
    "autopilot_action_events autopilot_pattern_rules claim_thread_links "
    "uc_automation_rules carrier_memories chat_conversations chat_messages",
)
_exclude(
    "driver-owned profile, not carrier data (belongs to the driver's own account)",
    "driver_profiles driver_profile_accidents driver_profile_addresses "
    "driver_profile_document_files driver_profile_documents "
    "driver_profile_driving_experience driver_profile_employments "
    "driver_profile_unemployment_periods driver_profile_violations "
    "driver_question_answers",
)
_exclude(
    "no carrier-user read in the app (signature images, internal wiring, no read schema)",
    "application_signatures esign_artifacts esign_events uc_contact_inboxes "
    "uc_conversation_members uc_conversation_participants uc_inbox_members "
    "uc_channel_phone uc_channel_telegram uc_inbox_sender_rules "
    "candidate_checklists candidate_step_states binder_document_toggles "
    "esign_template_packages esign_template_package_items",
)
_exclude(
    "not carrier-owned (shared reference data or keyed by USDOT, no client id)",
    "quest_collection_sites carrierok_sms_snapshots telematics_driver_mappings",
)


_exclude(
    "row-level visibility not modelled",
    "tasks subtasks task_attachments",
)
_exclude(
    "no read schema in the app matches this table (the activity feed reads audit_logs)",
    "activities",
)
_exclude(
    "not reviewed for querying yet (carrier tags on drivers and units, core ENG-818)",
    "resource_tags",
)
# Arrives with the core release carrying suggested drivers for inspections.
# Excluded only once the pin carries the model, because naming a table the
# registry lacks is a CatalogError of its own; make it unconditional at the pin
# bump past that release.
if hasattr(
    importlib.import_module("fleetmule_core.models.fmcsa"),
    "FmcsaInspectionDriverSuggestion",
):
    _exclude(
        "not reviewed for querying yet (suggested drivers for inspections, "
        "core inspsugg001); the inspection reads carry the pending ones",
        "fmcsa_inspection_driver_suggestions",
    )


def entity_defs_by_name() -> dict[str, EntityDef]:
    return {d.name: d for d in ENTITY_DEFS}
