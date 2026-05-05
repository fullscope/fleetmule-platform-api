"""Catalog of suggested follow-up actions for AI-generated call summaries.

This is the single source of truth that constrains what the call-summary LLM
is allowed to suggest. The model MUST pick action codes from this list — any
code outside the catalog is dropped by ``summarise_dialogue`` so the UI
never has to render an action it doesn't know how to act on.

Each entry maps to an existing agent tool of the same name (see
``fleetmule-agents/src/fleetmule_agents/tools/``). The catalog is curated
down from the full ~120-tool surface to the actions that plausibly arise
from a phone conversation: mutating verbs only (no list/get reads), no
bulk admin syncs, no operations that require background context the
caller can't motivate.
"""

from __future__ import annotations

from dataclasses import dataclass

CallSummaryDomain = str
"""Coarse grouping used by the UI to badge/filter suggestions."""


@dataclass(frozen=True)
class CallSummaryAction:
    code: str
    label: str
    description: str
    domain: CallSummaryDomain
    # Entity ids the LLM should attempt to extract from the transcript when
    # suggesting this action. Empty tuple means no entity binding required.
    required_context: tuple[str, ...] = ()
    # Inline TypeScript-flavored description of the `parameters` object the
    # LLM should produce for this action. Rendered into the prompt so the
    # model knows exactly what fields to populate per code. The frontend
    # mirrors these schemas as discriminated TypeScript types so each Run
    # button can prefill the matching destination form.
    parameters_schema: str = "{}"


_TASKS: tuple[CallSummaryAction, ...] = (
    CallSummaryAction(
        code="create_task",
        label="Create task",
        description="Open a follow-up task from this call.",
        domain="tasks",
        parameters_schema=(
            "{ title?: string; description?: string; "
            "priority?: 'low'|'normal'|'high'|'urgent'; "
            "due_date?: 'YYYY-MM-DD'; assignee_email?: string }"
        ),
    ),
    CallSummaryAction(
        code="create_scheduled_task",
        label="Schedule recurring task",
        description="Create a recurring task (e.g. weekly check-in).",
        domain="tasks",
        parameters_schema=(
            "{ name?: string; description?: string; "
            "interval?: 'hourly'|'daily'|'weekly'|'monthly'; "
            "agent_prompt?: string }"
        ),
    ),
    CallSummaryAction(
        code="update_task",
        label="Update task",
        description="Update an existing task with information from the call.",
        domain="tasks",
        required_context=("task_id",),
        parameters_schema=(
            "{ task_title?: string; "
            "priority?: 'low'|'normal'|'high'|'urgent'; "
            "status?: 'todo'|'in_progress'|'done'; notes?: string }"
        ),
    ),
    CallSummaryAction(
        code="complete_task",
        label="Complete task",
        description="Mark an existing task as done based on what the caller said.",
        domain="tasks",
        required_context=("task_id",),
        parameters_schema="{ task_title?: string; notes?: string }",
    ),
)


_HIRING: tuple[CallSummaryAction, ...] = (
    CallSummaryAction(
        code="create_candidate",
        label="Create candidate",
        description="Add a new candidate to the hiring pipeline.",
        domain="hiring",
        parameters_schema=(
            "{ first_name?: string; last_name?: string; "
            "email?: string; phone?: string }"
        ),
    ),
    CallSummaryAction(
        code="update_candidate",
        label="Update candidate",
        description="Update candidate profile fields from the conversation.",
        domain="hiring",
        required_context=("candidate_id",),
        parameters_schema=(
            "{ candidate_name?: string; email?: string; "
            "phone?: string; notes?: string }"
        ),
    ),
    CallSummaryAction(
        code="send_application",
        label="Send application",
        description="Send the application link to the caller via email or SMS.",
        domain="hiring",
        required_context=("candidate_id",),
        parameters_schema=(
            "{ candidate_name?: string; send_email?: boolean; send_sms?: boolean }"
        ),
    ),
    CallSummaryAction(
        code="send_consents",
        label="Send consent forms",
        description="Send the consent request link so checks can run.",
        domain="hiring",
        required_context=("candidate_id",),
        parameters_schema=(
            "{ candidate_name?: string; send_email?: boolean; send_sms?: boolean }"
        ),
    ),
    CallSummaryAction(
        code="schedule_drug_test",
        label="Schedule drug test",
        description="Schedule a drug test for the candidate.",
        domain="hiring",
        required_context=("candidate_id",),
        parameters_schema=(
            "{ candidate_name?: string; scheduling_url?: string; "
            "clinic_name?: string; scheduled_date?: 'YYYY-MM-DD' }"
        ),
    ),
    CallSummaryAction(
        code="schedule_orientation",
        label="Schedule orientation",
        description="Schedule the candidate for orientation.",
        domain="hiring",
        required_context=("candidate_id",),
        parameters_schema=(
            "{ candidate_name?: string; scheduled_date?: 'YYYY-MM-DD'; notes?: string }"
        ),
    ),
    CallSummaryAction(
        code="schedule_road_test",
        label="Schedule road test",
        description="Schedule a road test for the candidate.",
        domain="hiring",
        required_context=("candidate_id",),
        parameters_schema=(
            "{ candidate_name?: string; scheduled_date?: 'YYYY-MM-DD'; notes?: string }"
        ),
    ),
    CallSummaryAction(
        code="record_drug_test_result",
        label="Record drug test result",
        description="Record the outcome of a drug test the caller reported.",
        domain="hiring",
        required_context=("candidate_id",),
        parameters_schema=(
            "{ candidate_name?: string; "
            "result?: 'passed'|'failed'|'cancelled'; notes?: string }"
        ),
    ),
    CallSummaryAction(
        code="record_road_test_result",
        label="Record road test result",
        description="Record the outcome of a road test the caller reported.",
        domain="hiring",
        required_context=("candidate_id",),
        parameters_schema=(
            "{ candidate_name?: string; "
            "result?: 'passed'|'failed'|'cancelled'; notes?: string }"
        ),
    ),
    CallSummaryAction(
        code="record_cdl_review",
        label="Record CDL review",
        description="Record the outcome of a CDL review.",
        domain="hiring",
        required_context=("candidate_id",),
        parameters_schema=(
            "{ candidate_name?: string; "
            "status?: 'approved'|'rejected'|'pending'; notes?: string }"
        ),
    ),
    CallSummaryAction(
        code="advance_stage",
        label="Advance hiring stage",
        description="Move the candidate to the next stage in the pipeline.",
        domain="hiring",
        required_context=("candidate_id",),
        parameters_schema=(
            "{ candidate_name?: string; "
            "stage?: 'screening'|'background_check'|'offer'|'onboarding'; "
            "notes?: string }"
        ),
    ),
    CallSummaryAction(
        code="archive_candidate",
        label="Archive candidate",
        description="Withdraw the candidate from the pipeline.",
        domain="hiring",
        required_context=("candidate_id",),
        parameters_schema="{ candidate_name?: string; reason?: string }",
    ),
)


_DRIVER_OPS: tuple[CallSummaryAction, ...] = (
    CallSummaryAction(
        code="create_driver",
        label="Create driver",
        description="Onboard a new driver record.",
        domain="driver_ops",
        parameters_schema=(
            "{ first_name?: string; last_name?: string; email?: string; "
            "phone?: string; license_number?: string; "
            "license_state?: string }"
        ),
    ),
    CallSummaryAction(
        code="update_driver",
        label="Update driver",
        description="Update driver fields with information from the call.",
        domain="driver_ops",
        required_context=("driver_id",),
        parameters_schema=(
            "{ driver_name?: string; email?: string; phone?: string; notes?: string }"
        ),
    ),
    CallSummaryAction(
        code="terminate_driver",
        label="Terminate driver",
        description="Terminate the driver's employment.",
        domain="driver_ops",
        required_context=("driver_id",),
        parameters_schema=(
            "{ driver_name?: string; termination_date?: 'YYYY-MM-DD'; reason?: string }"
        ),
    ),
    CallSummaryAction(
        code="assign_driver_to_vehicle",
        label="Assign driver to vehicle",
        description="Assign the driver to a vehicle.",
        domain="driver_ops",
        required_context=("driver_id", "vehicle_id"),
        parameters_schema=(
            "{ driver_name?: string; vehicle_unit_number?: string; "
            "role?: 'primary'|'co_driver' }"
        ),
    ),
    CallSummaryAction(
        code="unassign_driver",
        label="Unassign driver",
        description="Remove the driver's active vehicle assignment.",
        domain="driver_ops",
        required_context=("driver_id",),
        parameters_schema=(
            "{ driver_name?: string; vehicle_unit_number?: string; notes?: string }"
        ),
    ),
)


_FLEET: tuple[CallSummaryAction, ...] = (
    CallSummaryAction(
        code="update_odometer",
        label="Update odometer",
        description="Record a new odometer reading reported on the call.",
        domain="fleet",
        required_context=("vehicle_id",),
        parameters_schema=("{ vehicle_unit_number?: string; odometer_miles?: number }"),
    ),
    CallSummaryAction(
        code="create_maintenance_record",
        label="Log maintenance",
        description="Record a maintenance event the driver described.",
        domain="fleet",
        required_context=("vehicle_id",),
        parameters_schema=(
            "{ vehicle_unit_number?: string; title?: string; "
            "description?: string; "
            "priority?: 'LOW'|'MEDIUM'|'HIGH'|'CRITICAL' }"
        ),
    ),
    CallSummaryAction(
        code="create_work_order",
        label="Create work order",
        description="Open a work order for an issue raised on the call.",
        domain="fleet",
        required_context=("vehicle_id",),
        parameters_schema=(
            "{ vehicle_unit_number?: string; title?: string; "
            "description?: string; "
            "priority?: 'LOW'|'MEDIUM'|'HIGH'|'CRITICAL'; "
            "estimated_cost?: number }"
        ),
    ),
    CallSummaryAction(
        code="create_dvir_report",
        label="File DVIR",
        description="File a Driver Vehicle Inspection Report from the call.",
        domain="fleet",
        required_context=("vehicle_id",),
        parameters_schema=(
            "{ vehicle_unit_number?: string; "
            "inspection_type?: 'PRE_TRIP'|'POST_TRIP'; "
            "odometer?: number; location?: string; notes?: string }"
        ),
    ),
)


_DOCS_ESIGN: tuple[CallSummaryAction, ...] = (
    CallSummaryAction(
        code="send_signing_link",
        label="Send signing link",
        description="Email the caller a signing link they agreed to.",
        domain="docs_esign",
        required_context=("agreement_id",),
        parameters_schema=(
            "{ recipient_type?: 'driver'|'candidate'; "
            "recipient_name?: string; recipient_email?: string; "
            "template_name?: string }"
        ),
    ),
)


_COMPLIANCE: tuple[CallSummaryAction, ...] = (
    CallSummaryAction(
        code="acknowledge_alert",
        label="Acknowledge alert",
        description="Resolve or dismiss a compliance alert the caller addressed.",
        domain="compliance",
        required_context=("alert_id",),
        parameters_schema=("{ alert_title?: string; action?: 'resolve'|'dismiss' }"),
    ),
)


CALL_SUMMARY_ACTIONS: tuple[CallSummaryAction, ...] = (
    *_TASKS,
    *_HIRING,
    *_DRIVER_OPS,
    *_FLEET,
    *_DOCS_ESIGN,
    *_COMPLIANCE,
)

CALL_SUMMARY_ACTION_BY_CODE: dict[str, CallSummaryAction] = {
    a.code: a for a in CALL_SUMMARY_ACTIONS
}

CALL_SUMMARY_ACTION_CODES: frozenset[str] = frozenset(
    a.code for a in CALL_SUMMARY_ACTIONS
)


__all__ = [
    "CALL_SUMMARY_ACTIONS",
    "CALL_SUMMARY_ACTION_BY_CODE",
    "CALL_SUMMARY_ACTION_CODES",
    "CallSummaryAction",
    "CallSummaryDomain",
]
