"""What an agent may not send when it creates or edits a candidate or a driver.

``DriverCreate`` and ``DriverUpdate`` (``fleetmule-core``) expose every column of
a hiring record as an optional input, including the ones the platform moves
itself. Offered to a model they read as ordinary fields: it "marks the drug test
passed" by writing ``drug_test_status``, or ends a driver by writing
``status="terminated"``, and the record changes with none of what the dedicated
route does — no termination closeout, no scheduling, no provider order, no
activity entry.

Each field below was checked against the code that writes it (CA-02):

* the five ``*_status`` pipeline steps, their dates and notes are written by the
  schedule / record-result / complete-step routes in ``hiring_service``;
  ``drug_test_notes`` also carries the provider's correlation ids, which a
  webhook matches on, so a model writing the dict can orphan an order;
* ``application_status`` and ``application_progress`` are written by the
  application flow as the applicant fills the form in;
* ``status`` may be set to the pipeline stages, but ``terminated`` and
  ``archived`` have routes of their own, and ``archived`` is refused by
  ``driver_archive.check_status_change`` for everyone;
* ``hired_date`` is read by nothing in the platform (``date_of_hire`` is the
  hire date, and stays open: a recruiter telling Molly when someone started is
  exactly what it is for);
* ``contact_attempts`` is a recruiter's manual call counter that nothing
  increments, which an agent has no way of knowing;
* ``recruiter_assigned`` is filled in from ``recruiter_user_id`` by
  ``utils/recruiter.py``; a free-text name written beside a NULL id left the
  recruiter unlinked (SUP-322).

The web app is unaffected: only a call carrying the bot key is refused.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "PERSON_PARAMS",
    "PROTECTED_APPLICATION_FIELDS",
    "application_server_owned",
    "person_params",
    "person_server_owned",
]

_STEPS = (
    "Hiring steps move through their own routes so the activity log, provider "
    "orders and the pipeline stay consistent: schedule_drug_test and "
    "record_drug_test_result, schedule_orientation and record_orientation_result, "
    "schedule_road_test and record_road_test_result, complete_step_manually and "
    "undo_step_completion."
)

_OWNED: dict[str, dict[str, Any]] = {
    "application_status": {
        "reason": (
            "It follows the applicant's progress through the application form. "
            "To reject a submitted application use reject_application."
        )
    },
    "application_progress": {
        "reason": "It is computed from how much of the application is filled in."
    },
    "drug_test_status": {"reason": _STEPS},
    "drug_test_notes": {
        "reason": (
            "It holds the drug-test provider's order ids, which the provider's "
            "webhook matches on. " + _STEPS
        )
    },
    "orientation_status": {"reason": _STEPS},
    "orientation_date": {"reason": _STEPS},
    "orientation_notes": {"reason": _STEPS},
    "road_test_status": {"reason": _STEPS},
    "road_test_date": {"reason": _STEPS},
    "road_test_notes": {"reason": _STEPS},
    "contract_status": {
        "reason": (
            "It follows the e-sign contract. To mark the contracts step done by "
            "hand use complete_step_manually."
        )
    },
    "hired_date": {
        "reason": ("The platform does not use it. Send the hire date as date_of_hire.")
    },
    "contact_attempts": {
        "reason": (
            "It is the recruiter's own call counter, which an agent cannot know. "
            "Put what happened in notes instead."
        )
    },
    "recruiter_assigned": {
        "reason": (
            "The recruiter's name is filled in from recruiter_user_id. Set "
            "recruiter_user_id with the member's id (list_carrier_members)."
        )
    },
}

_UPDATE_ONLY = frozenset(
    {
        "application_progress",
        "drug_test_notes",
        "orientation_date",
        "orientation_notes",
        "road_test_date",
        "road_test_notes",
    }
)


def person_server_owned(*, creating: bool, record: str) -> dict[str, dict[str, Any]]:
    """The ``server_owned`` declaration for a candidate or driver write.

    *record* is ``"candidate"`` or ``"driver"`` and only shapes the sentence
    about ``status``, which points at the archive route of that kind of record.
    """
    owned = {
        name: spec
        for name, spec in _OWNED.items()
        if not (creating and name in _UPDATE_ONLY)
    }
    owned["status"] = {
        "values": ["terminated", "archived"],
        "reason": (
            "Ending or hiding a record has routes of its own: terminate_driver "
            f"to terminate, archive_{record} to archive, restore_{record} to "
            "bring one back. Other stages can be set here."
        ),
    }
    return owned


#: Descriptions for the fields the core schemas leave bare, shared by the four
#: create/update routes. Where a field means one of two similar things, the
#: sentence says which and names the other.
PERSON_PARAMS: dict[str, str] = {
    "first_name": "Legal first name as it appears on the driver's licence.",
    "last_name": "Legal last name as it appears on the driver's licence.",
    "middle_name": "Middle name or initial, if the driver has one.",
    "license_number": (
        "Commercial driver's licence number exactly as printed on the CDL. "
        "Screening orders compare it with the CDL on file."
    ),
    "license_state": "Two-letter code of the state that ISSUED the CDL, e.g. TX.",
    "license_class": "CDL class: a single letter A, B or C.",
    "license_expiry": (
        "Expiration date of the CDL (the licence), ISO date. NOT the DOT medical "
        "card's expiry: that is the Medical Card document's expiry_date "
        "(update_document) or dot_medical_expiration on the application."
    ),
    "license_issue_date": (
        "The ISS date printed on the CDL, ISO date. It is not when the driver was "
        "first licensed."
    ),
    "date_of_birth": "Date of birth, ISO date (YYYY-MM-DD).",
    "date_of_hire": (
        "The date the driver started with this carrier, ISO date. Leave empty for "
        "a candidate who has not been hired."
    ),
    "driver_type": (
        "How the driver works for the carrier: company, owner_operator, lease or "
        "lease_to_own (lease-purchase)."
    ),
    "driving_mode": (
        'solo or team. Separate from driver_type: "Owner/O TEAM" is '
        "owner_operator plus team. Leave it out when nobody said."
    ),
    "notes": "Free-text recruiter notes. Replaces the existing notes on an update.",
    "emergency_contact": "Name and phone of the driver's emergency contact, one line.",
    "recruiter_assigned": (
        "Recruiter's display name. Prefer recruiter_user_id, which assigns a real user."
    ),
    "recruiter_user_id": (
        "Id of the user who recruits this person (see the carrier's members). "
        "Must be a member of this carrier."
    ),
    "last_contact_date": "When the driver was last contacted, ISO datetime.",
    "source": "Where the lead came from, one of the listed sources.",
    "is_reviewed": "Whether a manager has reviewed the record; a person's call.",
}


_UPDATE_ONLY_PARAMS = frozenset({"is_reviewed"})

_UPDATE_CONTACT_PARAMS = {
    "email": (
        "Email address. Give it whenever you have it: the driver signs in to the "
        "driver portal with it, and application and consent links are sent here."
    ),
    "phone": "Phone number with area code. Texts go here, and only with SMS consent.",
}


def person_params(*, creating: bool, **extra: str) -> dict[str, str]:
    """:data:`PERSON_PARAMS` for the schema being declared against.

    A declaration naming a field the operation does not take fails the manifest
    build, and the create schema has no ``is_reviewed``. *extra* adds the
    route's own path parameter (``candidate_id=...``).
    """
    params = {
        name: text
        for name, text in PERSON_PARAMS.items()
        if not (creating and name in _UPDATE_ONLY_PARAMS)
    }
    if not creating:
        # The create schema describes these two itself; the update schema does
        # not, and it is the one a model reads when correcting a record.
        params.update(_UPDATE_CONTACT_PARAMS)
    return {**params, **extra}


#: Application fields the update route has always dropped without saying so:
#: the applicant's own attestations and the submission stamps. They are the
#: applicant's to give (a consent is only a consent if they gave it), so the
#: route ignores them from everyone and answers 200 as if it had saved them.
#: One definition, read by that handler and by the agent declaration below.
PROTECTED_APPLICATION_FIELDS: frozenset[str] = frozenset(
    {
        "promotional_communications_consent",
        "fcra_consent",
        "psp_consent",
        "drug_alcohol_consent",
        "electronic_signature_consent",
        "clearinghouse_consent",
        "mvr_release_consent",
        "license_compliance_consent",
        "other_compensated_work_consent",
        "investigation_release_consent",
        "drug_alcohol_policy_receipt",
        "sms_consent",
        "signature_name",
        "signature_data",
        "submitted_at",
        "submission_ip",
    }
)


def application_server_owned() -> dict[str, dict[str, Any]]:
    """``server_owned`` for ``update_candidate_application``.

    The handler already ignores :data:`PROTECTED_APPLICATION_FIELDS`, silently;
    declared here, an agent is told no instead of being told it worked. Limited
    to the fields the request schema actually has, since a declaration naming
    one it lacks fails the manifest build.
    """
    from src.schemas.driver_application import DriverApplicationUpdate

    reason = (
        "Consents, signatures and submission details are the applicant's own "
        "attestations. They are given by the applicant through the consent "
        "link (send_consents), never entered by staff or an agent."
    )
    return {
        name: {"reason": reason}
        for name in sorted(PROTECTED_APPLICATION_FIELDS)
        if name in DriverApplicationUpdate.model_fields
    }
