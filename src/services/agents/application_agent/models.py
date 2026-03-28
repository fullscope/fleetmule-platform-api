from collections import OrderedDict

APPLICATION_SECTIONS = OrderedDict(
    {
        "personal_info": {
            "label": "Personal Information",
            "fields": [
                "first_name",
                "last_name",
                "date_of_birth",
                "email",
                "phone",
                "ssn",
                "emergency_contact_info",
                "date_available",
                "legal_right_to_work",
            ],
        },
        "current_address": {
            "label": "Current Address",
            "fields": [
                "street_address",
                "city",
                "state_province",
                "zip_postal",
                "country",
                "residence_3plus_years",
            ],
        },
        "license": {
            "label": "License Information",
            "fields": [
                "license_number",
                "license_state",
                "license_class",
                "license_expiration",
                "is_commercial_license",
                "license_country",
                "is_current_license",
            ],
        },
        "medical": {
            "label": "Medical Certification",
            "fields": ["dot_medical_expiration"],
        },
        "fmcsr": {
            "label": "FMCSR Compliance",
            "fields": [
                "has_cmv_disqualification",
                "has_license_suspension",
                "has_license_denial",
                "has_cmv_criminal_conviction",
                "has_law_violation_conviction",
                "has_dot_violations",
                "has_drug_alcohol_program",
            ],
            "conditional_fields": {
                "has_cmv_disqualification": ["cmv_disqualification_explanation"],
                "has_license_suspension": ["license_suspension_details"],
                "has_license_denial": ["license_denial_details"],
                "has_cmv_criminal_conviction": ["cmv_criminal_conviction_details"],
                "has_law_violation_conviction": ["law_violation_conviction_details"],
                "has_dot_violations": ["dot_violations_details"],
                "has_drug_alcohol_program": [
                    "drug_alcohol_program_details",
                    "drug_alcohol_program_date",
                ],
            },
        },
        "legal": {
            "label": "Legal/Background",
            "fields": [
                "has_felony",
                "has_misdemeanor",
                "failed_drug_test",
                "moving_violations_count",
                "preventable_accidents_count",
                "reckless_driving_conviction",
                "has_prior_fmcsr_conviction",
            ],
            "conditional_fields": {
                "has_felony": ["felony_explanation"],
                "has_misdemeanor": ["misdemeanor_explanation"],
            },
        },
        "military": {
            "label": "Military Service",
            "fields": ["was_in_military"],
            "conditional_fields": {
                "was_in_military": [
                    "military_branch",
                    "military_rank",
                    "military_mos",
                    "military_country",
                    "military_start_date",
                    "military_end_date",
                    "can_obtain_dd214",
                    "dd214_discharge_type",
                    "dd214_discharge_date",
                    "is_honorable_discharge",
                ],
            },
        },
        "education": {
            "label": "Education",
            "fields": ["highest_education", "attended_other_school"],
            "conditional_fields": {
                "attended_other_school": [
                    "school_name",
                    "school_start_date",
                    "school_end_date",
                    "school_major",
                    "graduation_date",
                ],
            },
        },
        "driving_school": {
            "label": "Driving School",
            "fields": ["attended_driving_school"],
            "conditional_fields": {
                "attended_driving_school": [
                    "driving_school_name",
                    "driving_school_address",
                    "driving_school_start_date",
                    "driving_school_end_date",
                    "driving_school_hours",
                    "driving_school_graduated",
                ],
            },
        },
        "previous_orientation": {
            "label": "Previous Orientation",
            "fields": ["had_previous_orientation"],
            "conditional_fields": {
                "had_previous_orientation": [
                    "previous_orientation_date",
                    "previous_orientation_location",
                    "previous_orientation_not_hired_reason",
                ],
            },
        },
        "employment_history": {
            "label": "Employment History",
            "fields": [],
            "is_collection": True,
        },
        "address_history": {
            "label": "Address History (if < 3 years at current address)",
            "fields": [],
            "is_collection": True,
        },
    }
)


def get_current_section(
    section_progress: dict,
) -> tuple[str | None, str | None, list[str]]:
    """Find the first section that still has missing fields.

    Returns (section_key, section_label, missing_fields) or (None, None, []) if all complete.
    """
    for key, info in section_progress.items():
        if info["status"] != "complete":
            return key, info["label"], info["missing"]
    return None, None, []
