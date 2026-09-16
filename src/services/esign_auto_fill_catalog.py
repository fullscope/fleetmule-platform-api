"""Auto-fill catalog for eSign — mirrors fleetmule-platform-web autoFillGroups.ts."""

from __future__ import annotations

# (group_label, ui_label, auto_fill_key)
AUTO_FILL_ENTRIES: tuple[tuple[str, str, str], ...] = (
    # Company
    ("Company", "Company Name", "company.name"),
    ("Company", "USDOT Number", "company.usdot"),
    ("Company", "MC Number", "company.mc_number"),
    ("Company", "Phone", "company.phone"),
    ("Company", "Full Address", "company.fullAddress"),
    ("Company", "Street Address", "company.address"),
    ("Company", "City", "company.city"),
    ("Company", "State", "company.state"),
    ("Company", "ZIP Code", "company.zip"),
    # Driver
    ("Driver", "Full Name", "driver.fullName"),
    ("Driver", "First Name", "driver.firstName"),
    ("Driver", "Middle Name", "driver.middleName"),
    ("Driver", "Last Name", "driver.lastName"),
    ("Driver", "Email", "driver.email"),
    ("Driver", "Phone", "driver.phone"),
    ("Driver", "Secondary Phone", "driver.secondaryPhone"),
    ("Driver", "Date of Birth", "driver.dateOfBirth"),
    ("Driver", "Date of Hire", "driver.dateOfHire"),
    ("Driver", "License Number", "driver.licenseNumber"),
    ("Driver", "License State", "driver.licenseState"),
    ("Driver", "License Class", "driver.licenseClass"),
    ("Driver", "License Expiry", "driver.licenseExpiry"),
    ("Driver", "Full Address", "driver.fullAddress"),
    ("Driver", "Street Address", "driver.address"),
    ("Driver", "City", "driver.city"),
    ("Driver", "State", "driver.state"),
    ("Driver", "ZIP Code", "driver.zip"),
    ("Driver", "Emergency Contact Name", "driver.emergencyContactName"),
    ("Driver", "Emergency Contact", "driver.emergencyContact"),
    ("Driver", "Endorsements", "driver.endorsements"),
    ("Driver", "DOT Medical Expiry", "driver.dotMedicalExpiry"),
    # Vehicle
    ("Vehicle", "Unit Number", "vehicle.unitNumber"),
    ("Vehicle", "VIN", "vehicle.vin"),
    ("Vehicle", "Make", "vehicle.make"),
    ("Vehicle", "Model", "vehicle.model"),
    ("Vehicle", "Year", "vehicle.year"),
    ("Vehicle", "Type", "vehicle.type"),
    ("Vehicle", "License Plate", "vehicle.licensePlate"),
    ("Vehicle", "Plate State", "vehicle.licensePlateState"),
    ("Vehicle", "Color", "vehicle.color"),
    ("Vehicle", "Registration Expiry", "vehicle.registrationExpiry"),
    ("Vehicle", "Inspection Expiry", "vehicle.inspectionExpiry"),
    # Date
    ("Date", "Today (MM/DD/YYYY)", "date.today"),
    ("Date", "Year", "date.year"),
    ("Date", "Month", "date.month"),
    ("Date", "Day", "date.day"),
    ("Date", "ISO Date (YYYY-MM-DD)", "date.iso"),
    # Agreement
    ("Agreement", "Effective Date", "agreement.effectiveDate"),
    ("Agreement", "Signature Date", "agreement.signatureDate"),
    ("Agreement", "Agreement Title", "agreement.title"),
)

VALID_AUTO_FILL_KEYS: frozenset[str] = frozenset(key for _, _, key in AUTO_FILL_ENTRIES)

# Common printed-form wording → catalog key (lowercase normalized).
AUTO_FILL_LABEL_SYNONYMS: dict[str, str] = {
    "applicant name": "driver.fullName",
    "driver name": "driver.fullName",
    "employee name": "driver.fullName",
    "operator name": "driver.fullName",
    "legal name": "driver.fullName",
    "fname": "driver.firstName",
    "given name": "driver.firstName",
    "lname": "driver.lastName",
    "surname": "driver.lastName",
    "family name": "driver.lastName",
    "mi": "driver.middleName",
    "middle initial": "driver.middleName",
    "e-mail": "driver.email",
    "e mail": "driver.email",
    "email address": "driver.email",
    "cell phone": "driver.phone",
    "mobile phone": "driver.phone",
    "home phone": "driver.phone",
    "dob": "driver.dateOfBirth",
    "birth date": "driver.dateOfBirth",
    "birthday": "driver.dateOfBirth",
    "hire date": "driver.dateOfHire",
    "cdl number": "driver.licenseNumber",
    "cdl #": "driver.licenseNumber",
    "cdl no": "driver.licenseNumber",
    "dl number": "driver.licenseNumber",
    "dl #": "driver.licenseNumber",
    "drivers license number": "driver.licenseNumber",
    "driver license number": "driver.licenseNumber",
    "license #": "driver.licenseNumber",
    "license no": "driver.licenseNumber",
    "license state": "driver.licenseState",
    "dl state": "driver.licenseState",
    "cdl class": "driver.licenseClass",
    "license class": "driver.licenseClass",
    "license expiration": "driver.licenseExpiry",
    "license expiry": "driver.licenseExpiry",
    "license exp": "driver.licenseExpiry",
    "exp date": "driver.licenseExpiry",
    "dot medical card expiry": "driver.dotMedicalExpiry",
    "medical card expiry": "driver.dotMedicalExpiry",
    "medical examiner certificate expiry": "driver.dotMedicalExpiry",
    "emergency contact name": "driver.emergencyContactName",
    "emergency contact phone": "driver.emergencyContact",
    "endorsement": "driver.endorsements",
    "carrier name": "company.name",
    "company": "company.name",
    "motor carrier name": "company.name",
    "employer name": "company.name",
    "usdot": "company.usdot",
    "usdot #": "company.usdot",
    "usdot number": "company.usdot",
    "dot number": "company.usdot",
    "dot #": "company.usdot",
    "mc number": "company.mc_number",
    "mc #": "company.mc_number",
    "motor carrier number": "company.mc_number",
    "unit #": "vehicle.unitNumber",
    "truck #": "vehicle.unitNumber",
    "tractor #": "vehicle.unitNumber",
    "plate number": "vehicle.licensePlate",
    "tag number": "vehicle.licensePlate",
    "plate state": "vehicle.licensePlateState",
    "registration expiration": "vehicle.registrationExpiry",
    "annual inspection expiry": "vehicle.inspectionExpiry",
    "today": "date.today",
    "today's date": "date.today",
    "current date": "date.today",
    "date signed": "agreement.signatureDate",
    "sign date": "agreement.signatureDate",
    "signature date": "agreement.signatureDate",
    "effective date": "agreement.effectiveDate",
    "agreement name": "agreement.title",
    "document title": "agreement.title",
}

# Section-header hints for ambiguous labels shared across groups (Phone, City, etc.).
_SECTION_AUTO_FILL_HINTS: dict[str, str] = {
    "company": "company",
    "carrier": "company",
    "employer": "company",
    "motor carrier": "company",
    "driver": "driver",
    "applicant": "driver",
    "employee": "driver",
    "operator": "driver",
    "vehicle": "vehicle",
    "equipment": "vehicle",
    "tractor": "vehicle",
    "trailer": "vehicle",
}


def _normalize_label(text: str) -> str:
    return " ".join(text.lower().replace("_", " ").replace("-", " ").split())


def format_auto_fill_prompt_section() -> str:
    """Build the auto-fill section for the overlay AI system prompt."""
    lines = [
        "## Auto-fill mapping (use exact key strings)",
        "",
        "Match the printed form label to a FleetMule auto-fill key. "
        "Use the **key** in `auto_fill`, not the display label.",
        "",
        "For ambiguous labels (Phone, City, State, Address, ZIP) use the "
        "nearest section header: Company/Carrier → company.*, "
        "Driver/Applicant → driver.*, Vehicle/Equipment → vehicle.*.",
        "",
    ]
    current_group: str | None = None
    for group, ui_label, key in AUTO_FILL_ENTRIES:
        if group != current_group:
            if current_group is not None:
                lines.append("")
            lines.append(f"**{group}**")
            current_group = group
        lines.append(f'- "{ui_label}" → `{key}`')
    lines.extend(
        [
            "",
            "Common PDF synonyms (also map to the keys above):",
            '- "Applicant Name", "Driver Name", "Employee Name" → `driver.fullName`',
            '- "CDL #", "DL Number", "License #" → `driver.licenseNumber`',
            '- "DOB", "Birth Date" → `driver.dateOfBirth`',
            '- "USDOT", "DOT Number" → `company.usdot`',
            '- "MC #", "Motor Carrier Number" → `company.mc_number`',
            '- "Date" on a signature line → `date.today` or `agreement.signatureDate`',
            "",
            "Omit auto_fill for initials, comments, free-text explanations, "
            "and fields with no clear FleetMule data source.",
        ]
    )
    return "\n".join(lines)


def sanitize_auto_fill_key(key: str | None) -> str | None:
    """Return key if valid, else None."""
    if not key:
        return None
    normalized = key.strip()
    if normalized in VALID_AUTO_FILL_KEYS:
        return normalized
    return None


def section_hint_from_field_id(field_id: str) -> str | None:
    """Infer company/driver/vehicle section from a snake_case field id."""
    base = field_id.split("::", 1)[0].lower()
    for token, _prefix in _SECTION_AUTO_FILL_HINTS.items():
        if token in base:
            return token
    if base.startswith(("company_", "carrier_", "employer_", "motor_carrier_")):
        return "company"
    if base.startswith(("driver_", "applicant_", "employee_", "operator_")):
        return "driver"
    if base.startswith(("vehicle_", "unit_", "trailer_", "tractor_")):
        return "vehicle"
    return None


def resolve_auto_fill(
    *,
    ai_key: str | None = None,
    hint_key: str | None = None,
    label: str | None = None,
    hint_label: str | None = None,
    field_id: str | None = None,
) -> str | None:
    """Pick the best valid auto_fill key from AI output, hints, and labels."""
    for candidate in (ai_key, hint_key):
        sanitized = sanitize_auto_fill_key(candidate)
        if sanitized:
            return sanitized

    section = section_hint_from_field_id(field_id or "")
    return infer_auto_fill_from_text(
        label,
        hint_label,
        (field_id or "").replace("_", " "),
        section_hint=section,
    )


def infer_auto_fill_from_text(
    *texts: str | None,
    section_hint: str | None = None,
) -> str | None:
    """Infer a valid auto_fill key from printed labels or field metadata."""
    prefix = _SECTION_AUTO_FILL_HINTS.get(_normalize_label(section_hint or ""), "")

    for raw in texts:
        if not raw:
            continue
        normalized = _normalize_label(raw)
        if not normalized:
            continue

        if normalized in AUTO_FILL_LABEL_SYNONYMS:
            return AUTO_FILL_LABEL_SYNONYMS[normalized]

        for _group, ui_label, key in AUTO_FILL_ENTRIES:
            ui_norm = _normalize_label(ui_label)
            if normalized == ui_norm or normalized.endswith(ui_norm):
                if prefix and not key.startswith(f"{prefix}."):
                    continue
                return key
            if ui_norm in normalized or normalized in ui_norm:
                if prefix and not key.startswith(f"{prefix}."):
                    continue
                return key

    return None
