"""What a message says about the loss itself, and how it lands on the incident.

``claim_autopilot`` owns the *matter* — which claim this is, what deadline it
carries, who has to answer it. This module owns the *event*: when and where it
happened, what was on board, who was hurt, what state each asset was left in.
The two are separated because they are learned at different times. A matter's
fields are settled at intake; the loss's own facts trickle in over days, as the
driver's report, the police report and the adjuster's email each describe the
same crash from a different angle.

Two rules run through everything here.

**Fill blanks, never overwrite.** A value already on the incident came either
from a human or from an earlier message that was closer to the event. A later
paraphrase of the same crash is not a reason to replace it — and an operator
who corrected a field by hand must not have to correct it twice.

**An explicit negative is data.** "Cargo damaged: N/A" is not a missing value,
it is a statement that the freight is intact, and it is worth exactly as much
to a claims manager as a damage estimate. The extraction is prompted to say so,
and ``cargo_type`` is defaulted rather than left blank when a report confirms
freight was aboard without naming it — an incident that reads "cargo: —" is
indistinguishable from one nobody asked about.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, time
from decimal import Decimal
from zoneinfo import ZoneInfo

import structlog
from fleetmule_core.models.incident import (
    DriverCondition,
    Incident,
    IncidentOtherParticipant,
    IncidentSeverity,
    IncidentTimezone,
    MatterType,
    OtherParticipantCondition,
    VehicleCondition,
)

logger = structlog.get_logger(__name__)

__all__ = [
    "CARGO_TYPE_UNSPECIFIED",
    "apply_incident_details",
    "cargo_type",
    "driver_condition",
    "escalate_severity",
    "location_line",
    "normalize_state",
    "other_participant_condition",
    "other_participant_from",
    "parse_timezone",
    "resolve_incident_moment",
    "severity_from",
    "vehicle_condition",
]

#: What ``cargo_type`` becomes when a report confirms freight was aboard but
#: never names it. A placeholder rather than a blank because the two answer
#: different questions: blank means nobody asked, this means we asked and the
#: commodity was not given — which is what an operator needs to know to decide
#: whether chasing the shipper is worth it.
CARGO_TYPE_UNSPECIFIED = "Not specified"

#: Each incident timezone's IANA zone, so a stated wall-clock time converts to a
#: real instant with the right DST offset for the date of the loss. Reading
#: "09:10 EDT" as a fixed -5 would put every summer accident an hour out.
_TZ_ZONES: dict[IncidentTimezone, str] = {
    IncidentTimezone.EST: "America/New_York",
    IncidentTimezone.CST: "America/Chicago",
    IncidentTimezone.MST: "America/Denver",
    IncidentTimezone.PST: "America/Los_Angeles",
    IncidentTimezone.AKST: "America/Anchorage",
    IncidentTimezone.HST: "Pacific/Honolulu",
}

#: How a message may name each zone. Daylight and standard forms collapse
#: together because the column stores the *region*, not the current offset.
_TZ_ALIASES: dict[str, IncidentTimezone] = {
    "EST": IncidentTimezone.EST,
    "EDT": IncidentTimezone.EST,
    "ET": IncidentTimezone.EST,
    "EASTERN": IncidentTimezone.EST,
    "CST": IncidentTimezone.CST,
    "CDT": IncidentTimezone.CST,
    "CT": IncidentTimezone.CST,
    "CENTRAL": IncidentTimezone.CST,
    "MST": IncidentTimezone.MST,
    "MDT": IncidentTimezone.MST,
    "MT": IncidentTimezone.MST,
    "MOUNTAIN": IncidentTimezone.MST,
    "PST": IncidentTimezone.PST,
    "PDT": IncidentTimezone.PST,
    "PT": IncidentTimezone.PST,
    "PACIFIC": IncidentTimezone.PST,
    "AKST": IncidentTimezone.AKST,
    "AKDT": IncidentTimezone.AKST,
    "ALASKA": IncidentTimezone.AKST,
    "HST": IncidentTimezone.HST,
    "HAST": IncidentTimezone.HST,
    "HDT": IncidentTimezone.HST,
    "HAWAII": IncidentTimezone.HST,
}

#: Phrasings a report uses for asset damage, beyond the enum's own values. The
#: negatives matter most: "n/a" against a damage question is the single most
#: common way a clean unit is reported, and reading it as silence loses it.
_VEHICLE_CONDITION_ALIASES: dict[str, VehicleCondition] = {
    "no": VehicleCondition.no_damage,
    "none": VehicleCondition.no_damage,
    "n/a": VehicleCondition.no_damage,
    "na": VehicleCondition.no_damage,
    "no damage": VehicleCondition.no_damage,
    "not damaged": VehicleCondition.no_damage,
    "undamaged": VehicleCondition.no_damage,
    "intact": VehicleCondition.no_damage,
    "ok": VehicleCondition.no_damage,
    "yes": VehicleCondition.repairable,
    "damaged": VehicleCondition.repairable,
    "minor": VehicleCondition.repairable,
    "minor damage": VehicleCondition.repairable,
    "repairable": VehicleCondition.repairable,
    "totaled": VehicleCondition.total_loss,
    "totalled": VehicleCondition.total_loss,
    "total": VehicleCondition.total_loss,
    "total loss": VehicleCondition.total_loss,
    "write off": VehicleCondition.total_loss,
    "write-off": VehicleCondition.total_loss,
    "destroyed": VehicleCondition.total_loss,
}

_DRIVER_CONDITION_ALIASES: dict[str, DriverCondition] = {
    "no": DriverCondition.good_no_injuries,
    "none": DriverCondition.good_no_injuries,
    "n/a": DriverCondition.good_no_injuries,
    "na": DriverCondition.good_no_injuries,
    "ok": DriverCondition.good_no_injuries,
    "okay": DriverCondition.good_no_injuries,
    "good": DriverCondition.good_no_injuries,
    "fine": DriverCondition.good_no_injuries,
    "uninjured": DriverCondition.good_no_injuries,
    "no injuries": DriverCondition.good_no_injuries,
    "not injured": DriverCondition.good_no_injuries,
    "minor": DriverCondition.minor_injuries,
    "minor injuries": DriverCondition.minor_injuries,
    "major": DriverCondition.major_injuries,
    "serious": DriverCondition.major_injuries,
    "hospitalized": DriverCondition.major_injuries,
    "hospitalised": DriverCondition.major_injuries,
    "critical": DriverCondition.major_injuries,
    "fatal": DriverCondition.fatality,
    "deceased": DriverCondition.fatality,
    "killed": DriverCondition.fatality,
}

_OTHER_CONDITION_ALIASES: dict[str, OtherParticipantCondition] = {
    "no": OtherParticipantCondition.no_damage,
    "none": OtherParticipantCondition.no_damage,
    "n/a": OtherParticipantCondition.no_damage,
    "na": OtherParticipantCondition.no_damage,
    "no damage": OtherParticipantCondition.no_damage,
    "undamaged": OtherParticipantCondition.no_damage,
    "damaged": OtherParticipantCondition.repairable,
    "minor": OtherParticipantCondition.repairable,
    "repairable": OtherParticipantCondition.repairable,
    "totaled": OtherParticipantCondition.total_loss,
    "totalled": OtherParticipantCondition.total_loss,
    "total loss": OtherParticipantCondition.total_loss,
    "uninjured": OtherParticipantCondition.good_no_injuries,
    "no injuries": OtherParticipantCondition.good_no_injuries,
    "ok": OtherParticipantCondition.good_no_injuries,
    "injured": OtherParticipantCondition.injured_hospitalized,
    "hospitalized": OtherParticipantCondition.injured_hospitalized,
    "hospitalised": OtherParticipantCondition.injured_hospitalized,
    "fatal": OtherParticipantCondition.fatality,
    "deceased": OtherParticipantCondition.fatality,
    "killed": OtherParticipantCondition.fatality,
}

#: Canonical full state names, keyed by every form a message might use. The
#: column stores the full name because that is what the Incident drawer's
#: state picker offers — an abbreviation saved here shows as an empty select.
_STATE_NAMES: tuple[str, ...] = (
    "Alabama",
    "Alaska",
    "Arizona",
    "Arkansas",
    "California",
    "Colorado",
    "Connecticut",
    "Delaware",
    "District of Columbia",
    "Florida",
    "Georgia",
    "Hawaii",
    "Idaho",
    "Illinois",
    "Indiana",
    "Iowa",
    "Kansas",
    "Kentucky",
    "Louisiana",
    "Maine",
    "Maryland",
    "Massachusetts",
    "Michigan",
    "Minnesota",
    "Mississippi",
    "Missouri",
    "Montana",
    "Nebraska",
    "Nevada",
    "New Hampshire",
    "New Jersey",
    "New Mexico",
    "New York",
    "North Carolina",
    "North Dakota",
    "Ohio",
    "Oklahoma",
    "Oregon",
    "Pennsylvania",
    "Rhode Island",
    "South Carolina",
    "South Dakota",
    "Tennessee",
    "Texas",
    "Utah",
    "Vermont",
    "Virginia",
    "Washington",
    "West Virginia",
    "Wisconsin",
    "Wyoming",
)

_STATE_CODES: dict[str, str] = {
    "AL": "Alabama",
    "AK": "Alaska",
    "AZ": "Arizona",
    "AR": "Arkansas",
    "CA": "California",
    "CO": "Colorado",
    "CT": "Connecticut",
    "DE": "Delaware",
    "DC": "District of Columbia",
    "FL": "Florida",
    "GA": "Georgia",
    "HI": "Hawaii",
    "ID": "Idaho",
    "IL": "Illinois",
    "IN": "Indiana",
    "IA": "Iowa",
    "KS": "Kansas",
    "KY": "Kentucky",
    "LA": "Louisiana",
    "ME": "Maine",
    "MD": "Maryland",
    "MA": "Massachusetts",
    "MI": "Michigan",
    "MN": "Minnesota",
    "MS": "Mississippi",
    "MO": "Missouri",
    "MT": "Montana",
    "NE": "Nebraska",
    "NV": "Nevada",
    "NH": "New Hampshire",
    "NJ": "New Jersey",
    "NM": "New Mexico",
    "NY": "New York",
    "NC": "North Carolina",
    "ND": "North Dakota",
    "OH": "Ohio",
    "OK": "Oklahoma",
    "OR": "Oregon",
    "PA": "Pennsylvania",
    "RI": "Rhode Island",
    "SC": "South Carolina",
    "SD": "South Dakota",
    "TN": "Tennessee",
    "TX": "Texas",
    "UT": "Utah",
    "VT": "Vermont",
    "VA": "Virginia",
    "WA": "Washington",
    "WV": "West Virginia",
    "WI": "Wisconsin",
    "WY": "Wyoming",
}

_STATE_BY_NAME: dict[str, str] = {name.upper(): name for name in _STATE_NAMES}

_TIME_RE = re.compile(
    r"^\s*(\d{1,2})\s*[:.]?\s*(\d{2})?\s*(?::\s*\d{2})?\s*([ap]\.?m\.?)?\s*$",
    re.IGNORECASE,
)


# ──────────────────────────────────────────────
# When and where
# ──────────────────────────────────────────────


def resolve_incident_moment(
    fields: dict, *, incident_date: date | None, fallback: datetime
) -> tuple[datetime, IncidentTimezone | None]:
    """The instant the loss happened, and the zone the message stated it in.

    Returns ``(moment, timezone)``. A date with no time keeps the existing
    behaviour — midnight UTC — because inventing a time of day would make an
    unknown look like a measurement. A time *with* a zone is converted through
    that zone's IANA rules, so a July accident reported as "09:10 EDT" is
    stored as 13:10 UTC rather than a summer hour out.

    A time with no zone is read as UTC. That is the same assumption the column
    already carries for every date-only incident, and it is visible: the zone
    comes back as None, so nothing downstream claims to know where the clock
    was set.
    """
    zone = parse_timezone(fields.get("timezone"))
    if incident_date is None:
        return fallback, zone

    at = _parse_time(fields.get("incident_time"))
    if at is None:
        return datetime.combine(incident_date, datetime.min.time(), tzinfo=UTC), zone

    if zone is None:
        return datetime.combine(incident_date, at, tzinfo=UTC), None
    local = datetime.combine(incident_date, at, tzinfo=ZoneInfo(_TZ_ZONES[zone]))
    return local.astimezone(UTC), zone


def parse_timezone(value) -> IncidentTimezone | None:
    """Coerce a stated zone into the column's enum, or None."""
    token = str(value or "").strip().upper().replace(".", "")
    return _TZ_ALIASES.get(token)


def _parse_time(value) -> time | None:
    """Read a time of day. Accepts 'HH:MM', 'H:MM AM', '0910', '9 PM'."""
    if isinstance(value, time):
        return value
    raw = str(value or "").strip()
    if not raw:
        return None
    match = _TIME_RE.match(raw)
    if match is None:
        return None
    hour = int(match.group(1))
    minute = int(match.group(2) or 0)
    meridiem = (match.group(3) or "").replace(".", "").lower()
    if meridiem == "pm" and hour < 12:
        hour += 12
    elif meridiem == "am" and hour == 12:
        hour = 0
    if hour > 23 or minute > 59:
        return None
    return time(hour=hour, minute=minute)


def normalize_state(value) -> str | None:
    """A US state as its full name, however the message spelled it."""
    raw = str(value or "").strip()
    if not raw:
        return None
    upper = raw.upper()
    if upper in _STATE_BY_NAME:
        return _STATE_BY_NAME[upper]
    if len(upper) == 2 and upper in _STATE_CODES:
        return _STATE_CODES[upper]
    # A non-US or unrecognized place. Kept as written — a Canadian province is
    # a real answer, and blanking it would be worse than storing it verbatim.
    return raw[:50]


def location_line(fields: dict) -> str | None:
    """Where the loss happened, as one line for a human-readable summary."""
    parts = [
        str(fields.get(key) or "").strip()
        for key in ("location", "city", "state", "zipcode")
    ]
    joined = ", ".join(part for part in parts if part)
    return joined or None


# ──────────────────────────────────────────────
# Conditions
# ──────────────────────────────────────────────


def vehicle_condition(value) -> VehicleCondition | None:
    """Asset damage as the enum, from the value or a common phrasing."""
    return _coerce(VehicleCondition, _VEHICLE_CONDITION_ALIASES, value)


def driver_condition(value) -> DriverCondition | None:
    """A person's condition as the enum, from the value or a common phrasing."""
    return _coerce(DriverCondition, _DRIVER_CONDITION_ALIASES, value)


def other_participant_condition(value) -> OtherParticipantCondition | None:
    """The other party's condition — the enum spanning damage *and* injury."""
    return _coerce(OtherParticipantCondition, _OTHER_CONDITION_ALIASES, value)


def _coerce(enum_cls, aliases: dict, value):
    """Enum member for *value*: its own name first, then a known phrasing."""
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        return enum_cls(raw.lower().replace(" ", "_").replace("-", "_"))
    except ValueError:
        pass
    return aliases.get(raw.lower())


def severity_from(
    fields: dict, *, matter_type: MatterType | None, amount: Decimal | None
) -> IncidentSeverity:
    """Seed the incident's severity from everything the notice implies.

    Injuries outrank money: a fatality is critical whatever the demand, and a
    hurt person is major even when no amount has been named yet. Below that, a
    large demand or an injury-shaped matter type still raises it. Everything
    else opens at ``moderate`` — a claim exists, so ``minor`` would understate
    it, and a human sets the real value.
    """
    people = [
        driver_condition(fields.get("driver_condition")),
        driver_condition(fields.get("co_driver_condition")),
    ]
    other = other_participant_condition(fields.get("other_party_condition"))
    if (
        DriverCondition.fatality in people
        or other is OtherParticipantCondition.fatality
    ):
        return IncidentSeverity.critical
    if DriverCondition.major_injuries in people or (
        other is OtherParticipantCondition.injured_hospitalized
    ):
        return IncidentSeverity.major
    if matter_type in (MatterType.driver_injury, MatterType.criminal_charges):
        return IncidentSeverity.major
    if amount is not None and amount >= Decimal("100000"):
        return IncidentSeverity.major
    if (
        vehicle_condition(fields.get("tractor_condition"))
        is VehicleCondition.total_loss
    ):
        return IncidentSeverity.major
    return IncidentSeverity.moderate


#: Severity ordered worst-last, so a later reading can be compared to the one
#: on file. The enum itself is unordered; relying on declaration order would
#: break silently the day a member is inserted in the middle.
_SEVERITY_RANK: dict[IncidentSeverity, int] = {
    IncidentSeverity.minor: 0,
    IncidentSeverity.moderate: 1,
    IncidentSeverity.major: 2,
    IncidentSeverity.critical: 3,
}


def escalate_severity(incident: Incident, candidate: IncidentSeverity) -> bool:
    """Raise the incident's severity to *candidate*, never lower it.

    The one column that is worth revising after the fact. Everything else here
    fills blanks, because a later message is a worse witness — but severity is
    not a description of the scene, it is a statement of how bad this got, and
    that genuinely changes when the follow-up says the other driver was taken
    to hospital. Lowering is still refused: the first report is the one written
    at the roadside, and an insurer's calmer summary is not grounds to
    downgrade a crash somebody already flagged.
    """
    current = _SEVERITY_RANK.get(incident.severity, 0)
    if _SEVERITY_RANK.get(candidate, 0) <= current:
        return False
    incident.severity = candidate
    return True


# ──────────────────────────────────────────────
# Applying it all to the incident
# ──────────────────────────────────────────────


def apply_incident_details(incident: Incident, fields: dict) -> list[str]:
    """Fill everything the message knows and the incident does not.

    Returns the names of the columns that changed, for the timeline entry — a
    follow-up that adds the location of a crash we only had a date for is worth
    saying out loud, and an empty list is what tells the caller not to bother
    writing to the database at all.

    Never overwrites. See the module docstring for why that is not negotiable.
    """
    changed: list[str] = []

    def fill(attr: str, value, limit: int | None = None) -> None:
        if value is None or getattr(incident, attr, None) is not None:
            return
        # ``type(value) is str`` rather than isinstance: the condition columns
        # hold ``CIEnum`` members, which ARE strs, and trimming one returns a
        # plain string that no longer compares as the enum it came from.
        if type(value) is str:
            value = value.strip()
            if not value:
                return
            if limit:
                value = value[:limit]
        setattr(incident, attr, value)
        changed.append(attr)

    fill("location", fields.get("location"), 500)
    fill("city", fields.get("city"), 100)
    fill("state", normalize_state(fields.get("state")), 50)
    fill("zipcode", fields.get("zipcode"), 20)

    fill("cargo_type", cargo_type(fields), 200)
    fill("cargo_condition", vehicle_condition(fields.get("cargo_condition")))
    fill("cargo_owner_name", fields.get("cargo_owner_name"), 200)
    fill("cargo_owner_email", fields.get("cargo_owner_email"), 255)
    fill("cargo_owner_phone", fields.get("cargo_owner_phone"), 50)
    if incident.cargo_owner_name and not incident.describe_cargo_owner:
        # The flag is what makes the drawer show the owner block at all, so a
        # name captured without it is a name nobody ever sees.
        incident.describe_cargo_owner = True
        changed.append("describe_cargo_owner")

    fill("driver_condition", driver_condition(fields.get("driver_condition")))
    fill("co_driver_condition", driver_condition(fields.get("co_driver_condition")))

    return changed


def cargo_type(fields: dict) -> str | None:
    """What was on board, defaulting a confirmed-but-unnamed load.

    ``cargo_present`` is the answer to "was it loaded"; ``cargo_type`` is the
    answer to "with what". A report that gives the first without the second is
    the common case for a driver's own account, and leaving the incident blank
    there loses the one fact that decides whether a cargo claim is coming.
    """
    named = str(fields.get("cargo_type") or "").strip()
    if named:
        return named
    if fields.get("cargo_present") is True:
        return CARGO_TYPE_UNSPECIFIED
    # Damage stated against freight nobody named is still freight.
    if vehicle_condition(fields.get("cargo_condition")) is not None:
        return CARGO_TYPE_UNSPECIFIED
    return None


def other_participant_from(
    fields: dict, *, incident_id: int
) -> IncidentOtherParticipant | None:
    """The non-company party the message describes, if it describes one.

    Requires a description: a bare condition with nothing it belongs to would
    put an empty row on the incident's Other Participants list, which reads as
    "somebody else was involved and we know nothing about them" — worse than
    the honest blank.
    """
    description = str(fields.get("other_party_description") or "").strip()
    if not description:
        return None
    owner_name = str(fields.get("other_party_owner_name") or "").strip() or None
    return IncidentOtherParticipant(
        incident_id=incident_id,
        asset_description=description,
        condition=other_participant_condition(fields.get("other_party_condition")),
        describe_owner=owner_name is not None,
        owner_name=owner_name[:200] if owner_name else None,
        owner_email=_clip(fields.get("other_party_owner_email"), 255),
        owner_phone=_clip(fields.get("other_party_owner_phone"), 50),
    )


def _clip(value, limit: int) -> str | None:
    text = str(value or "").strip()
    return text[:limit] if text else None
