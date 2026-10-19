"""AI extraction for the Add Manual Inspection dialog's scan & auto-fill.

Reads roadside inspection reports (the Driver/Vehicle Examination Report a
state agency hands the driver) and traffic citations: one model call per
uploaded file, run concurrently, and the readings combined. The model is
asked only for what is printed; turning that into form values — which
column is the violation code, what "D" in the unit column means, a
Roman-numeral level, the BASIC and severity — is done here in code, where it
is deterministic and tested.

Runs on ``document_vision`` (through core's shared ``vision_agent``): these
documents carry a driver's name, date of birth, licence number and address,
which the data-processor policy in ``fleetmule_agents.core.model_profiles``
keeps on one provider family.
"""

from __future__ import annotations

import asyncio
import io
import math
import re
from datetime import date

import structlog
from fleetmule_core.integrations.permits.us_states import normalize_permit_state
from fleetmule_core.services import basic_measure_service
from pydantic import BaseModel, Field

from src.schemas.compliance import (
    InspectionScanResult,
    ScannedCitation,
    ScannedViolation,
)
from src.utils.us_states import US_STATE_CODES

logger = structlog.get_logger()

# A report photographed page by page, plus the tickets that go with it.
MAX_SCAN_FILES = 5
MAX_SCAN_FILE_BYTES = 10 * 1024 * 1024  # each; the same cap as the other scans
# For the whole scan: the files are read concurrently, one model call each, and
# a slow call fails the scan. The registration scan allows 60 s for one call.
SCAN_TIMEOUT_SECONDS = 90.0
# Photos narrower than this are enlarged to it before reading. Report numbers
# are small print, and at a forwarded photo's ~1000 px the model read the 8 of
# AR8040001532 as a B on most runs; at this width it read it right every time.
# It is the width core's ``preprocess_image`` already caps photos at.
READ_WIDTH_PX = 2048
# ...within two bounds, because the width alone says nothing about the height:
# a 250-byte 16x4000 PNG scaled to that width asked Pillow for 2048x512000
# (3 GB). The forwarded photos above needed about 2x; 12 MP is a 2048-wide
# page more than twice as tall as a letter page.
MAX_ENLARGE_FACTOR = 2.5
MAX_READ_PIXELS = 12_000_000

# ``lookup_appendix_a`` is public from the fleetmule-core release after v1.5.3.
# At an older pin the scan leaves BASIC and severity for the person to pick;
# scoring reads Appendix A by code either way. Delete with the pin bump.
_lookup_appendix_a = getattr(basic_measure_service, "lookup_appendix_a", None)

# Appendix A names two BASICs more briefly than FMCSA sync stores them in
# ``basic_category`` (fmcsa_constants' category map), which is also what the
# dialog's BASIC dropdown offers. The other names are the same in both.
_STORED_BASIC_NAME = {
    "HOS Compliance": "Hours-of-Service Compliance",
    "HM Compliance": "Hazardous Materials Compliance",
}

# CVSA unit type codes printed in a report's Vehicle Identification table,
# spelled the way FMCSA sync stores ``vehicle_type``. An unknown code is kept
# as printed.
_UNIT_TYPE_NAMES = {
    "TT": "Truck Tractor",
    "ST": "Semi-Trailer",
    "FT": "Full Trailer",
}

_ROMAN_LEVELS = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}
_LEVEL_RE = re.compile(r"\b(VI|IV|V|III|II|I|[1-6])\b", re.IGNORECASE)
# A federal violation code as reports print it: "393.75A3-TAOLTIS", "392.2",
# "395.8(e)(1)". A state statute ("14600(a) CVC", "40-6-241(c)(1)") is not one.
_CFR_CODE_RE = re.compile(r"^\d{3}\.\d+[A-Za-z0-9().\-]*$")
_VIN_RE = re.compile(r"^[A-HJ-NPR-Z0-9]{17}$")
# ``violation_code`` is VARCHAR(20) on ``fmcsa_violations``.
_VIOLATION_CODE_MAX_LENGTH = 20


# ── What the model reads ─────────────────────────────────────────────────────


class ExtractedUnit(BaseModel):
    """One row of a report's Vehicle Identification table."""

    unit: str | None = Field(default=None, description="Unit column, e.g. '1'")
    unit_type: str | None = Field(
        default=None, description="Type column as printed, e.g. 'TT' or 'ST'"
    )
    make: str | None = Field(default=None, description="Make as printed, e.g. FRHT")
    vin: str | None = Field(default=None, description="VIN as printed")


class ExtractedViolation(BaseModel):
    """One row of a report's violations table, as printed."""

    vio_code: str | None = Field(
        default=None,
        description="The 'Vio Code' column exactly as printed, e.g. 393.75A3-TAOLTIS",
    )
    section: str | None = Field(
        default=None,
        description="The 'Section' column exactly as printed, e.g. 393.75(a)(3)",
    )
    unit: str | None = Field(
        default=None,
        description="The 'Unit' column: 'D' for the driver, or a vehicle unit number",
    )
    oos: bool | None = Field(
        default=None, description="True when this row's OOS column says Y"
    )
    citation_number: str | None = Field(
        default=None,
        description="The 'Citation #' column as printed, including the word WARNING",
    )
    description: str | None = Field(
        default=None,
        description=(
            "The 'Violations Discovered' text for this row in full, starting with "
            "its category heading, e.g. 'Tires - All others, leaking ...'"
        ),
    )


class ExtractedCitation(BaseModel):
    """A traffic citation / ticket / notice to appear."""

    citation_number: str | None = Field(
        default=None, description="Citation number printed on the ticket"
    )
    violation_date: date | None = Field(
        default=None, description="Date of the violation, YYYY-MM-DD"
    )
    state: str | None = Field(
        default=None, description="State that issued the citation"
    )
    statute: str | None = Field(
        default=None,
        description="The code section cited, as printed, e.g. 'VC 12500(d)'",
    )
    description: str | None = Field(
        default=None, description="The offence as written on the ticket"
    )
    court_name: str | None = Field(
        default=None, description="Court named on the ticket, if any"
    )
    court_date: date | None = Field(
        default=None,
        description=(
            "Date to appear in court or respond by, YYYY-MM-DD, whichever the "
            "ticket gives"
        ),
    )
    usdot_number: str | None = Field(
        default=None,
        description=(
            "USDOT number, if the ticket shows one (often in a box labelled "
            "'DOT' or 'CHP/DOT/PUC/ICC')"
        ),
    )


class ExtractedInspectionDocuments(BaseModel):
    """Everything read off the uploaded pages, as printed."""

    # Read first, on purpose: the model fills fields in this order, and read
    # second it copied a misread header into the caption instead of reading it.
    barcode_report_number: str | None = Field(
        default=None,
        description=(
            "Only the report number from the caption under the barcode at the "
            "foot of the report — its last item, without the USDOT number and "
            "state printed before it"
        ),
    )
    report_number: str | None = Field(
        default=None,
        description="Report Number in the report's header, e.g. CANC2K010401",
    )
    inspection_date: date | None = Field(
        default=None, description="Inspection date, YYYY-MM-DD"
    )
    state: str | None = Field(
        default=None, description="State of the agency that did the inspection"
    )
    level: str | None = Field(
        default=None,
        description="Inspection level exactly as printed, e.g. 'I - Full' or 'III'",
    )
    usdot_number: str | None = Field(
        default=None, description="The motor carrier's USDOT number on the report"
    )
    hazmat: bool | None = Field(
        default=None,
        description=(
            "True only if the report shows hazardous materials were transported "
            "or an HM inspection type other than None"
        ),
    )
    units: list[ExtractedUnit] = Field(default_factory=list)
    violations: list[ExtractedViolation] = Field(default_factory=list)
    citations: list[ExtractedCitation] = Field(default_factory=list)
    quality_issues: list[str] = Field(
        default_factory=list,
        description="Problems reading the pages: blur, glare, cut-off text",
    )
    confidence_score: float = Field(
        default=0.0, description="Overall confidence in the reading, 0.0-1.0"
    )


_PROMPT = """
This file is a page (or pages) of a US roadside inspection report
(Driver/Vehicle Examination Report, often from the FMCSA SafeSpect or a state
system), a traffic citation / ticket / notice to appear, or both — a ticket is
sometimes photographed lying on its report. Read everything on it.

From an inspection report:
- barcode_report_number first: the caption printed under the barcode at the
  foot of the page, which is set in a plain typeface. Then report_number from
  the header, read on its own — do not copy the caption into it. Read both
  character by character: report numbers mix letters and digits
  (CANC2K010401, NY8L46000109), so do not turn a digit into a similar letter
  (3 and J, 8 and B, 0 and O).
- inspection_date, the state of the inspecting agency, the level exactly as
  printed, the motor carrier's USDOT number, and whether hazardous materials
  were involved.
- units: every row of the Vehicle Identification table.
- violations: every row of the violations table, reading each column exactly
  as printed. Keep the Vio Code and the Section separate. Some states print
  extra columns (a Type column of F or S between Section and Unit, Verify,
  Crash); line each value up with its own header. A row's description may
  wrap over several lines; join them.
- oos: copy the row's OOS column. Y means out of service even where the
  notes say the driver or vehicle was allowed to continue.

From a citation / ticket: one entry in citations per citation number, with
the offence and code section it cites, the violation date, the issuing
state, the court and the date to appear or respond by. Some tickets print
the violation date in separate Month / Day / Year boxes (e.g. "Upon Month May
(Day) 5 (Year) 2026"); put them together. A ticket on its own is
not an inspection report: leave report_number, barcode_report_number, units
and violations empty for it. Its number is its citation_number, and the
offences it lists belong in that citation, not in violations.

Rules:
- Copy values exactly as printed. Do not translate codes or expand
  abbreviations. Do not guess: leave a field null if it is not printed or
  cannot be read.
- Dates are written month first (MM/DD/YYYY) on US documents.
- List problems that made any part hard to read in quality_issues.
- Set confidence_score to your overall confidence in the reading (0.0-1.0).
"""


def enlarged_size(width: int, height: int) -> tuple[int, int] | None:
    """The size to enlarge a photo to before reading, or None to leave it.

    Toward ``READ_WIDTH_PX``, but never more than ``MAX_ENLARGE_FACTOR`` times
    and never past ``MAX_READ_PIXELS``, whatever the photo's shape.
    """
    if width <= 0 or height <= 0:
        return None
    factor = min(
        READ_WIDTH_PX / width,
        MAX_ENLARGE_FACTOR,
        (MAX_READ_PIXELS / (width * height)) ** 0.5,
    )
    if factor <= 1:
        return None
    # Rounded down, past float noise: 1012 * (2048 / 1012) is 2047.9999...
    return math.floor(width * factor + 1e-6), math.floor(height * factor + 1e-6)


def prepare_for_reading(file: bytes) -> bytes:
    """Core's preprocessing, then a small photo enlarged (``enlarged_size``).

    Synchronous and CPU-bound: run it off the event loop.
    """
    from fleetmule_core.services.docs.documents import preprocess_image
    from PIL import Image, UnidentifiedImageError

    prepared = preprocess_image(file)
    if prepared.startswith(b"%PDF"):
        return prepared
    try:
        image = Image.open(io.BytesIO(prepared))
        size = enlarged_size(image.width, image.height)
        if size is None:
            return prepared
        enlarged = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
        # What preprocess_image could not open goes on as it was, as it does there.
        return prepared
    out = io.BytesIO()
    enlarged.save(out, format="JPEG", quality=92)
    return out.getvalue()


async def extract_inspection_documents(
    files: list[bytes],
) -> ExtractedInspectionDocuments:
    """Read every uploaded file, each in its own model call, and combine them.

    One call per file, not one over all of them: given a report and its ticket
    together, the model read both worse than either alone (a VIN dropped, codes
    taken from the wrong column, a citation number misread). The calls run
    concurrently, so several files cost little more time than one.
    """
    readings = await asyncio.gather(*(_read_file(f) for f in files))
    return combine_readings(list(readings))


async def _read_file(file: bytes) -> ExtractedInspectionDocuments:
    from fleetmule_core.agents.vision_agent import vision_agent
    from pydantic_ai import BinaryContent

    media_type = "application/pdf" if file.startswith(b"%PDF") else "image/jpeg"
    result = await vision_agent.run(
        [_PROMPT, BinaryContent(data=file, media_type=media_type)],
        output_type=ExtractedInspectionDocuments,
    )
    return result.output


def combine_readings(
    readings: list[ExtractedInspectionDocuments],
) -> ExtractedInspectionDocuments:
    """One reading from several files: the pages of a report and its tickets.

    Header fields come from the first file that has them, reports before
    anything else: a ticket uploaded first would otherwise date, place and
    attribute the inspection, and nothing tells the model to leave those
    empty for a ticket (a report's later pages carry none). Rows and tickets
    are collected from all files in upload order, a row read twice kept once.
    Files naming two different reports are combined all the same, and the
    person is told to scan one report at a time.
    """
    if len(readings) == 1:
        return readings[0]

    reports_first = sorted(readings, key=lambda r: _report_number_of(r) is None)

    def first(field: str):
        return next(
            (getattr(r, field) for r in reports_first if getattr(r, field) is not None),
            None,
        )

    def unique(rows: list) -> list:
        seen: list = []
        for row in rows:
            if row not in seen:
                seen.append(row)
        return seen

    report_numbers = unique(
        [number for r in readings if (number := _report_number_of(r))]
    )
    quality_issues = [issue for r in readings for issue in r.quality_issues]
    if len(report_numbers) > 1:
        quality_issues.insert(
            0,
            f"These files hold more than one report ({', '.join(report_numbers)}) "
            "— scan one report at a time",
        )
    hazmat = [r.hazmat for r in readings if r.hazmat is not None]

    return ExtractedInspectionDocuments(
        report_number=first("report_number"),
        barcode_report_number=first("barcode_report_number"),
        inspection_date=first("inspection_date"),
        state=first("state"),
        level=first("level"),
        usdot_number=first("usdot_number"),
        hazmat=any(hazmat) if hazmat else None,
        units=unique([u for r in readings for u in r.units]),
        violations=unique([v for r in readings for v in r.violations]),
        citations=unique([c for r in readings for c in r.citations]),
        quality_issues=quality_issues,
        # As sure as its least legible file.
        confidence_score=min(r.confidence_score for r in readings),
    )


# ── Turning it into form values ──────────────────────────────────────────────


def _text(value: str | None) -> str | None:
    """Trim a value read off the page; nothing legible reads as None."""
    cleaned = " ".join((value or "").split())
    return cleaned or None


def _state(value: str | None) -> str | None:
    """Two-letter state, or None for anything that does not resolve to one.

    Membership, not shape: ``normalize_permit_state`` hands an unrecognised
    value back cleaned (``"ZZ"`` stays ``"ZZ"``), so a two-letter answer
    proves nothing. The report-number check leans on this too.
    """
    code = normalize_permit_state(value)
    return code if code in US_STATE_CODES else None


def _digits(value: str | None) -> str | None:
    return "".join(ch for ch in (value or "") if ch.isdigit()) or None


def _level(printed: str | None) -> tuple[int | None, str | None]:
    """``"I - Full"`` → ``(1, "Full")``; ``"III"`` → ``(3, None)``."""
    text = _text(printed)
    if not text:
        return None, None
    match = _LEVEL_RE.search(text)
    if not match:
        return None, None
    token = match.group(1).upper()
    level = int(token) if token.isdigit() else _ROMAN_LEVELS[token]
    rest = text[match.end() :].strip(" -–:")
    return level, rest or None


def _vin(value: str | None) -> str | None:
    """A VIN that can be one. A misread prefilled is worse than an empty field."""
    vin = "".join((value or "").split()).upper()
    return vin if _VIN_RE.match(vin) else None


def _violation_code(row: ExtractedViolation) -> str | None:
    """The code FMCSA sync would store for this row.

    Sync stores the report's Vio Code (``395.8A1-HOSP``), which is also the
    most specific key into Appendix A. Some reports put a state statute in that
    column (California's ``14600(a) CVC``) with the federal section beside it,
    and then the section is the code.
    """
    for candidate in (row.vio_code, row.section):
        code = "".join((candidate or "").split())
        if _CFR_CODE_RE.match(code) and len(code) <= _VIOLATION_CODE_MAX_LENGTH:
            return code
    return None


def _citation_number(value: str | None) -> str | None:
    """A citation number has digits in it; ``WARNING`` is not one."""
    text = _text(value)
    return text if text and any(ch.isdigit() for ch in text) else None


def _basic_and_severity(code: str | None) -> tuple[str | None, int | None]:
    if not code or _lookup_appendix_a is None:
        return None, None
    basic, severity = _lookup_appendix_a(code)
    if basic is None:
        return None, None
    return _STORED_BASIC_NAME.get(basic, basic), severity


def _violation(row: ExtractedViolation) -> ScannedViolation:
    code = _violation_code(row)
    basic, severity = _basic_and_severity(code)
    unit = (_text(row.unit) or "").upper()
    if unit == "D":
        violation_type, unit_number = "driver", None
    elif unit.isdigit():
        violation_type, unit_number = "vehicle", unit
    else:
        violation_type, unit_number = None, None
    return ScannedViolation(
        violation_code=code,
        violation_description=_text(row.description),
        violation_type=violation_type,
        unit_number=unit_number,
        oos_status=bool(row.oos),
        citation_number=_citation_number(row.citation_number),
        basic_category=basic,
        severity=severity,
    )


def _citation(row: ExtractedCitation) -> ScannedCitation:
    return ScannedCitation(
        citation_number=_text(row.citation_number),
        violation_date=row.violation_date,
        state=_state(row.state),
        statute=_text(row.statute),
        description=_text(row.description),
        court_name=_text(row.court_name),
        court_date=row.court_date,
    )


def _report_number_reading(value: str | None, *, caption: bool = False) -> str | None:
    """A report number as read, or None for anything that cannot be one.

    Every FMCSA report number starts with the inspecting state's code
    (``CANC2K010401``, ``NY8L46000109``), which is what turns away a ticket's
    citation number read as one (``01Q20003K``). The barcode caption prints the
    USDOT number, state and report number, and the model sometimes hands back
    all three, so a caption gives up its last item only.
    """
    tokens = (value or "").upper().split()
    if not tokens:
        return None
    number = tokens[-1] if caption else "".join(tokens)
    if len(number) < 8 or not number.isalnum() or not _state(number[:2]):
        return None
    return number


def _report_number_of(reading: ExtractedInspectionDocuments) -> str | None:
    """The report number a reading names, if it names one that can be."""
    return _report_number_reading(
        reading.barcode_report_number, caption=True
    ) or _report_number_reading(reading.report_number)


def _report_number(
    extracted: ExtractedInspectionDocuments,
) -> tuple[str | None, str | None]:
    """The report number, and a note for the person when its two printings disagree.

    It is the key FMCSA sync de-duplicates on, so a misread one becomes a second
    copy of the inspection once the real one syncs. Reports print it twice, in
    the header and under the barcode; the caption is set in a plainer face and
    survives a faded header (``ID3193006787`` read as ``IDJ193006787``), so it
    wins a disagreement, which is still put in front of the person.
    """
    header = _report_number_reading(extracted.report_number)
    caption = _report_number_reading(extracted.barcode_report_number, caption=True)
    if header and caption and header != caption:
        return caption, (
            f"Report number reads {header} at the top and {caption} under the "
            "barcode — check it against the paper"
        )
    return caption or header, None


def _power_unit(units: list[ExtractedUnit]) -> ExtractedUnit | None:
    """Unit 1 — the power unit the form's VIN and make describe."""
    for unit in units:
        if _text(unit.unit) == "1":
            return unit
    return units[0] if units else None


def build_scan_result(
    extracted: ExtractedInspectionDocuments,
    *,
    carrier_usdot: str | None,
) -> InspectionScanResult:
    """Form values from what was read. Pure: no I/O, no model call."""
    # A row with neither code nor section is no violation-table row: it is
    # how a ticket's own offence line comes back when read as one.
    rows = [r for r in extracted.violations if _text(r.vio_code) or _text(r.section)]
    violations = [_violation(row) for row in rows]
    report_number, report_number_issue = _report_number(extracted)
    level, level_description = _level(extracted.level)
    power_unit = _power_unit(extracted.units)
    unit_type = _text(power_unit.unit_type) if power_unit else None

    scanned_usdot = _digits(extracted.usdot_number) or next(
        (_digits(c.usdot_number) for c in extracted.citations if c.usdot_number),
        None,
    )
    carrier_digits = _digits(carrier_usdot)

    # The report's own OOS flags are its violations': a vehicle is out of
    # service because one of its violations put it there.
    has_report = bool(report_number or rows)
    oos_driver = any(v.oos_status and v.violation_type == "driver" for v in violations)
    oos_vehicle = any(
        v.oos_status and v.violation_type == "vehicle" for v in violations
    )

    return InspectionScanResult(
        report_number=report_number,
        inspection_date=extracted.inspection_date,
        # A report number starts with its state's code, so it stands in for
        # a state that was not read.
        state=_state(extracted.state)
        or (_state(report_number[:2]) if report_number else None),
        level=level,
        level_description=level_description,
        vin=_vin(power_unit.vin) if power_unit else None,
        vehicle_make=_text(power_unit.make) if power_unit else None,
        vehicle_type=_UNIT_TYPE_NAMES.get((unit_type or "").upper(), unit_type),
        oos_driver=oos_driver if has_report else None,
        oos_vehicle=oos_vehicle if has_report else None,
        hazmat=extracted.hazmat,
        violations=violations,
        citations=[_citation(row) for row in extracted.citations],
        usdot_number=scanned_usdot,
        usdot_mismatch=bool(
            scanned_usdot and carrier_digits and scanned_usdot != carrier_digits
        ),
        quality_issues=[
            q
            for q in (
                report_number_issue,
                *(_text(i) for i in extracted.quality_issues),
            )
            if q
        ],
        confidence_score=extracted.confidence_score,
    )
