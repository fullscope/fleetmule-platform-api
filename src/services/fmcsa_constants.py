"""
FMCSA Lookup Constants

Centralized lookup tables and helper functions for decoding FMCSA data:
- BASIC category IDs → human-readable category names
- Violation codes → human-readable descriptions (49 CFR Parts 382-397)
- Crash condition numeric codes → human-readable strings
- Small unit/facility maps
"""

# ---------------------------------------------------------------------------
# BASIC Category Map
# ---------------------------------------------------------------------------

BASIC_CATEGORY_MAP: dict[str, str] = {
    # Core BASIC categories (1-7)
    "1": "Unsafe Driving",
    "2": "Hours-of-Service Compliance",
    "3": "Driver Fitness",
    "4": "Controlled Substances/Alcohol",
    "5": "Vehicle Maintenance",
    "6": "Hazardous Materials Compliance",
    "7": "Crash Indicator",
    # Sub-categories (8-15) — mapped to their parent BASIC
    "8": "Driver Fitness",
    "9": "Driver Fitness",
    "10": "Driver Fitness",
    "11": "Hours-of-Service Compliance",
    "12": "Unsafe Driving",  # State/Local violations (Part 392.2 with SLL prefixes)
    "13": "Unsafe Driving",
    "14": "Unsafe Driving",  # Operating violations
    "15": "Unsafe Driving",
    # Extended vehicle maintenance categories (16-30)
    "16": "Vehicle Maintenance",
    "17": "Vehicle Maintenance",
    "18": "Vehicle Maintenance",
    "19": "Vehicle Maintenance",
    "20": "Vehicle Maintenance",
    "21": "Vehicle Maintenance",
    "22": "Vehicle Maintenance",
    "23": "Vehicle Maintenance",
    "24": "Vehicle Maintenance",
    "25": "Vehicle Maintenance",
    "26": "Vehicle Maintenance",
    "27": "Vehicle Maintenance",
    "28": "Vehicle Maintenance",
    "29": "Vehicle Maintenance",
    "30": "Vehicle Maintenance",
    # Additional categories found in real FMCSA data
    "50": "Hours-of-Service Compliance",  # ELD-related
    "51": "General/Other",  # Part 390/392 miscellaneous
    "54": "Driver Fitness",  # Language/qualification issues
}

# ---------------------------------------------------------------------------
# Violation Code Descriptions (49 CFR Parts 382-397)
# ---------------------------------------------------------------------------

VIOLATION_CODE_DESCRIPTIONS: dict[str, str] = {
    # ------------------------------------------------------------------
    # Part 382 — Controlled Substances and Alcohol Use and Testing
    # ------------------------------------------------------------------
    "382.101": "Employer failing to implement a drug and alcohol testing program",
    "382.115": "Failing to implement drug/alcohol testing program",
    "382.201": "Driver using alcohol while performing safety-sensitive function",
    "382.205": "Driver using alcohol within 4 hours of performing safety-sensitive function",
    "382.207": "Driver refusing to submit to alcohol test",
    "382.215": "Driver with alcohol concentration of 0.02 or greater on duty",
    "382.301": "Pre-employment drug testing not completed",
    "382.301C": "Operating without pre-employment testing",
    "382.303": "Post-accident drug/alcohol testing not completed",
    "382.305": "Failing to implement random testing program",
    "382.309": "Reasonable suspicion testing not performed",
    "382.401": "Employer failing to maintain records of drug/alcohol program",
    "382.601": "Employer not providing educational materials to drivers",
    # ------------------------------------------------------------------
    # Part 383 — Commercial Driver's License Standards
    # ------------------------------------------------------------------
    "383.23": "Operating a CMV without a valid CDL",
    "383.37A": "Driver operating CMV while CDL is revoked/suspended/cancelled",
    "383.51": "Driver violating CDL out-of-service order",
    "383.71": "Driver failing to notify employer of traffic conviction",
    "383.71A": "Driver failing to notify state of serious traffic violation",
    "383.91": "Driver operating CMV in wrong CDL class",
    "383.93": "Driver operating CMV without required CDL endorsement",
    "383.95": "Driver operating CMV in violation of CDL restriction",
    "383.110": "CDL holder violating hazmat requirements",
    "383.111": "Failing to have required knowledge for CDL",
    # ------------------------------------------------------------------
    # Part 390 — Federal Motor Carrier Safety Regulations — General
    # ------------------------------------------------------------------
    "390.3F": "Failure to comply with applicable regulations",
    "390.5": "Using or permitting use of CMV operated in violation of regulations",
    "390.11": "Motor carrier failing to require driver to comply with regulations",
    "390.13": "Aiding or abetting violation of Federal Motor Carrier Safety Regulations",
    "390.15": "Failing to furnish records or information to authorized personnel",
    "390.19A": "Motor carrier failed to file MCS-150",
    "390.21": "CMV not marked with required information",
    "390.21TE-LCMVINFO": "Leased CMV not marked with required carrier information",
    "390.25": "Failing to display required identification markings",
    "390.29": "Failing to establish and maintain principal place of business",
    "390.35A": "Making fraudulent/false entry on record",
    "390.39": "Alteration, removal, or destruction of required records",
    "390.40": "Failing to retain required documents",
    "390.47": "Failing to maintain accident register",
    "390.401": "Failing to maintain drug and alcohol testing records",
    # ------------------------------------------------------------------
    # Part 391 — Qualifications of Drivers
    # ------------------------------------------------------------------
    "391.11": "Driver not qualified to operate CMV",
    "391.11B2": "Driver failing to meet minimum age requirement",
    "391.11B2-Q": "Driver cannot read and speak English sufficiently",
    "391.11B3": "Driver not physically qualified",
    "391.11B4": "Driver not able to determine safe speeds",
    "391.11B7": "Driver lacking valid CDL",
    "391.13": "Driving CMV when declared medically unfit",
    "391.15": "Driver disqualified from operating CMV",
    "391.15A": "Motor carrier using disqualified driver",
    "391.21": "Failing to have driver complete application form",
    "391.23": "Motor carrier failing to investigate driver's background",
    "391.25": "Annual driving record review not completed",
    "391.27": "Annual driver record inquiry not made to licensing state",
    "391.31": "Road test not administered or equivalent not accepted",
    "391.33": "Equivalent of road test not accepted",
    "391.41A": "Driver not in possession of medical certificate",
    "391.41B": "Driver failing to meet physical qualifications",
    "391.43": "Medical exam not performed by certified medical examiner",
    "391.45": "Medical certificate expired or not in driver's possession",
    "391.49": "Driver operating under alternative physical qualification standards",
    "391.51": "Failing to maintain driver qualification file",
    "391.53": "Failing to maintain controlled substances/alcohol testing records",
    "391.55": "Failing to maintain longer combination vehicle driver training records",
    "391.63": "New entrant not obtaining medical certificate",
    "391.67": "Farm vehicle driver not meeting qualification requirements",
    # ------------------------------------------------------------------
    # Part 392 — Driving of Commercial Motor Vehicles
    # ------------------------------------------------------------------
    "392.2": "Operating CMV not in accordance with laws",
    "392.2-SLSD": "State/Local Laws - Speeding",
    "392.2-SLLS2": "State/Local Laws - Failure to stop at stop sign",
    "392.2-SLLTL": "State/Local Laws - Failure to obey traffic light",
    "392.2-SLLCP": "State/Local Laws - Using cell phone while driving",
    "392.2-SLLIRP": "State/Local Laws - Improper passing",
    "392.2-SLLML": "State/Local Laws - Miscellaneous moving lane violation",
    "392.2-SLLIFTA": "State/Local Laws - Following too close",
    "392.2-SLLUP": "State/Local Laws - Unsafe parking",
    "392.2-SLLRS": "State/Local Laws - Reckless/careless driving",
    "392.2FT": "Following too closely",
    "392.2SLSNC": "Seatbelt violation / no CDL required endorsement",
    "392.3": "Operating CMV while ill or fatigued",
    "392.4": "Driver under influence of drugs",
    "392.5": "Driver under influence of alcohol",
    "392.7": "CMV not in safe operating condition before starting",
    "392.9": "Driver not checking cargo securement",
    "392.9A": "Failing to secure cargo before driving",
    "392.14": "Failing to slow down or stop for hazardous conditions",
    "392.16": "Failing to use seat belt",
    "392.21": "Failing to yield right-of-way to emergency vehicle",
    "392.22": "Failing to turn on hazard lights when stopped",
    "392.25": "Improper fueling of CMV",
    "392.33": "Failing to use required lights",
    "392.40": "Driver failing to comply with traffic control devices",
    "392.60": "Unauthorized passengers in CMV",
    "392.71A": "Using hand-held mobile phone while operating CMV",
    "392.80": "Operating CMV while texting",
    # ------------------------------------------------------------------
    # Part 393 — Parts and Accessories Necessary for Safe Operation
    # ------------------------------------------------------------------
    "393.9": "Inoperative required lamps",
    "393.9A": "Inoperative required lamps",
    "393.11": "Reflectors missing or defective",
    "393.11A1-CSURR": "Clearance/side-marker lamp missing or inoperative",
    "393.13": "Lamps obscured by dirt/paint/cloud",
    "393.17": "Bulb replacement missing or incorrect",
    "393.19": "Turn signals missing or not working",
    "393.22": "Wiring/electrical connector defective",
    "393.25": "Reflective tape/sheeting missing or defective",
    "393.45": "Brake hose or tubing inadequate",
    "393.45B2-B-AIR": "Brake hose/tubing - air leak",
    "393.47": "Brake adjustments out of limits",
    "393.47D": "Brake hose/tubing chafing or kinking",
    "393.47E": "Brake hose/tubing worn or deteriorated",
    "393.48": "Brakes failing to hold vehicle or trailer",
    "393.48A-BMBCBD": "Brake - mechanical component broken or badly corroded",
    "393.49": "Single valve controlling more than one brake circuit",
    "393.51": "Brake warning device inoperative",
    "393.52": "Brake performance inadequate",
    "393.53": "Automatic brake adjuster - CMV manufactured after 10/19/1994",
    "393.53B-B": "Automatic brake adjuster - broken or missing",
    "393.55": "Windshield obstructed or defective",
    "393.55A": "Windshield cracked/discolored/obstructed",
    "393.55E": "Windshield wipers inoperative or missing",
    "393.60": "Glazing (windows) cracked or defective",
    "393.62": "Emergency exits defective or missing",
    "393.65": "Fuel system not secured",
    "393.67": "Fuel tank improperly mounted",
    "393.71": "Coupling devices defective or improperly used",
    "393.71E": "Fifth wheel locking mechanism defective",
    "393.75": "Tire defective or not meeting standards",
    "393.75A": "Tire flat or with audible air leak",
    "393.75A3": "Tire tread depth inadequate",
    "393.75A3-TAOL": "Tire - tread depth less than 2/32 inch",
    "393.75A3-TAOLTIS": "Tire - tread depth less than 2/32 inch (inside tire)",
    "393.75A4": "Tire - flat/audible air leak",
    "393.75B": "Tire with exposed ply or belt material",
    "393.75C": "Tire marked 'Not for Highway Use'",
    "393.77": "Wheel and rim defects",
    "393.86": "Rear-end protection (underride guard) missing or defective",
    "393.88": "Television receivers not allowed in view of driver",
    "393.89": "Mudflaps missing or defective",
    "393.90": "Speedometer inoperative",
    "393.93": "Seat belts defective or missing",
    "393.95": "Emergency equipment missing or defective",
    "393.95A": "No or defective emergency equipment",
    "393.100": "Brake system failure or defects",
    "393.103": "Frame cracked or defective",
    "393.104": "Frame cross-members cracked or defective",
    "393.201": "Frame or cab structurally weak or cracked",
    "393.207": "Suspension system defective",
    "393.207A": "Suspension component cracked or broken",
    "393.207A-STBW": "Suspension - broken/weakened leaf spring",
    "393.207F": "Suspension - torque arm/rod cracked or broken",
    "393.209": "Steering mechanism defective",
    "393.209A": "Steering mechanism defective",
    "393.209E-SPSLA": "Steering - power steering leak or insufficient fluid",
    # ------------------------------------------------------------------
    # Part 395 — Hours of Service of Drivers
    # ------------------------------------------------------------------
    "395.1": "Operating in violation of hours of service exemption conditions",
    "395.3": "Operating beyond maximum driving hours",
    "395.3A2": "Operating without required minimum off-duty period",
    "395.5": "Property-carrying CMV exceeding 15-hour limit",
    "395.8": "No record of duty status",
    "395.8A": "Not keeping proper record of duty status",
    "395.8D": "Driver failing to certify record of duty status",
    "395.8D11-HOSF": "Hours-of-service form incorrect (missing required field)",
    "395.8D3-HOSF": "Hours-of-service form incorrect (location entry)",
    "395.8E": "False report of duty status",
    "395.8E-HOSPD": "False report of duty status - personal conveyance misused",
    "395.8F": "Failing to retain records of duty status",
    "395.8G": "Failure to submit records of duty status to home terminal",
    "395.11": "Failing to maintain supporting documents",
    "395.13": "Driving after being declared out of service for HOS violation",
    "395.15": "Failing to use automatic on-board recording device",
    "395.16": "ELD - failure to use ELD in compliance with regulations",
    "395.22": "Motor carrier failing to require use of ELD",
    "395.22H2": "ELD not synchronized with UTC",
    "395.24": "Unassigned driving time not addressed",
    "395.24D-ELDPT": "ELD - personal conveyance or yard move misclassified",
    "395.30": "Adverse driving conditions exception misused",
    # ------------------------------------------------------------------
    # Part 396 — Inspection, Repair, and Maintenance
    # ------------------------------------------------------------------
    "396.3": "Vehicle not in safe operating condition",
    "396.3A1": "Parts/accessories not in safe operating condition",
    "396.3A1-BALAC": "Brakes - brake adjustment out of limits at carrier",
    "396.5": "Fluid leak from vehicle",
    "396.5B-L": "Oil/grease leak",
    "396.5B-W": "Water leak",
    "396.9": "Motor carrier knowingly operating vehicle in unsafe condition",
    "396.11": "Driver failing to prepare or submit vehicle inspection report",
    "396.11A": "DVIR - no report or missing information",
    "396.13": "Driver failing to sign previous inspection report",
    "396.15": "Failing to correct defects noted on inspection report",
    "396.17": "CMV failing periodic inspection",
    "396.17C-PI": "Periodic inspection not current or missing",
    "396.17D": "Annual inspection not performed",
    "396.19": "Using inspector who is not qualified",
    "396.21": "Failing to keep periodic inspection report on vehicle",
    "396.23": "Roadability inspection not performed on intermodal equipment",
    "396.25": "Failing to comply with roadability inspection requirements",
    # ------------------------------------------------------------------
    # Part 397 — Transportation of Hazardous Materials; Driving and Parking Rules
    # ------------------------------------------------------------------
    "397.1": "Motor carrier failing to instruct driver in hazmat regulations",
    "397.3": "Parking in unauthorized location while transporting explosives",
    "397.5": "Failing to attend or guard vehicle containing hazardous materials",
    "397.7": "Parking attended vehicle in unsafe location",
    "397.9": "Failing to select route avoiding tunnels/congested areas with hazmat",
    "397.11": "Failing to comply with state/local hazmat routing requirements",
    "397.13": "Smoking or carrying smoking material near fuel or explosives",
    "397.15": "Using or carrying fire-producing device near explosives",
    "397.17": "Failing to use warning devices when vehicle disabled on road",
    "397.19": "Driver of hazmat vehicle failing to possess required documents",
    "397.67": "Failing to comply with Division 1.1/1.2/1.3 explosives requirements",
    "397.75": "Failing to comply with radioactive materials route requirements",
    "397.101": "Failing to comply with hazmat routing requirements",
}


def get_violation_description(code: str) -> str | None:
    """Look up a violation description by code.

    Resolution order:
    1. Exact match in VIOLATION_CODE_DESCRIPTIONS
    2. Strip the last hyphen suffix (e.g. "392.2-SLSD" -> "392.2")
    3. Strip trailing alpha characters from the section number
       (e.g. "393.207F" -> "393.207", "391.11B3" -> "391.11")
    Returns None if no match is found.
    """
    if code in VIOLATION_CODE_DESCRIPTIONS:
        return VIOLATION_CODE_DESCRIPTIONS[code]

    # Try stripping suffix after last hyphen (e.g. "392.2-SLSD" -> "392.2")
    if "-" in code:
        base = code.rsplit("-", 1)[0]
        if base in VIOLATION_CODE_DESCRIPTIONS:
            return VIOLATION_CODE_DESCRIPTIONS[base]

    # Try removing trailing alpha suffixes from the section number
    # e.g. "393.207F" -> "393.207", "391.11B3" -> "391.11B" -> "391.11"
    parts = code.split(".")
    if len(parts) == 2:
        section = parts[1]
        while section and section[-1].isalpha():
            section = section[:-1]
        if section:
            base_code = f"{parts[0]}.{section}"
            if base_code in VIOLATION_CODE_DESCRIPTIONS:
                return VIOLATION_CODE_DESCRIPTIONS[base_code]

    return None


# ---------------------------------------------------------------------------
# Crash Condition Decoder Maps
# ---------------------------------------------------------------------------

LIGHT_CONDITION_MAP: dict[int, str] = {
    1: "Daylight",
    2: "Dark - Not Lighted",
    3: "Dark - Lighted",
    4: "Dawn",
    5: "Dusk",
    9: "Unknown",
}

WEATHER_CONDITION_MAP: dict[int, str] = {
    1: "No Adverse Conditions",
    2: "Rain",
    3: "Sleet",
    4: "Snow",
    5: "Fog/Smog/Smoke",
    6: "Crosswinds",
    7: "Blowing Sand/Snow",
    8: "Severe Crosswinds",
    9: "Other/Unknown",
    10: "Cloudy",
    11: "Clear",
}

ROAD_SURFACE_CONDITION_MAP: dict[int, str] = {
    1: "Dry",
    2: "Wet",
    3: "Snow/Slush",
    4: "Ice",
    5: "Sand/Dirt/Oil",
    6: "Water (Standing/Moving)",
    9: "Other/Unknown",
}

VEHICLE_CONFIGURATION_MAP: dict[int, str] = {
    1: "Single Unit Truck (2 axles, 6 tires)",
    2: "Single Unit Truck (3+ axles)",
    3: "Truck/Trailer",
    4: "Truck Tractor (bobtail)",
    5: "Tractor/Semi-Trailer",
    6: "Tractor/Double",
    7: "Tractor/Triple",
    8: "Tractor/Semi-Trailer",
    9: "Other",
    97: "Unknown",
}

CARGO_BODY_TYPE_MAP: dict[int, str] = {
    1: "Van/Enclosed Box",
    2: "Cargo Tank",
    3: "Flatbed",
    4: "Dump",
    5: "Concrete Mixer",
    6: "Auto Transporter",
    7: "Garbage/Refuse",
    8: "Grain/Chips/Gravel",
    9: "Pole/Log",
    10: "Intermodal Chassis",
    11: "Livestock",
    12: "Not Applicable",
    13: "Other",
    97: "Unknown",
}

GVW_RATING_MAP: dict[int, str] = {
    1: "10,001 - 26,000 lbs",
    2: "26,001+ lbs",
    3: "26,001+ lbs (combination)",
}

_CRASH_FIELD_MAPS: dict[str, dict[int, str]] = {
    "light_condition_id": LIGHT_CONDITION_MAP,
    "weather_condition_id": WEATHER_CONDITION_MAP,
    "road_surface_condition_id": ROAD_SURFACE_CONDITION_MAP,
    "vehicle_configuration_id": VEHICLE_CONFIGURATION_MAP,
    "cargo_body_type_id": CARGO_BODY_TYPE_MAP,
    "gvw_rating_id": GVW_RATING_MAP,
}


def decode_crash_condition(field: str, value: int | str | None) -> str | None:
    """Decode a numeric crash condition code to a human-readable string.

    Args:
        field: The field name key (e.g. "light_condition_id").
        value: The raw numeric or string value from the Socrata record.

    Returns:
        Human-readable string, or None if value is None.
        Falls back to "Code <N>" for valid int values with no mapping entry.
    """
    if value is None:
        return None
    try:
        int_val = int(value)
    except (ValueError, TypeError):
        return str(value)

    lookup = _CRASH_FIELD_MAPS.get(field)
    if lookup is not None:
        return lookup.get(int_val, f"Code {int_val}")
    return str(int_val)


# ---------------------------------------------------------------------------
# Small Lookup Maps
# ---------------------------------------------------------------------------

VIOLATION_UNIT_MAP: dict[str, str] = {
    "D": "Driver",
    "1": "Tractor",
    "2": "Trailer",
}

INSPECTION_FACILITY_MAP: dict[str, str] = {
    "F": "Fixed",
    "R": "Roadside",
}

# CFR parts whose violations classify as DRIVER (not VEHICLE) violations
DRIVER_CFR_PARTS: set[str] = {"391", "392", "395", "382"}
