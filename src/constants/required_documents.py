"""Default required document types by entity type.

Global DOT/FMCSA regulatory defaults.  Clients can override these
per entity type via client settings; these serve as the fallback.
"""

_DEFAULT_DRIVER_CANDIDATE_DOCS: list[str] = [
    "CDL Front",
    "CDL Back",
    "Medical card",
    "FMCSA National Registry",
    "Pre-hire MVR report",
    "PSP report",
    "Clearinghouse pre-employment query result",
    "Pre-employment drug test results",
    "W-9 tax form",
    "MVR consent form",
    "PSP consent form",
    "Pre-employment verification",
    "Driver application for employment",
    "Contracts and/or lease agreements",
    "OA Enrollment Wesco",
    "Road Test Certificate",
]

DEFAULT_REQUIRED_DOCUMENTS: dict[str, list[str]] = {
    "carrier": [
        "FMCSA operating authority (MC and USDOT)",
        "UCR registration confirmation",
    ],
    "driver": _DEFAULT_DRIVER_CANDIDATE_DOCS,
    "candidate": _DEFAULT_DRIVER_CANDIDATE_DOCS,
    "vehicle": [
        "Vehicle title or bill of sale",
        "Auto liability insurance certificate",
        "Physical damage insurance certificate",
        "Cargo insurance certificate",
        "Lease agreement",
        "IRP apportioned registration cab card",
        "IFTA license and decals",
        "Annual vehicle inspection certificate",
        "ELD operator manual",
        "Clean air emissions certificate",
        "New Mexico weight-distance tax permit",
        "Oregon weight-mile tax permit",
        "New York highway use tax permit",
        "Kentucky weight-distance tax permit",
        "Connecticut carrier tax permit",
    ],
}
