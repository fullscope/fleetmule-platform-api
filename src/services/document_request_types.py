"""The document types a document request names, in the form they are filed under.

The web's Request documents dialog sends ids (``cdl``, ``medical_card``, …);
the driver's slots are named by the required-document types (``CDL Front``,
``Medical card``, …). A request is created with the slot names, but rows
written before that carry the ids, and anybody can type a type by hand — so
every reader canonicalises again rather than trusting what the row holds:
the request route when it stores, and the public upload page when it lists,
matches and gates (``endpoints/public.py``).

A key is compared after :func:`normalise_type_key`: lowercased, with runs of
spaces, hyphens and underscores collapsed to one ``_``. That is what lets
"Drug Test", "W-9", "Medical Card" and "medical-card" reach their alias, and
what lets an upload of "cdl front" answer a request for "CDL Front".
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from fleetmule_core.constants.required_documents import (
    APPLICATION_DOC_TYPE_MAP,
    CDL_BACK_DOC_TYPE,
    CDL_FRONT_DOC_TYPE,
    MVR_REPORT_DOC_TYPE,
    PSP_REPORT_DOC_TYPE,
)

# The driver slot a medical card is filed under. Core names no constant for
# it; the scan route files under the same string.
MEDICAL_CARD_DOC_TYPE = "Medical card"

_SEPARATORS = re.compile(r"[\s_-]+")


def normalise_type_key(value: str) -> str:
    """Lowercase, separators collapsed to ``_``, no leading or trailing one."""
    return _SEPARATORS.sub("_", (value or "").strip().lower()).strip("_")


# The dialog's ids (and the spellings people type for them) as the slot names
# they are filed under, keyed by ``normalise_type_key``. A CDL is two slots.
REQUEST_TYPE_ALIASES: dict[str, tuple[str, ...]] = {
    "cdl": (CDL_FRONT_DOC_TYPE, CDL_BACK_DOC_TYPE),
    "medical_card": (MEDICAL_CARD_DOC_TYPE,),
    "mvr": (MVR_REPORT_DOC_TYPE,),
    "w9": ("W-9 tax form",),
    "w_9": ("W-9 tax form",),
    "road_test": ("Road Test Certificate",),
    "drug_test": ("Pre-employment drug test results",),
    "psp": (PSP_REPORT_DOC_TYPE,),
}


def canonical_request_types(document_types: Iterable[str] | None) -> list[str]:
    """Map dialog ids to slot names, keeping order and dropping repeats.

    Anything that is not a known id — a type typed by hand, or a slot name
    already — passes through unchanged (trimmed). Blank and non-string entries
    are dropped.
    """
    out: list[str] = []
    seen: set[str] = set()
    for raw in document_types or []:
        if not isinstance(raw, str) or not raw.strip():
            continue
        names = REQUEST_TYPE_ALIASES.get(normalise_type_key(raw), (raw.strip(),))
        for name in names:
            key = normalise_type_key(name)
            if key not in seen:
                seen.add(key)
                out.append(name)
    return out


def request_type_key(document_type: str) -> str:
    """The comparable form of one requested or uploaded type.

    An alias naming a single slot is that slot (``medical_card`` is "Medical
    card"); ``cdl`` names two, so an upload typed ``cdl`` answers neither side
    and keeps its own key. The application form's codes (``clearinghouse_query``)
    are mapped the way ``_store_application_document`` files them.
    """
    raw = (document_type or "").strip()
    names = REQUEST_TYPE_ALIASES.get(normalise_type_key(raw))
    if names is not None and len(names) == 1:
        raw = names[0]
    else:
        raw = APPLICATION_DOC_TYPE_MAP.get(raw.lower(), raw)
    return normalise_type_key(raw)


def filed_type(document_type: str) -> str:
    """The type an uploaded document is stored under.

    An alias naming a single slot is stored as that slot (``medical_card`` →
    "Medical card"), so the upload fills the driver's slot instead of landing
    in "Other" under the raw id. ``cdl`` names two slots and is kept as sent;
    the application form's codes go through ``APPLICATION_DOC_TYPE_MAP`` as
    before, and anything else passes through unchanged.
    """
    names = REQUEST_TYPE_ALIASES.get(normalise_type_key(document_type))
    if names is not None and len(names) == 1:
        return names[0]
    return APPLICATION_DOC_TYPE_MAP.get(document_type, document_type)
