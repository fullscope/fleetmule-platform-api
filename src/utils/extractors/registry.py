"""Registry mapping MIME types to ``FileExtractor`` implementations.

Consumers should treat this as the single lookup point — never instantiate
extractors directly. Adding a new file type is a two-liner: implement the
protocol in its own module and register it here.
"""

from __future__ import annotations

from src.utils.extractors.base import FileExtractor
from src.utils.extractors.csv import CsvExtractor
from src.utils.extractors.xlsx import XlsxExtractor

# Legacy ``.xls`` MIME — we don't have an extractor for it but the pipeline
# needs to recognize it so it can return a friendly "please save as .xlsx"
# message instead of falling through to the "just attach the file" branch.
LEGACY_XLS_MIME: str = "application/vnd.ms-excel"


def _build_registry() -> dict[str, FileExtractor]:
    reg: dict[str, FileExtractor] = {}
    for extractor in (CsvExtractor(), XlsxExtractor()):
        for mime in extractor.mimes:
            reg[mime] = extractor
    return reg


EXTRACTORS: dict[str, FileExtractor] = _build_registry()


def get_extractor(mime: str) -> FileExtractor | None:
    """Return the extractor for ``mime``, or ``None`` if no handler exists."""
    return EXTRACTORS.get(mime)


def is_extractable(mime: str) -> bool:
    """Return True if ``mime`` maps to an extractor or the legacy ``.xls`` handler.

    The pipeline uses this to decide whether to run its extraction path or
    let the file through as-is (images, PDFs, etc. are handled directly by
    the model).
    """
    return mime in EXTRACTORS or mime == LEGACY_XLS_MIME
