"""Excel workbook extractor (``.xlsx`` via openpyxl).

Legacy ``.xls`` files aren't handled here — the pipeline surfaces them as a
``Rejected`` outcome so users get a clear "please save as .xlsx" message.
"""

from __future__ import annotations

import io
import zipfile
from itertools import islice
from typing import ClassVar
from xml.etree import ElementTree

import structlog

from src.utils.extractors.base import ExtractResult, format_rows_as_table

logger = structlog.get_logger(__name__)

_XLSX_MIMES: frozenset[str] = frozenset(
    {"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}
)

# Per-sheet row cap — protects against pulling hundreds of thousands of rows
# into memory when someone uploads a huge workbook. Purely a memory guard;
# the pipeline handles token/char budgets separately.
_MAX_ROWS_PER_SHEET: int = 5000


# An .xlsx is a zip, and ``max_bytes`` bounds only the compressed size.
# openpyxl reads ``sharedStrings.xml`` whole even in read-only mode, so a small
# file that expands to gigabytes exhausts memory before the row cap applies
# (ENG-1041). ``zipfile`` stops each entry at its declared size, so checking
# the declared sizes bounds what is really inflated. Real workbooks compress
# XML around 10-20x; bombs run to 1000x and more.
_MAX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
_MAX_SHARED_STRINGS_BYTES = 24 * 1024 * 1024
_MAX_ENTRIES = 10_000
_MAX_ENTRY_RATIO = 150
_RATIO_CHECKED_ABOVE_BYTES = 1024 * 1024


_SHARED_STRINGS_TYPE = (
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"
)


def _shared_strings_parts(archive: zipfile.ZipFile) -> set[str]:
    """Names of the shared-strings parts, as openpyxl finds them.

    openpyxl resolves the part through ``[Content_Types].xml``, not by the
    conventional ``xl/sharedStrings.xml``, so a renamed part is still read whole.
    """
    parts = {"xl/sharedStrings.xml"}
    try:
        info = archive.getinfo("[Content_Types].xml")
        if info.file_size > 1024 * 1024:
            raise ValueError("workbook content types are too large")
        root = ElementTree.fromstring(archive.read(info))
    except (KeyError, ElementTree.ParseError):
        return parts
    for node in root:
        if node.get("ContentType") == _SHARED_STRINGS_TYPE and node.get("PartName"):
            parts.add(node.get("PartName", "").lstrip("/"))
    return parts


def _check_expansion(data: bytes) -> None:
    """Raise ``ValueError`` if the workbook would inflate past the limits."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if len(entries) > _MAX_ENTRIES:
            raise ValueError("workbook has too many parts")
        if sum(e.file_size for e in entries) > _MAX_UNCOMPRESSED_BYTES:
            raise ValueError("workbook expands past the size limit")
        shared = _shared_strings_parts(archive)
        for entry in entries:
            if entry.filename in shared and entry.file_size > _MAX_SHARED_STRINGS_BYTES:
                raise ValueError("workbook shared strings exceed the size limit")
            if (
                entry.file_size > _RATIO_CHECKED_ABOVE_BYTES
                and entry.file_size > _MAX_ENTRY_RATIO * max(entry.compress_size, 1)
            ):
                raise ValueError("workbook part is compressed beyond the ratio limit")


class XlsxExtractor:
    """Extract text from an Excel (``.xlsx``) workbook."""

    name: ClassVar[str] = "xlsx"
    mimes: ClassVar[frozenset[str]] = _XLSX_MIMES
    max_bytes: ClassVar[int] = 10 * 1024 * 1024

    def extract(self, data: bytes, filename: str) -> ExtractResult:
        import openpyxl  # noqa: PLC0415 — lazy import: heavy load-time cost

        _check_expansion(data)
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        parts: list[str] = []
        try:
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                # ``read_only=True`` streams the sheet — take one row past the
                # cap so we can detect overflow without materialising the
                # whole (potentially huge) sheet in memory.
                snapshot = list(islice(ws.values, _MAX_ROWS_PER_SHEET + 1))
                capped = len(snapshot) > _MAX_ROWS_PER_SHEET
                rows_source = snapshot[:_MAX_ROWS_PER_SHEET] if capped else snapshot
                rows = [
                    [str(cell) if cell is not None else "" for cell in row]
                    for row in rows_source
                ]
                if not rows:
                    parts.append(f'Sheet: "{sheet_name}" (empty)')
                    continue
                sheet_text = format_rows_as_table(sheet_name, rows)
                if capped:
                    logger.info(
                        "xlsx_sheet_row_capped",
                        filename=filename,
                        sheet_name=sheet_name,
                        kept_rows=_MAX_ROWS_PER_SHEET,
                    )
                    # We deliberately don't report the true row count — that
                    # would require materialising the whole sheet, which is
                    # exactly what the cap exists to prevent.
                    sheet_text += (
                        f"\n... [row cap — first {_MAX_ROWS_PER_SHEET} rows "
                        f"shown; remainder omitted]"
                    )
                parts.append(sheet_text)
        finally:
            wb.close()

        text = "\n\n".join(parts) if parts else "Empty workbook."
        return ExtractResult(text=text, extractor=self.name)
