"""Spreadsheet extraction utilities for the webchat AI assistant.

Converts xlsx/xls/csv files into LLM-readable markdown tables so that
Molly can reason about spreadsheet data. Ported from the Telegram bot
handler (fleetmule-agent-tgbot/src/handlers/main.py).
"""

from __future__ import annotations

import base64
import csv
import io

import structlog

logger = structlog.get_logger(__name__)

SPREADSHEET_MIMES: set[str] = {
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",  # .xlsx
    "application/vnd.ms-excel",  # .xls
    "text/csv",
}

MAX_EXTRACT_CHARS = 4000  # keep spreadsheet text under ~1K tokens
MAX_ROWS_PER_SHEET = 1000
MAX_SPREADSHEET_BYTES = 10 * 1024 * 1024  # 10 MB guard


def is_spreadsheet_mime(mime: str) -> bool:
    """Return True if the MIME type is a spreadsheet that needs text extraction."""
    return mime in SPREADSHEET_MIMES


def decode_data_url(url: str) -> bytes:
    """Decode a base64 data-URL to raw bytes.

    Only ``data:<mime>;base64,<data>`` format is accepted for data URLs.
    Plain base64 strings (without the ``data:`` prefix) are also accepted.

    Raises:
        ValueError: If the data URL is not base64-encoded.
    """
    if url.startswith("data:"):
        if ";base64," not in url:
            raise ValueError("Only base64-encoded data URLs are supported")
        _, encoded = url.split(";base64,", 1)
    else:
        encoded = url
    return base64.b64decode(encoded, validate=True)


def extract_spreadsheet(data: bytes, mime: str, filename: str = "spreadsheet") -> str:
    """Extract readable text from a spreadsheet or CSV file.

    Legacy ``.xls`` format (``application/vnd.ms-excel``) is not supported
    by openpyxl.  Rather than letting it fail with ``BadZipFile``, we return
    a clear message asking the user to convert.
    """
    if mime == "text/csv":
        return extract_csv(data)
    if mime == "application/vnd.ms-excel":
        return (
            f'File "{filename}" is in legacy .xls format which cannot be '
            "read directly. Please save it as .xlsx (Excel Workbook) and "
            "upload again."
        )
    return extract_xlsx(data, filename=filename)


def extract_csv(data: bytes) -> str:
    """Extract text from a CSV file."""
    text = data.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(text))
    rows = list(reader)
    if not rows:
        return "Empty CSV file."
    return format_table("CSV", rows)


def extract_xlsx(data: bytes, filename: str = "workbook.xlsx") -> str:
    """Extract text from an Excel workbook, capped at MAX_ROWS_PER_SHEET per sheet."""
    import openpyxl  # noqa: PLC0415 — lazy import to avoid load-time cost

    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    parts: list[str] = []
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            all_rows = list(ws.values)
            total_rows = len(all_rows)
            truncated = total_rows > MAX_ROWS_PER_SHEET
            rows_to_use = all_rows[:MAX_ROWS_PER_SHEET] if truncated else all_rows
            rows = [
                [str(cell) if cell is not None else "" for cell in row]
                for row in rows_to_use
            ]
            if not rows:
                parts.append(f'Sheet: "{sheet_name}" (empty)')
                continue
            sheet_text = format_table(sheet_name, rows)
            if truncated:
                logger.info(
                    "spreadsheet_truncated",
                    filename=filename,
                    sheet_name=sheet_name,
                    total_rows=total_rows,
                    extracted_rows=MAX_ROWS_PER_SHEET,
                )
                sheet_text += f"\n... [truncated — {MAX_ROWS_PER_SHEET} of {total_rows} rows shown]"
            parts.append(sheet_text)
    finally:
        wb.close()
    return "\n\n".join(parts) if parts else "Empty workbook."


def format_table(name: str, rows: list[list[str]]) -> str:
    """Format rows into a readable text table, truncating to MAX_EXTRACT_CHARS."""
    total_rows = len(rows)
    header = rows[0] if rows else []
    lines = [f'Sheet: "{name}" ({total_rows} rows)', "| " + " | ".join(header) + " |"]
    char_count = sum(len(ln) for ln in lines)
    data_rows_shown = 0
    for row in rows[1:]:
        line = "| " + " | ".join(row) + " |"
        if char_count + len(line) + 1 > MAX_EXTRACT_CHARS:
            remaining = total_rows - 1 - data_rows_shown
            if remaining > 0:
                lines.append(f"... ({remaining} more rows)")
            break
        lines.append(line)
        char_count += len(line) + 1
        data_rows_shown += 1
    return "\n".join(lines)
