"""CSV file extractor."""

from __future__ import annotations

import csv
import io
from typing import ClassVar

from src.utils.extractors.base import ExtractResult, format_rows_as_table

_CSV_MIMES: frozenset[str] = frozenset({"text/csv"})


class CsvExtractor:
    """Turn a CSV file into a readable markdown-style table."""

    name: ClassVar[str] = "csv"
    mimes: ClassVar[frozenset[str]] = _CSV_MIMES
    max_bytes: ClassVar[int] = 10 * 1024 * 1024

    def extract(self, data: bytes, filename: str) -> ExtractResult:
        text = data.decode("utf-8", errors="replace")
        rows = list(csv.reader(io.StringIO(text)))
        if not rows:
            return ExtractResult(text="Empty CSV file.", extractor=self.name)
        return ExtractResult(
            text=format_rows_as_table("CSV", rows),
            extractor=self.name,
        )
