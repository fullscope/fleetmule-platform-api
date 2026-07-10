"""Shared types + a small helper for the chat-file extractor pipeline.

The pipeline (``pipeline.extract_for_chat``) turns an attached data-URL into
one of three outcomes:

- ``Extracted`` — full extracted text fit under the char budget.
- ``Summarized`` — extracted text was too long; a summarizer condensed it.
- ``Rejected`` — the file was over the byte cap, or the extractor refused it
  (e.g. legacy ``.xls`` files that openpyxl cannot open).

Individual extractors implement the ``FileExtractor`` protocol and return
``ExtractResult`` with the *full* extracted text. Char-budget decisions
belong to the pipeline so every file type is capped consistently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Protocol


@dataclass(frozen=True)
class ExtractResult:
    """Text produced by a ``FileExtractor.extract`` call."""

    text: str
    extractor: str


class FileExtractor(Protocol):
    """Turn raw file bytes into readable text.

    Extractors are stateless and synchronous. The pipeline runs them via
    ``asyncio.to_thread`` so CPU-bound parsers (openpyxl, future PDF/DOCX
    libraries) do not stall the FastAPI event loop.
    """

    name: ClassVar[str]
    mimes: ClassVar[frozenset[str]]
    max_bytes: ClassVar[int]

    def extract(self, data: bytes, filename: str) -> ExtractResult: ...


@dataclass(frozen=True)
class ExtractBudget:
    """Size thresholds the pipeline enforces per file.

    Attributes:
        char_budget: Extracted text over this length is handed to the
            summarizer instead of passed through in full.
        summary_target_chars: Soft ceiling passed to the summarizer for the
            compressed output. Independent of ``char_budget`` because a
            small summary is desirable even from a moderately-over-budget
            source.
        hard_bytes_cap: Absolute upper bound on decoded file size. Files
            over this are rejected without decoding — protects against
            memory blow-ups from huge uploads.
    """

    char_budget: int
    summary_target_chars: int
    hard_bytes_cap: int


@dataclass(frozen=True)
class Extracted:
    """Full extracted text fit under the char budget."""

    text: str
    extractor: str
    original_chars: int


@dataclass(frozen=True)
class Summarized:
    """Pipeline summarized the extracted text down to ``summary``."""

    summary: str
    extractor: str
    original_chars: int
    summary_chars: int
    model: str


@dataclass(frozen=True)
class Rejected:
    """Pipeline refused the file — reason is user-visible."""

    reason: str
    extractor: str | None = None


type ExtractOutcome = Extracted | Summarized | Rejected


def format_rows_as_table(name: str, rows: list[list[str]]) -> str:
    """Format ``rows`` as a plain-text markdown-style table.

    The first row is treated as the header. All rows are emitted verbatim —
    the pipeline decides when a result is too long and hands off to the
    summarizer, so extractors must not truncate here.
    """
    total = len(rows)
    header = rows[0] if rows else []
    out = [f'Sheet: "{name}" ({total} rows)', "| " + " | ".join(header) + " |"]
    for row in rows[1:]:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)
