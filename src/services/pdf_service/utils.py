"""PDF utility functions (thin shim — logic lives in fleetmule_core.services.docs.pdf.utils)."""

from fleetmule_core.services.docs.pdf.utils import (  # noqa: F401
    build_header_table,
    build_list_item_table,
    build_two_col_table,
    escape_for_pdf,
    format_field_label,
    format_value,
)

__all__ = [
    "build_header_table",
    "build_list_item_table",
    "build_two_col_table",
    "escape_for_pdf",
    "format_field_label",
    "format_value",
]
