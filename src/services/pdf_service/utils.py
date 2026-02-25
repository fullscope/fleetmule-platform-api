"""PDF utility functions and helpers."""

import html
from datetime import date, datetime

from reportlab.platypus import Table, TableStyle


def escape_for_pdf(text: str) -> str:
    """Escape text for safe rendering in ReportLab paragraphs."""
    if not text:
        return text
    # Convert to string if not already
    text = str(text)
    # Remove or escape problematic HTML/XML characters
    text = html.escape(text)
    return text


def format_field_label(key: str) -> str:
    """Convert snake_case to Title Case with special-cases lookup."""
    special_cases = {
        "ssn": "SSN",
        "dot_medical_expiration": "DOT Medical Expiration",
        "fmcsr": "FMCSR",
        "cmv": "CMV",
        "cdl": "CDL",
        "twic": "TWIC",
        "dob": "Date of Birth",
    }

    if key.lower() in special_cases:
        return special_cases[key.lower()]

    # Convert snake_case to Title Case
    return key.replace("_", " ").title()


def format_value(v) -> str:
    """Convert values to display strings."""
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if isinstance(v, datetime):
        # Format datetime as "Jan 15, 2025 14:32 UTC"
        return v.strftime("%b %d, %Y %H:%M UTC")
    if isinstance(v, date):
        # Format date as "Jan 15, 2025"
        return v.strftime("%b %d, %Y")

    return str(v)


def build_header_table(data: list[tuple], styles: dict, col_widths: list) -> Table:
    """
    Build a header/candidate summary table with distinct styling.
    Features a light blue background with darker borders.

    Args:
        data: List of (label, value) tuples
        styles: Dict with 'label' and 'value' ParagraphStyle objects
        col_widths: List of column widths (e.g., [1.5 * inch, 4.0 * inch])

    Returns:
        Configured Table object
    """
    from reportlab.lib.colors import HexColor
    from reportlab.platypus import Paragraph

    # Convert data to table format with Paragraph objects
    table_data = [
        [
            Paragraph(escape_for_pdf(str(label)), styles.get("label")),
            Paragraph(escape_for_pdf(str(value)), styles.get("value")),
        ]
        for label, value in data
    ]

    table = Table(table_data, colWidths=col_widths, hAlign="LEFT")

    # Apply header-specific styling
    header_bg = HexColor("#eff6ff")  # Light blue background
    border_color = HexColor("#3b82f6")  # Blue border

    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                # Light blue background for all rows
                ("BACKGROUND", (0, 0), (-1, -1), header_bg),
                # Blue borders around all cells
                ("GRID", (0, 0), (-1, -1), 1, border_color),
            ]
        )
    )

    return table


def build_list_item_table(data: list[tuple], styles: dict, col_widths: list) -> Table:
    """
    Build a list item table with distinct styling for numbered items.
    Features a light gray background to distinguish from regular sections.

    Args:
        data: List of (label, value) tuples
        styles: Dict with 'label' and 'value' ParagraphStyle objects
        col_widths: List of column widths (e.g., [1.5 * inch, 4.0 * inch])

    Returns:
        Configured Table object
    """
    from reportlab.lib.colors import HexColor
    from reportlab.platypus import Paragraph

    # Convert data to table format with Paragraph objects
    table_data = [
        [
            Paragraph(escape_for_pdf(str(label)), styles.get("label")),
            Paragraph(escape_for_pdf(str(value)), styles.get("value")),
        ]
        for label, value in data
    ]

    table = Table(table_data, colWidths=col_widths, hAlign="LEFT")

    # Apply list item styling
    list_bg = HexColor("#f3f4f6")  # Light gray background
    border_color = HexColor("#9ca3af")  # Gray border

    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                # Light gray background for all rows
                ("BACKGROUND", (0, 0), (-1, -1), list_bg),
                # Gray border around the item
                ("GRID", (0, 0), (-1, -1), 0.5, border_color),
            ]
        )
    )

    return table


def build_two_col_table(data: list[tuple], styles: dict, col_widths: list) -> Table:
    """
    Build a standard label/value Table with alternating row backgrounds.

    Args:
        data: List of (label, value) tuples
        styles: Dict with 'label' and 'value' ParagraphStyle objects
        col_widths: List of column widths (e.g., [1.5 * inch, 4.0 * inch])

    Returns:
        Configured Table object
    """
    from reportlab.lib.colors import HexColor
    from reportlab.platypus import Paragraph

    # Convert data to table format with Paragraph objects
    # Escape all text to prevent markup injection or parsing issues
    table_data = [
        [
            Paragraph(escape_for_pdf(str(label)), styles.get("label")),
            Paragraph(escape_for_pdf(str(value)), styles.get("value")),
        ]
        for label, value in data
    ]

    table = Table(table_data, colWidths=col_widths, hAlign="LEFT")

    # Apply alternating row backgrounds
    white = HexColor("#ffffff")
    dark_gray = HexColor("#d6d6d6")

    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                (
                    "ROWBACKGROUNDS",
                    (0, 0),
                    (-1, -1),
                    [white, dark_gray],
                ),
            ]
        )
    )

    return table
