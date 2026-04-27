"""Unit tests for spreadsheet extraction utilities."""

import base64
import io

import openpyxl
import pytest

from src.utils.spreadsheet import (
    MAX_ROWS_PER_SHEET,
    decode_data_url,
    extract_csv,
    extract_spreadsheet,
    extract_xlsx,
    is_spreadsheet_mime,
)


def _build_xlsx(num_data_rows: int, num_sheets: int = 1) -> bytes:
    """Build an in-memory xlsx with a header row plus *num_data_rows* data rows."""
    wb = openpyxl.Workbook()
    for i in range(num_sheets):
        if i == 0:
            ws = wb.active
            ws.title = "Sheet1"
        else:
            ws = wb.create_sheet(title=f"Sheet{i + 1}")
        ws.append(["Name", "Value", "Notes"])
        for j in range(num_data_rows):
            ws.append([f"item_{j}", j, f"note_{j}"])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


class TestExtractXlsx:
    def test_basic_extraction(self) -> None:
        data = _build_xlsx(3)
        result = extract_xlsx(data, filename="test.xlsx")
        assert 'Sheet: "Sheet1"' in result
        assert "| Name | Value | Notes |" in result
        assert "item_0" in result
        assert "item_2" in result

    def test_truncation_at_1000_rows(self) -> None:
        data = _build_xlsx(2000)
        result = extract_xlsx(data, filename="big.xlsx")
        total_rows_in_sheet = 2001  # header + 2000 data rows
        expected_suffix = f"... [truncated — {MAX_ROWS_PER_SHEET} of {total_rows_in_sheet} rows shown]"
        assert expected_suffix in result

    def test_no_truncation_under_limit(self) -> None:
        data = _build_xlsx(50)
        result = extract_xlsx(data, filename="small.xlsx")
        assert "truncated" not in result

    def test_empty_workbook(self) -> None:
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Empty"
        # No data appended
        buf = io.BytesIO()
        wb.save(buf)
        result = extract_xlsx(buf.getvalue())
        assert "empty" in result.lower()

    def test_multiple_sheets(self) -> None:
        data = _build_xlsx(5, num_sheets=3)
        result = extract_xlsx(data)
        assert "Sheet1" in result
        assert "Sheet2" in result
        assert "Sheet3" in result


class TestExtractCsv:
    def test_basic_csv(self) -> None:
        csv_data = b"Name,Age,City\nAlice,30,NYC\nBob,25,LA\n"
        result = extract_csv(csv_data)
        assert "| Name | Age | City |" in result
        assert "Alice" in result
        assert "Bob" in result

    def test_empty_csv(self) -> None:
        result = extract_csv(b"")
        assert "Empty CSV" in result

    def test_many_rows_csv(self) -> None:
        lines = ["col1,col2"]
        for i in range(200):
            lines.append(f"val_{i},data_{i}")
        csv_data = "\n".join(lines).encode()
        result = extract_csv(csv_data)
        assert "col1" in result
        assert "val_0" in result
        # Verify truncation fires (200 rows * ~20 chars > 4000 char budget)
        assert "more rows" in result


class TestIsSpreadsheetMime:
    def test_xlsx_mime(self) -> None:
        assert is_spreadsheet_mime(
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    def test_xls_mime(self) -> None:
        assert is_spreadsheet_mime("application/vnd.ms-excel")

    def test_csv_mime(self) -> None:
        assert is_spreadsheet_mime("text/csv")

    def test_pdf_not_spreadsheet(self) -> None:
        assert not is_spreadsheet_mime("application/pdf")

    def test_image_not_spreadsheet(self) -> None:
        assert not is_spreadsheet_mime("image/png")


class TestDecodeDataUrl:
    def test_decode_base64_data_url(self) -> None:
        original = b"hello world"
        encoded = base64.b64encode(original).decode()
        url = f"data:text/plain;base64,{encoded}"
        assert decode_data_url(url) == original

    def test_decode_xlsx_data_url(self) -> None:
        xlsx_data = _build_xlsx(2)
        encoded = base64.b64encode(xlsx_data).decode()
        url = f"data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{encoded}"
        result = decode_data_url(url)
        assert result == xlsx_data

    def test_decode_non_base64_data_url_raises(self) -> None:
        """Non-base64 data URLs (plain text) must be rejected."""
        with pytest.raises(ValueError, match="base64"):
            decode_data_url("data:text/plain,Hello%20World")

    def test_decode_malformed_data_url_raises(self) -> None:
        """data URL missing the comma separator must raise."""
        with pytest.raises(ValueError, match="base64"):
            decode_data_url("data:text/csv;base64")


class TestExtractSpreadsheet:
    def test_routes_csv(self) -> None:
        csv_data = b"A,B\n1,2\n"
        result = extract_spreadsheet(csv_data, "text/csv")
        assert "| A | B |" in result

    def test_routes_xlsx(self) -> None:
        data = _build_xlsx(3)
        result = extract_spreadsheet(
            data,
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "test.xlsx",
        )
        assert "item_0" in result

    def test_xls_returns_conversion_message(self) -> None:
        """Legacy .xls MIME returns a user-friendly conversion message."""
        result = extract_spreadsheet(
            b"fake-xls-data", "application/vnd.ms-excel", "old.xls"
        )
        assert ".xls" in result
        assert ".xlsx" in result
        assert "legacy" in result.lower()
