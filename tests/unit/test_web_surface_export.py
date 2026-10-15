"""WebSurface.export_rows: a valid XLSX in the carrier's S3 prefix and one file card.

S3 is mocked; the workbook is read back with openpyxl. Fake names only.
"""

from __future__ import annotations

import io
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from openpyxl import load_workbook

from src.services.chat import web_surface
from src.services.chat.turn_recorder import _attachments
from src.services.chat.web_surface import (
    EXPORT_CARDS_KEY,
    XLSX_MIME,
    WebSurface,
)

CLIENT_ID = 77
COLUMNS = ["first_name", "status", "hired"]


@pytest.fixture
def s3(monkeypatch):
    service = MagicMock()
    service.upload_file.return_value = True
    service.get_presigned_download_url.return_value = "https://files.invalid/x?sig=1"
    monkeypatch.setattr(web_surface, "get_s3_service", lambda: service)
    return service


def _deps(**metadata):
    return SimpleNamespace(client_id=CLIENT_ID, metadata=dict(metadata))


def _rows(n=3):
    return [
        {"first_name": f"Person{i}", "status": "active", "hired": i} for i in range(n)
    ]


class TestExportRows:
    async def test_builds_a_valid_xlsx_under_the_carrier_prefix(self, s3):
        deps = _deps(conversation_id="c0ffee")
        ack = await WebSurface().export_rows(
            deps, "drivers-2026-10-13.xlsx", COLUMNS, _rows(3)
        )

        content, key, content_type = s3.upload_file.call_args.args[:3]
        assert key.startswith(f"clients/{CLIENT_ID}/chat-exports/c0ffee/")
        assert key.endswith("/drivers-2026-10-13.xlsx")
        assert content_type == XLSX_MIME
        sheet = load_workbook(io.BytesIO(content)).active
        assert [c.value for c in sheet[1]] == COLUMNS
        assert sheet.max_row == 4 and sheet["A2"].value == "Person0"
        assert ack == "Sent 'drivers-2026-10-13.xlsx' (3 rows) to the chat."

    async def test_leaves_exactly_one_file_card(self, s3):
        deps = _deps()
        await WebSurface().export_rows(deps, "drivers-2026-10-13", COLUMNS, _rows())
        assert deps.metadata[EXPORT_CARDS_KEY] == [
            {
                "filename": "drivers-2026-10-13.xlsx",
                "mime": XLSX_MIME,
                "signed_url": "https://files.invalid/x?sig=1",
            }
        ]

    async def test_cells_that_would_run_as_formulas_stay_text(self, s3):
        rows = [{"first_name": '=HYPERLINK("https://x.invalid")', "status": "-1"}]
        await WebSurface().export_rows(_deps(), "x", COLUMNS, rows)
        sheet = load_workbook(io.BytesIO(s3.upload_file.call_args.args[0])).active
        assert sheet["A2"].value.startswith("'=")
        assert sheet["B2"].value == "'-1"
        assert sheet["C2"].value in (None, "")

    async def test_filename_is_made_safe(self, s3):
        await WebSurface().export_rows(_deps(), "../a b/c\\d", COLUMNS, _rows(1))
        key = s3.upload_file.call_args.args[1]
        assert key.endswith("/a b_c_d.xlsx") or key.endswith("_a b_c_d.xlsx")
        assert ".." not in key.split("/")

    async def test_no_rows_is_an_error_sentinel(self, s3):
        ack = await WebSurface().export_rows(_deps(), "x", COLUMNS, [])
        assert ack.startswith("[ERROR:EXPORT_EMPTY]")
        s3.upload_file.assert_not_called()

    async def test_over_the_row_cap_is_refused_before_building(self, s3, monkeypatch):
        monkeypatch.setattr(web_surface, "MAX_EXPORT_ROWS", 2)
        deps = _deps()
        ack = await WebSurface().export_rows(deps, "x", COLUMNS, _rows(3))
        assert ack.startswith("[ERROR:EXPORT_TOO_LARGE]")
        s3.upload_file.assert_not_called()
        assert EXPORT_CARDS_KEY not in deps.metadata

    async def test_a_storage_failure_is_an_error_and_no_card(self, s3):
        s3.upload_file.return_value = False
        deps = _deps()
        ack = await WebSurface().export_rows(deps, "x", COLUMNS, _rows())
        assert ack.startswith("[ERROR:EXPORT_FAILED]")
        assert EXPORT_CARDS_KEY not in deps.metadata

    async def test_an_s3_exception_is_an_error_too(self, s3):
        s3.upload_file.side_effect = RuntimeError("boom")
        ack = await WebSurface().export_rows(_deps(), "x", COLUMNS, _rows())
        assert ack.startswith("[ERROR:EXPORT_FAILED]")

    async def test_without_a_company_nothing_is_stored(self, s3):
        deps = SimpleNamespace(client_id=None, metadata={})
        ack = await WebSurface().export_rows(deps, "x", COLUMNS, _rows())
        assert ack.startswith("[ERROR:EXPORT_FAILED]")
        s3.upload_file.assert_not_called()


class TestRecorderKeepsTheExportCard:
    def test_the_card_is_stored_once_beside_streamed_cards(self):
        card = {
            "filename": "drivers.xlsx",
            "mime": XLSX_MIME,
            "signed_url": "https://files.invalid/x?sig=1",
        }
        cards = SimpleNamespace(
            file_cards=[card],
            action_cards=[],
            carrier_switches=[],
            guides=[],
        )
        stored = _attachments(cards, None, [card, dict(card)])
        files = [a for a in stored if "url" in a]
        assert files == [
            {
                "filename": "drivers.xlsx",
                "mediaType": XLSX_MIME,
                "url": "https://files.invalid/x?sig=1",
            }
        ]

    def test_an_export_card_alone_is_stored(self):
        card = {"filename": "a.xlsx", "mime": XLSX_MIME, "signed_url": "https://u"}
        cards = SimpleNamespace(
            file_cards=[], action_cards=[], carrier_switches=[], guides=[]
        )
        stored = _attachments(cards, "run-1", [card])
        assert stored[0]["filename"] == "a.xlsx"
        assert stored[-1]["run_id"] == "run-1"
