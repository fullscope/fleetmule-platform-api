"""Unit tests for the ``src.utils.extractors`` package.

Covers:

- Individual extractors (``xlsx``, ``csv``) — produce full text, no
  per-format character cap.
- Registry routing by MIME type.
- ``pipeline.extract_for_chat`` outcomes: Extracted, Summarized, Rejected.
- Narration callback firing at the right steps.
- CPU-bound extraction runs via ``asyncio.to_thread`` (event-loop regression).
"""

from __future__ import annotations

import asyncio
import base64
import io
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import openpyxl
import pytest

from src.utils.extractors import (
    EXTRACTORS,
    ExtractBudget,
    Extracted,
    Rejected,
    Summarized,
    decode_data_url,
    extract_for_chat,
    get_extractor,
    is_extractable,
)
from src.utils.extractors.csv import CsvExtractor
from src.utils.extractors.registry import LEGACY_XLS_MIME
from src.utils.extractors.xlsx import _MAX_ROWS_PER_SHEET, XlsxExtractor

_XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _build_xlsx(num_data_rows: int, num_sheets: int = 1) -> bytes:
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


def _b64_data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def _budget(
    *,
    char_budget: int = 40_000,
    summary_target_chars: int = 4_000,
    hard_bytes_cap: int = 10 * 1024 * 1024,
) -> ExtractBudget:
    """Test helper with the same defaults as ``CHAT_EXTRACT_BUDGET_CHARS``."""
    return ExtractBudget(
        char_budget=char_budget,
        summary_target_chars=summary_target_chars,
        hard_bytes_cap=hard_bytes_cap,
    )


def _large_csv_payload() -> bytes:
    """~128 KB CSV — comfortably above the 64 KB narration floor."""
    return ("a,b\n" + "cell_x,cell_y\n" * 8000).encode()


# ── Individual extractors ────────────────────────────────────────────────────


class TestCsvExtractor:
    def test_basic_csv(self) -> None:
        data = b"Name,Age\nAlice,30\nBob,25\n"
        result = CsvExtractor().extract(data, "people.csv")
        assert "| Name | Age |" in result.text
        assert "Alice" in result.text
        assert result.extractor == "csv"

    def test_empty_csv(self) -> None:
        result = CsvExtractor().extract(b"", "empty.csv")
        assert "Empty CSV" in result.text

    def test_csv_emits_full_content_no_char_cap(self) -> None:
        """Pipeline owns char-budget; extractor must not truncate."""
        lines = ["col1,col2"]
        for i in range(500):
            lines.append(f"val_{i:03d},data_{i:03d}")
        result = CsvExtractor().extract("\n".join(lines).encode(), "big.csv")
        assert "val_000" in result.text
        assert "val_499" in result.text
        assert "more rows" not in result.text  # no legacy truncation marker


class TestXlsxExtractor:
    def test_basic_extraction(self) -> None:
        result = XlsxExtractor().extract(_build_xlsx(3), "test.xlsx")
        assert 'Sheet: "Sheet1"' in result.text
        assert "| Name | Value | Notes |" in result.text
        assert "item_0" in result.text
        assert result.extractor == "xlsx"

    def test_multiple_sheets(self) -> None:
        result = XlsxExtractor().extract(_build_xlsx(5, num_sheets=3), "multi.xlsx")
        assert "Sheet1" in result.text
        assert "Sheet2" in result.text
        assert "Sheet3" in result.text

    def test_row_cap_streams_and_truncates_without_materialising_full_sheet(
        self,
    ) -> None:
        """A workbook past the per-sheet row cap must be streamed, not fully
        materialised. We check the surfaced row-cap marker and confirm the
        beyond-cap rows are absent from the output.
        """
        result = XlsxExtractor().extract(
            _build_xlsx(_MAX_ROWS_PER_SHEET + 100), "huge.xlsx"
        )
        assert f"first {_MAX_ROWS_PER_SHEET} rows shown" in result.text
        # First and last kept rows are present; a beyond-cap row is not.
        assert "item_0" in result.text
        assert f"item_{_MAX_ROWS_PER_SHEET - 2}" in result.text
        assert f"item_{_MAX_ROWS_PER_SHEET + 50}" not in result.text


# ── Registry ─────────────────────────────────────────────────────────────────


class TestRegistry:
    def test_xlsx_mime_routes_to_xlsx_extractor(self) -> None:
        assert isinstance(get_extractor(_XLSX_MIME), XlsxExtractor)

    def test_csv_mime_routes_to_csv_extractor(self) -> None:
        assert isinstance(get_extractor("text/csv"), CsvExtractor)

    def test_unknown_mime_returns_none(self) -> None:
        assert get_extractor("application/octet-stream") is None

    def test_legacy_xls_is_extractable_but_no_extractor(self) -> None:
        assert is_extractable(LEGACY_XLS_MIME) is True
        assert get_extractor(LEGACY_XLS_MIME) is None

    def test_image_not_extractable(self) -> None:
        assert is_extractable("image/png") is False

    def test_registry_covers_all_declared_mimes(self) -> None:
        for extractor in (CsvExtractor(), XlsxExtractor()):
            for mime in extractor.mimes:
                assert EXTRACTORS[mime] is not None


# ── decode_data_url ─────────────────────────────────────────────────────────


class TestDecodeDataUrl:
    def test_decode_base64_data_url(self) -> None:
        original = b"hello world"
        url = _b64_data_url(original, "text/plain")
        assert decode_data_url(url) == original

    def test_non_base64_data_url_raises(self) -> None:
        with pytest.raises(ValueError, match="base64"):
            decode_data_url("data:text/plain,Hello%20World")


# ── extract_for_chat pipeline ────────────────────────────────────────────────


class TestExtractForChatPipeline:
    @pytest.mark.asyncio
    async def test_small_file_returns_extracted_outcome(self) -> None:
        url = _b64_data_url(b"A,B\n1,2\n", "text/csv")
        outcome = await extract_for_chat(
            url=url,
            mime="text/csv",
            filename="tiny.csv",
            budget=_budget(),
        )
        assert isinstance(outcome, Extracted)
        assert outcome.extractor == "csv"
        assert outcome.original_chars > 0

    @pytest.mark.asyncio
    async def test_over_budget_hits_summarizer(self) -> None:
        """Extracted text over budget must trigger summarize_document."""
        # Build a small CSV whose extracted table blows the char budget below.
        url = _b64_data_url(
            ("col1,col2\n" + "value,other\n" * 200).encode(),
            "text/csv",
        )

        fake_summary = SimpleNamespace(
            summary="COMPRESSED", model="fake-model", duration_ms=10
        )

        with patch(
            "fleetmule_agents.tools.docs.summarize_document",
            new=AsyncMock(return_value=fake_summary),
        ) as fake:
            outcome = await extract_for_chat(
                url=url,
                mime="text/csv",
                filename="big.csv",
                budget=_budget(char_budget=100, summary_target_chars=1234),
            )

        assert isinstance(outcome, Summarized)
        assert outcome.summary == "COMPRESSED"
        assert outcome.model == "fake-model"
        assert outcome.original_chars > 100
        assert outcome.summary_chars == len("COMPRESSED")
        fake.assert_awaited_once()
        # summary_target_chars from the budget flows through to the summarizer.
        assert fake.await_args.kwargs["target_chars"] == 1234

    @pytest.mark.asyncio
    async def test_question_hint_is_truncated(self) -> None:
        """Long question hints are trimmed before being forwarded on."""
        url = _b64_data_url(("a,b\n" + "x,y\n" * 200).encode(), "text/csv")
        fake_summary = SimpleNamespace(summary="S", model="m", duration_ms=1)
        with patch(
            "fleetmule_agents.tools.docs.summarize_document",
            new=AsyncMock(return_value=fake_summary),
        ) as fake:
            await extract_for_chat(
                url=url,
                mime="text/csv",
                filename="big.csv",
                budget=_budget(char_budget=100),
                question_hint="x" * 2000,
            )
        hint = fake.await_args.kwargs["question_hint"]
        assert hint is not None
        assert len(hint) <= 500

    @pytest.mark.asyncio
    async def test_over_bytes_cap_returns_rejected(self) -> None:
        # 10 KB of csv; hard cap is 1 KB → reject.
        payload = ("a,b\n" + "1,2\n" * 1000).encode()
        url = _b64_data_url(payload, "text/csv")
        outcome = await extract_for_chat(
            url=url,
            mime="text/csv",
            filename="oversize.csv",
            budget=_budget(hard_bytes_cap=1024),
        )
        assert isinstance(outcome, Rejected)
        assert "too large" in outcome.reason.lower()
        # Contract: reasons describe the fault only, never the filename —
        # callers own how the filename is displayed alongside the reason.
        assert "oversize.csv" not in outcome.reason

    @pytest.mark.asyncio
    async def test_legacy_xls_returns_rejected_with_helpful_message(self) -> None:
        url = _b64_data_url(b"fake-xls-bytes", LEGACY_XLS_MIME)
        outcome = await extract_for_chat(
            url=url,
            mime=LEGACY_XLS_MIME,
            filename="old.xls",
            budget=_budget(),
        )
        assert isinstance(outcome, Rejected)
        assert ".xlsx" in outcome.reason
        assert ".xls" in outcome.reason

    @pytest.mark.asyncio
    async def test_unknown_mime_returns_rejected(self) -> None:
        url = _b64_data_url(b"anything", "application/octet-stream")
        outcome = await extract_for_chat(
            url=url,
            mime="application/octet-stream",
            filename="mystery.bin",
            budget=_budget(),
        )
        assert isinstance(outcome, Rejected)


# ── Summarizer usage billing ────────────────────────────────────────────────


class TestSummarizerUsageBilling:
    """The summarizer's LLM tokens must land in ``usage_records`` under
    ``molly_agent`` / ``web_chat`` so they count against the carrier's
    monthly Molly credit cap. Global (carrier-less) conversations skip.
    """

    @pytest.mark.asyncio
    async def test_records_usage_when_carrier_and_tokens_present(self) -> None:
        payload = ("col1,col2\n" + "value,other\n" * 200).encode()
        url = _b64_data_url(payload, "text/csv")

        fake_summary = SimpleNamespace(
            summary="COMPRESSED",
            model="fake-model",
            duration_ms=10,
            input_tokens=1234,
            output_tokens=567,
        )
        fake_db = object()
        record_calls: list[dict[str, Any]] = []

        async def _fake_record(**kwargs: Any) -> None:
            record_calls.append(kwargs)

        with (
            patch(
                "fleetmule_agents.tools.docs.summarize_document",
                new=AsyncMock(return_value=fake_summary),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.record_usage",
                new=_fake_record,
            ),
        ):
            outcome = await extract_for_chat(
                url=url,
                mime="text/csv",
                filename="big.csv",
                budget=_budget(char_budget=100),
                db=fake_db,  # type: ignore[arg-type]
                carrier_id=42,
                user_id=7,
            )

        assert isinstance(outcome, Summarized)
        assert len(record_calls) == 1
        args = record_calls[0]
        assert args["carrier_id"] == 42
        assert args["user_id"] == 7
        assert args["category"] == "molly_agent"
        assert args["source"] == "web_chat"
        assert args["input_tokens"] == 1234
        assert args["output_tokens"] == 567
        assert args["model_spec"] == "fake-model"
        assert args["metadata"] == {"summarizer": True, "filename": "big.csv"}

    @pytest.mark.asyncio
    async def test_skips_billing_when_no_carrier(self) -> None:
        """Global conversations (client_id=None) have no carrier to bill."""
        payload = ("col1,col2\n" + "value,other\n" * 200).encode()
        url = _b64_data_url(payload, "text/csv")

        fake_summary = SimpleNamespace(
            summary="COMPRESSED",
            model="fake-model",
            duration_ms=10,
            input_tokens=1234,
            output_tokens=567,
        )
        record_mock = AsyncMock()

        with (
            patch(
                "fleetmule_agents.tools.docs.summarize_document",
                new=AsyncMock(return_value=fake_summary),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.record_usage",
                new=record_mock,
            ),
        ):
            outcome = await extract_for_chat(
                url=url,
                mime="text/csv",
                filename="big.csv",
                budget=_budget(char_budget=100),
                db=object(),  # type: ignore[arg-type]
                carrier_id=None,
                user_id=7,
            )

        assert isinstance(outcome, Summarized)
        record_mock.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_skips_billing_when_tokens_zero(self) -> None:
        """A summarizer that couldn't extract tokens shouldn't write a
        zero-credit row — the write costs a DB round-trip for no signal."""
        payload = ("col1,col2\n" + "value,other\n" * 200).encode()
        url = _b64_data_url(payload, "text/csv")

        fake_summary = SimpleNamespace(
            summary="COMPRESSED",
            model="fake-model",
            duration_ms=10,
            input_tokens=0,
            output_tokens=0,
        )
        record_mock = AsyncMock()

        with (
            patch(
                "fleetmule_agents.tools.docs.summarize_document",
                new=AsyncMock(return_value=fake_summary),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.record_usage",
                new=record_mock,
            ),
        ):
            outcome = await extract_for_chat(
                url=url,
                mime="text/csv",
                filename="big.csv",
                budget=_budget(char_budget=100),
                db=object(),  # type: ignore[arg-type]
                carrier_id=42,
                user_id=7,
            )

        assert isinstance(outcome, Summarized)
        record_mock.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_billing_failure_does_not_sink_summary(self) -> None:
        """If ``record_usage`` raises, the user still gets their summary."""
        payload = ("col1,col2\n" + "value,other\n" * 200).encode()
        url = _b64_data_url(payload, "text/csv")

        fake_summary = SimpleNamespace(
            summary="COMPRESSED",
            model="fake-model",
            duration_ms=10,
            input_tokens=100,
            output_tokens=50,
        )

        async def _boom(**kwargs: Any) -> None:
            raise RuntimeError("db down")

        with (
            patch(
                "fleetmule_agents.tools.docs.summarize_document",
                new=AsyncMock(return_value=fake_summary),
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.record_usage",
                new=_boom,
            ),
        ):
            outcome = await extract_for_chat(
                url=url,
                mime="text/csv",
                filename="big.csv",
                budget=_budget(char_budget=100),
                db=object(),  # type: ignore[arg-type]
                carrier_id=42,
                user_id=7,
            )

        assert isinstance(outcome, Summarized)
        assert outcome.summary == "COMPRESSED"


# ── Narration progress callback ──────────────────────────────────────────────


class TestNarrationCallback:
    @pytest.mark.asyncio
    async def test_reading_narration_fires_for_large_files(self) -> None:
        """Files above the narration byte threshold get a 'Reading…' event."""
        payload = _large_csv_payload()
        assert len(payload) > 64 * 1024
        url = _b64_data_url(payload, "text/csv")

        events: list[str] = []

        async def _on_progress(msg: str) -> None:
            events.append(msg)

        await extract_for_chat(
            url=url,
            mime="text/csv",
            filename="big.csv",
            budget=_budget(char_budget=10_000_000),
            on_progress=_on_progress,
        )
        assert any("Reading" in e and "big.csv" in e for e in events), events

    @pytest.mark.asyncio
    async def test_no_reading_narration_for_tiny_files(self) -> None:
        """A tiny CSV should skip the 'Reading…' event to avoid chip noise."""
        url = _b64_data_url(b"A,B\n1,2\n", "text/csv")

        events: list[str] = []

        async def _on_progress(msg: str) -> None:
            events.append(msg)

        await extract_for_chat(
            url=url,
            mime="text/csv",
            filename="tiny.csv",
            budget=_budget(),
            on_progress=_on_progress,
        )
        assert all("Reading" not in e for e in events), events

    @pytest.mark.asyncio
    async def test_summarizing_narration_fires_when_over_budget(self) -> None:
        payload = ("col1,col2\n" + "value,other\n" * 200).encode()
        url = _b64_data_url(payload, "text/csv")

        fake_summary = SimpleNamespace(
            summary="COMPRESSED", model="fake", duration_ms=1
        )
        events: list[str] = []

        async def _on_progress(msg: str) -> None:
            events.append(msg)

        with patch(
            "fleetmule_agents.tools.docs.summarize_document",
            new=AsyncMock(return_value=fake_summary),
        ):
            await extract_for_chat(
                url=url,
                mime="text/csv",
                filename="big.csv",
                budget=_budget(char_budget=100),
                on_progress=_on_progress,
            )

        assert any("Summarizing" in e and "big.csv" in e for e in events), events

    @pytest.mark.asyncio
    async def test_progress_callback_failure_swallowed(self) -> None:
        """A raising ``on_progress`` must not prevent extraction from returning."""

        async def _boom(_msg: str) -> None:
            raise RuntimeError("boom")

        url = _b64_data_url(_large_csv_payload(), "text/csv")

        outcome = await extract_for_chat(
            url=url,
            mime="text/csv",
            filename="big.csv",
            budget=_budget(char_budget=10_000_000),
            on_progress=_boom,
        )
        assert isinstance(outcome, Extracted)


# ── Regression: extractor must not block the event loop ─────────────────────


class TestEventLoopNotBlocked:
    @pytest.mark.asyncio
    async def test_extractor_runs_off_the_event_loop(self) -> None:
        """A blocking sync extract() must not delay concurrent async work.

        Simulates a slow parser with ``time.sleep`` inside the extractor's
        sync ``extract`` method. If the pipeline forgot to run it via
        ``asyncio.to_thread`` the concurrent 20ms sleep would sit behind the
        250ms extractor and the total wall time would jump from ~250ms
        (parallel) to ~500ms (serial).
        """

        original_extract = CsvExtractor.extract

        def slow_extract(self, data: bytes, filename: str) -> Any:  # type: ignore[no-untyped-def]
            time.sleep(0.25)  # sync — must run in a thread
            return original_extract(self, data, filename)

        url = _b64_data_url(b"A,B\n1,2\n", "text/csv")

        with patch.object(CsvExtractor, "extract", slow_extract):
            start = time.monotonic()
            # Concurrent async sleep — if the event loop is blocked, this
            # queues behind the extractor and the total wall time balloons.
            extract_task = extract_for_chat(
                url=url,
                mime="text/csv",
                filename="slow.csv",
                budget=_budget(),
            )
            concurrent_task = asyncio.sleep(0.05)
            outcome, _ = await asyncio.gather(extract_task, concurrent_task)
            elapsed = time.monotonic() - start

        assert isinstance(outcome, Extracted)
        # 0.25s extractor + 0.05s sleep in parallel ≈ 0.25s; serial would be
        # ≥0.30s. Cushion for CI jitter: strictly less than 0.40s.
        assert elapsed < 0.40, (
            f"Extraction serialised behind event loop: {elapsed:.3f}s"
        )
