"""Unit tests for the SSE streaming helper in ``src.routes.chat``.

Covers:

* Instant-ack (SSE-comment frame emitted before the model call)
* Idle keepalive frames (SSE comments emitted when the producer stalls)
* Sync-IO offload for spreadsheet extraction
* Client-disconnect cancellation path
* Narration wiring via v5 ``data-narration`` UIMessageStream chunks

These tests mock at the ``VercelAIAdapter`` boundary so no real LLM / MCP
calls happen. They exercise the actual ``_build_streaming_response`` function
(unlike ``tests/integration/test_chat.py`` which mocks the whole helper).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import openpyxl
import pytest
from fleetmule_core.services.chat.chat_service import PreparedRun

from src.routes import chat as chat_route
from src.routes.chat import (
    _HEARTBEAT_FRAME,
    _INSTANT_ACK_FRAME,
    FilePartInput,
    _build_streaming_response,
    _decode_and_extract_spreadsheet,
)


def _fake_prepared_run() -> PreparedRun:
    return PreparedRun(
        iter_message="Hello",
        pydantic_history=[],
        platform_deps=MagicMock(),
        orchestrator=MagicMock(),
        run_model=MagicMock(),
        conversation_id=uuid.uuid4(),
    )


def _install_vercel_adapter_mock(chunks: list[str] | None = None) -> MagicMock:
    """Patch ``VercelAIAdapter`` so its ``encode_stream`` yields ``chunks``.

    Returns the ``VercelAIAdapter`` class mock so the caller can add extra
    assertions if needed. Callers use this via ``with`` because it patches
    an import path that's resolved lazily inside ``_build_streaming_response``.
    """
    chunks = chunks or []

    async def _encode_stream(*_a, **_kw):
        for c in chunks:
            yield c

    event_stream = MagicMock()
    event_stream.transform_stream = MagicMock(return_value=MagicMock())
    event_stream.encode_stream = _encode_stream

    adapter_instance = MagicMock()
    adapter_instance.build_event_stream = MagicMock(return_value=event_stream)
    adapter_instance.run_stream_native = MagicMock(return_value=MagicMock())

    adapter_cls = MagicMock(return_value=adapter_instance)
    return adapter_cls


async def _drain(response, limit: int = 200) -> list[bytes]:
    """Drain a ``StreamingResponse.body_iterator`` up to ``limit`` chunks."""
    out: list[bytes] = []
    async for chunk in response.body_iterator:  # type: ignore[attr-defined]
        out.append(chunk if isinstance(chunk, bytes) else chunk.encode())
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------------------
# Sync-IO offload
# ---------------------------------------------------------------------------


class TestDecodeAndExtractSpreadsheet:
    """The helper wraps ``decode_data_url`` + ``extract_spreadsheet`` so both
    live in the same thread-pool hop (see chat.py::_decode_and_extract_spreadsheet)."""

    def test_extracts_csv_from_data_url(self) -> None:
        csv_bytes = b"name,age\nAlice,30\nBob,25\n"
        data_url = "data:text/csv;base64," + base64.b64encode(csv_bytes).decode()
        result = _decode_and_extract_spreadsheet(data_url, "text/csv", "people.csv")
        assert "Alice" in result
        assert "Bob" in result

    def test_extracts_xlsx_from_data_url(self) -> None:
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Data"
        ws.append(["Header"])
        ws.append(["Value"])
        buf = io.BytesIO()
        wb.save(buf)
        data_url = (
            "data:application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet;base64," + base64.b64encode(buf.getvalue()).decode()
        )
        result = _decode_and_extract_spreadsheet(
            data_url,
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "book.xlsx",
        )
        assert 'Sheet: "Data"' in result
        assert "Value" in result


class TestSpreadsheetOffload:
    """The spreadsheet extraction path must run off-loop via ``asyncio.to_thread``
    so a large upload on one conversation doesn't stall concurrent chats on
    the same worker."""

    async def test_extract_call_offloaded_to_thread(self) -> None:
        """Assert ``_decode_and_extract_spreadsheet`` is invoked via
        ``asyncio.to_thread`` (i.e. from a worker thread, not the loop)."""
        recorded: dict[str, Any] = {}

        original = asyncio.to_thread

        async def _tracking_to_thread(func, /, *args, **kwargs):
            recorded["called"] = True
            recorded["func"] = func
            recorded["args"] = args
            return await original(func, *args, **kwargs)

        # Small valid CSV data-URL so the extraction actually runs.
        csv_bytes = b"a,b\n1,2\n"
        data_url = "data:text/csv;base64," + base64.b64encode(csv_bytes).decode()
        file_part = FilePartInput(
            mediaType="text/csv", filename="tiny.csv", url=data_url
        )

        db = MagicMock()
        service = MagicMock()
        service.persist_result = AsyncMock()
        service.persist_error_tombstone = AsyncMock()

        adapter_cls = _install_vercel_adapter_mock(
            chunks=['data: {"type":"text-delta","id":"1","delta":"ok"}\n\n']
        )

        with (
            patch("asyncio.to_thread", new=_tracking_to_thread),
            patch("pydantic_ai.ui.vercel_ai.VercelAIAdapter", new=adapter_cls),
        ):
            response = _build_streaming_response(
                db, service, _fake_prepared_run(), file_parts=[file_part]
            )
            await _drain(response)

        assert recorded.get("called") is True
        assert recorded["func"] is _decode_and_extract_spreadsheet


# ---------------------------------------------------------------------------
# Instant-ack + keepalive
# ---------------------------------------------------------------------------


class TestInstantAckAndKeepalive:
    async def test_first_frame_is_instant_ack_sse_comment(self) -> None:
        """The producer emits an SSE comment before touching the model.

        Comment lines are ignored by ``EventSourceParserStream`` per the SSE
        spec, so this flushes the wire without producing any parseable event
        on the client.
        """
        db = MagicMock()
        service = MagicMock()
        service.persist_result = AsyncMock()
        service.persist_error_tombstone = AsyncMock()

        real_chunk = 'data: {"type":"text-delta","id":"1","delta":"hi"}\n\n'
        adapter_cls = _install_vercel_adapter_mock(chunks=[real_chunk])

        with patch("pydantic_ai.ui.vercel_ai.VercelAIAdapter", new=adapter_cls):
            response = _build_streaming_response(
                db, service, _fake_prepared_run(), file_parts=None
            )
            frames = await _drain(response)

        assert frames, "expected at least one frame"
        # SSE comment starts with `:` — universally ignored by SSE parsers.
        assert frames[0] == _INSTANT_ACK_FRAME.encode()
        assert frames[0].startswith(b":")
        # Real model frame arrives strictly AFTER the instant-ack.
        assert real_chunk.encode() in frames[1:]

    async def test_keepalive_frames_emitted_when_producer_idle(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When the model stalls, the consumer emits SSE-comment keepalives
        at the configured cadence."""
        # Shrink the keepalive interval for the test.
        monkeypatch.setattr(chat_route, "_KEEPALIVE_INTERVAL_SECONDS", 0.05)

        stall_event = asyncio.Event()

        async def _slow_encode_stream(*_a, **_kw):
            # Yield nothing until released — simulates model stalling.
            await stall_event.wait()
            yield 'data: {"type":"text-delta","id":"1","delta":"done"}\n\n'

        event_stream = MagicMock()
        event_stream.transform_stream = MagicMock(return_value=MagicMock())
        event_stream.encode_stream = _slow_encode_stream

        adapter_instance = MagicMock()
        adapter_instance.build_event_stream = MagicMock(return_value=event_stream)
        adapter_instance.run_stream_native = MagicMock(return_value=MagicMock())
        adapter_cls = MagicMock(return_value=adapter_instance)

        db = MagicMock()
        service = MagicMock()
        service.persist_result = AsyncMock()
        service.persist_error_tombstone = AsyncMock()

        with patch("pydantic_ai.ui.vercel_ai.VercelAIAdapter", new=adapter_cls):
            response = _build_streaming_response(
                db, service, _fake_prepared_run(), file_parts=None
            )
            body_iter = response.body_iterator  # type: ignore[attr-defined]

            # First frame: instant-ack.
            first = await asyncio.wait_for(body_iter.__anext__(), timeout=1.0)
            assert first in (_INSTANT_ACK_FRAME, _INSTANT_ACK_FRAME.encode())

            # Next few frames: keepalives from consumer-side timeout.
            keepalives_seen = 0
            for _ in range(3):
                frame = await asyncio.wait_for(body_iter.__anext__(), timeout=1.0)
                assert frame in (_HEARTBEAT_FRAME, _HEARTBEAT_FRAME.encode())
                keepalives_seen += 1
            assert keepalives_seen >= 3

            # Release the producer so the generator can drain and close cleanly.
            stall_event.set()
            # Consume the rest without asserting order.
            async for _chunk in body_iter:
                pass


# ---------------------------------------------------------------------------
# Narration wiring (progress_callback → data-narration chunks)
# ---------------------------------------------------------------------------


def _parse_sse_data_lines(frames: list[bytes]) -> list[dict[str, Any]]:
    """Return the JSON payload of every ``data:`` line across ``frames``."""
    out: list[dict[str, Any]] = []
    for f in frames:
        for line in f.split(b"\n"):
            if line.startswith(b"data: "):
                out.append(json.loads(line[len(b"data: ") :]))
    return out


class TestNarrationCallbackWiring:
    """When ``run.platform_deps.progress_callback`` is unset, the streaming
    helper installs its own callback that emits Vercel AI v5 UIMessageStream
    ``data-narration`` chunks."""

    async def test_callback_installed_when_none(self) -> None:
        """Fresh PreparedRun has ``progress_callback=None`` — the route wires
        the narration emitter into it."""
        db = MagicMock()
        service = MagicMock()
        service.persist_result = AsyncMock()
        service.persist_error_tombstone = AsyncMock()

        run = _fake_prepared_run()

        # Use a simple object so we can observe attribute assignment (MagicMock
        # would silently accept any set).
        class _Deps:
            progress_callback = None

        run.platform_deps = _Deps()

        adapter_cls = _install_vercel_adapter_mock(
            chunks=['data: {"type":"text-delta","id":"1","delta":"ok"}\n\n']
        )
        with patch("pydantic_ai.ui.vercel_ai.VercelAIAdapter", new=adapter_cls):
            response = _build_streaming_response(db, service, run, file_parts=None)
            await _drain(response)

        assert callable(run.platform_deps.progress_callback), (
            "expected narration callback wired on PlatformDeps"
        )

    async def test_existing_progress_callback_is_preserved(self) -> None:
        """A caller that pre-installs its own ``progress_callback`` on
        PlatformDeps keeps it — the streaming helper never overwrites a
        non-None callback (documented "future caller may install its own"
        contract in ``_build_streaming_response``). Mirrors the real
        ``PlatformDeps`` dataclass instance, where ``progress_callback`` is
        an instance attribute (no descriptor binding), not a class attribute."""
        db = MagicMock()
        service = MagicMock()
        service.persist_result = AsyncMock()
        service.persist_error_tombstone = AsyncMock()

        async def _pre_installed(_text: str) -> None:
            pass

        class _Deps:
            progress_callback = None

        deps = _Deps()
        deps.progress_callback = _pre_installed  # instance attr, not class attr
        run = _fake_prepared_run()
        run.platform_deps = deps

        adapter_cls = _install_vercel_adapter_mock(
            chunks=['data: {"type":"text-delta","id":"1","delta":"ok"}\n\n']
        )
        with patch("pydantic_ai.ui.vercel_ai.VercelAIAdapter", new=adapter_cls):
            response = _build_streaming_response(db, service, run, file_parts=None)
            await _drain(response)

        assert run.platform_deps.progress_callback is _pre_installed, (
            "expected pre-installed callback to remain, not to be overwritten"
        )

    async def test_callback_emits_data_narration_chunk(self) -> None:
        """The callback pushes a v5 ``data-narration`` UIMessageStream chunk."""
        db = MagicMock()
        service = MagicMock()
        service.persist_result = AsyncMock()
        service.persist_error_tombstone = AsyncMock()

        captured: dict[str, Any] = {}

        class _Deps:
            progress_callback = None

        run = _fake_prepared_run()
        run.platform_deps = _Deps()

        async def _record_chunks(*_a, **_kw):
            # Give the wiring code time to install the callback, then invoke
            # it so the frame lands in the queue for us to observe.
            await asyncio.sleep(0)
            cb = run.platform_deps.progress_callback
            captured["cb"] = cb
            await cb("Let me check the drivers list…")
            yield 'data: {"type":"text-delta","id":"1","delta":"done"}\n\n'

        event_stream = MagicMock()
        event_stream.transform_stream = MagicMock(return_value=MagicMock())
        event_stream.encode_stream = _record_chunks

        adapter_instance = MagicMock()
        adapter_instance.build_event_stream = MagicMock(return_value=event_stream)
        adapter_instance.run_stream_native = MagicMock(return_value=MagicMock())
        adapter_cls = MagicMock(return_value=adapter_instance)

        with patch("pydantic_ai.ui.vercel_ai.VercelAIAdapter", new=adapter_cls):
            response = _build_streaming_response(db, service, run, file_parts=None)
            frames = await _drain(response)

        assert captured.get("cb") is not None
        payloads = _parse_sse_data_lines(frames)
        narration = next(p for p in payloads if p.get("type") == "data-narration")
        assert narration == {
            "type": "data-narration",
            "data": {"text": "Let me check the drivers list…"},
            "transient": True,
        }

    async def test_narration_frame_uses_raw_utf8_not_escaped(self) -> None:
        """Unicode characters (ellipsis, emoji, accented driver names) travel
        as raw UTF-8 in the JSON payload — smaller frames and readable in
        devtools / tcpdump. Guards against ``ensure_ascii=True`` regression."""
        db = MagicMock()
        service = MagicMock()
        service.persist_result = AsyncMock()
        service.persist_error_tombstone = AsyncMock()

        class _Deps:
            progress_callback = None

        run = _fake_prepared_run()
        run.platform_deps = _Deps()

        async def _record_chunks(*_a, **_kw):
            await asyncio.sleep(0)
            await run.platform_deps.progress_callback("García — 3 étapes…")
            yield 'data: {"type":"text-delta","id":"1","delta":"done"}\n\n'

        event_stream = MagicMock()
        event_stream.transform_stream = MagicMock(return_value=MagicMock())
        event_stream.encode_stream = _record_chunks
        adapter_instance = MagicMock()
        adapter_instance.build_event_stream = MagicMock(return_value=event_stream)
        adapter_instance.run_stream_native = MagicMock(return_value=MagicMock())
        adapter_cls = MagicMock(return_value=adapter_instance)

        with patch("pydantic_ai.ui.vercel_ai.VercelAIAdapter", new=adapter_cls):
            response = _build_streaming_response(db, service, run, file_parts=None)
            frames = await _drain(response)

        raw_narration_line = next(f for f in frames if b"data-narration" in f)
        # Raw UTF-8: the actual bytes for U+2026 (…), U+00ED (í), U+00E9 (é),
        # NOT the \\u2026 escape sequence json.dumps produces by default.
        assert "…".encode() in raw_narration_line
        assert "García".encode() in raw_narration_line
        assert b"\\u2026" not in raw_narration_line
        assert b"\\u00ed" not in raw_narration_line

    async def test_narration_dedupes_repeated_truncated_snippets(self) -> None:
        """Once accumulated text exceeds the truncation cap, fm-agents keeps
        streaming a growing string but every frame truncates to the same
        snippet. The emitter must skip repeats so we don't ship kilobytes
        of identical frames."""
        db = MagicMock()
        service = MagicMock()
        service.persist_result = AsyncMock()
        service.persist_error_tombstone = AsyncMock()

        class _Deps:
            progress_callback = None

        run = _fake_prepared_run()
        run.platform_deps = _Deps()

        # Two calls that both truncate to the same 400-char snippet.
        long_a = "x" * (chat_route._NARRATION_MAX_CHARS + 5)
        long_b = "x" * (chat_route._NARRATION_MAX_CHARS + 15)

        async def _record_chunks(*_a, **_kw):
            await asyncio.sleep(0)
            await run.platform_deps.progress_callback(long_a)
            await run.platform_deps.progress_callback(long_b)
            yield 'data: {"type":"text-delta","id":"1","delta":"done"}\n\n'

        event_stream = MagicMock()
        event_stream.transform_stream = MagicMock(return_value=MagicMock())
        event_stream.encode_stream = _record_chunks
        adapter_instance = MagicMock()
        adapter_instance.build_event_stream = MagicMock(return_value=event_stream)
        adapter_instance.run_stream_native = MagicMock(return_value=MagicMock())
        adapter_cls = MagicMock(return_value=adapter_instance)

        with patch("pydantic_ai.ui.vercel_ai.VercelAIAdapter", new=adapter_cls):
            response = _build_streaming_response(db, service, run, file_parts=None)
            frames = await _drain(response)

        narration_frames = [f for f in frames if b"data-narration" in f]
        assert len(narration_frames) == 1, (
            f"expected exactly one narration frame (dedupe), got {len(narration_frames)}"
        )

    async def test_narration_truncated_at_max_chars(self) -> None:
        """Sub-agent text can arrive as long blocks; the emitter caps them so
        SSE payloads stay small."""
        db = MagicMock()
        service = MagicMock()
        service.persist_result = AsyncMock()
        service.persist_error_tombstone = AsyncMock()

        class _Deps:
            progress_callback = None

        run = _fake_prepared_run()
        run.platform_deps = _Deps()

        long_text = "x" * (chat_route._NARRATION_MAX_CHARS + 100)

        async def _record_chunks(*_a, **_kw):
            await asyncio.sleep(0)
            await run.platform_deps.progress_callback(long_text)
            yield 'data: {"type":"text-delta","id":"1","delta":"done"}\n\n'

        event_stream = MagicMock()
        event_stream.transform_stream = MagicMock(return_value=MagicMock())
        event_stream.encode_stream = _record_chunks
        adapter_instance = MagicMock()
        adapter_instance.build_event_stream = MagicMock(return_value=event_stream)
        adapter_instance.run_stream_native = MagicMock(return_value=MagicMock())
        adapter_cls = MagicMock(return_value=adapter_instance)

        with patch("pydantic_ai.ui.vercel_ai.VercelAIAdapter", new=adapter_cls):
            response = _build_streaming_response(db, service, run, file_parts=None)
            frames = await _drain(response)

        payloads = _parse_sse_data_lines(frames)
        narration = next(p for p in payloads if p.get("type") == "data-narration")
        assert len(narration["data"]["text"]) == chat_route._NARRATION_MAX_CHARS
        assert narration["data"]["text"].endswith("…")


# ---------------------------------------------------------------------------
# Error frame wire format
# ---------------------------------------------------------------------------


class TestErrorFrames:
    """Error paths must emit v5 ``{"type":"error","errorText":"..."}`` chunks
    over SSE — v4 ``3:"..."`` prefixes crash the client's Zod parse."""

    async def test_usage_limit_exceeded_emits_v5_error_frame(self) -> None:
        from pydantic_ai.exceptions import UsageLimitExceeded  # noqa: PLC0415

        db = MagicMock()
        service = MagicMock()
        service.persist_result = AsyncMock()
        service.persist_error_tombstone = AsyncMock()

        async def _raise_on_encode(*_a, **_kw):
            raise UsageLimitExceeded("session cap")
            yield  # pragma: no cover — makes this an async generator

        event_stream = MagicMock()
        event_stream.transform_stream = MagicMock(return_value=MagicMock())
        event_stream.encode_stream = _raise_on_encode

        adapter_instance = MagicMock()
        adapter_instance.build_event_stream = MagicMock(return_value=event_stream)
        adapter_instance.run_stream_native = MagicMock(return_value=MagicMock())
        adapter_cls = MagicMock(return_value=adapter_instance)

        with patch("pydantic_ai.ui.vercel_ai.VercelAIAdapter", new=adapter_cls):
            response = _build_streaming_response(
                db, service, _fake_prepared_run(), file_parts=None
            )
            frames = await _drain(response)

        payloads = _parse_sse_data_lines(frames)
        error = next(p for p in payloads if p.get("type") == "error")
        assert "Usage limit reached" in error["errorText"]
        service.persist_error_tombstone.assert_awaited_once()

    async def test_generic_exception_emits_v5_error_frame(self) -> None:
        db = MagicMock()
        service = MagicMock()
        service.persist_result = AsyncMock()
        service.persist_error_tombstone = AsyncMock()

        async def _raise_on_encode(*_a, **_kw):
            raise RuntimeError("boom")
            yield  # pragma: no cover

        event_stream = MagicMock()
        event_stream.transform_stream = MagicMock(return_value=MagicMock())
        event_stream.encode_stream = _raise_on_encode

        adapter_instance = MagicMock()
        adapter_instance.build_event_stream = MagicMock(return_value=event_stream)
        adapter_instance.run_stream_native = MagicMock(return_value=MagicMock())
        adapter_cls = MagicMock(return_value=adapter_instance)

        with patch("pydantic_ai.ui.vercel_ai.VercelAIAdapter", new=adapter_cls):
            response = _build_streaming_response(
                db, service, _fake_prepared_run(), file_parts=None
            )
            frames = await _drain(response)

        payloads = _parse_sse_data_lines(frames)
        error = next(p for p in payloads if p.get("type") == "error")
        assert error["errorText"] == "An unexpected error occurred. Please try again."
        service.persist_error_tombstone.assert_awaited_once()


# ---------------------------------------------------------------------------
# Anti-buffering response headers
# ---------------------------------------------------------------------------


class TestResponseHeaders:
    """Progressive delivery relies on the upstream stack not buffering or
    compressing the SSE stream. The three headers we set together cover:

    * ``Cache-Control: no-cache, no-transform`` — CloudFront/CDN gzip breaks
      progressive delivery because the gzip framer buffers before flushing;
      ``no-transform`` prohibits it.
    * ``X-Accel-Buffering: no`` — nginx-style response buffering disabled.
    * ``Connection: keep-alive`` — long-lived HTTP/1.1 connection hint.
    """

    async def test_streaming_response_disables_proxy_buffering(self) -> None:
        db = MagicMock()
        service = MagicMock()
        service.persist_result = AsyncMock()
        service.persist_error_tombstone = AsyncMock()

        adapter_cls = _install_vercel_adapter_mock(chunks=[])
        with patch("pydantic_ai.ui.vercel_ai.VercelAIAdapter", new=adapter_cls):
            response = _build_streaming_response(
                db, service, _fake_prepared_run(), file_parts=None
            )

        assert response.headers["cache-control"] == "no-cache, no-transform"
        assert response.headers["x-accel-buffering"] == "no"
        assert response.headers["connection"] == "keep-alive"
        assert response.media_type == "text/event-stream"


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------


class TestCancellation:
    async def test_client_disconnect_cancels_producer_and_orchestrator(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Closing the consumer generator cancels the producer task, and the
        cancellation propagates into the encode_stream iterator (a proxy for
        the orchestrator run) so we don't leak the DB session or keep burning
        model tokens."""
        monkeypatch.setattr(chat_route, "_KEEPALIVE_INTERVAL_SECONDS", 0.05)

        producer_reached_wait = asyncio.Event()
        stall_forever = asyncio.Event()  # never set
        encode_cancelled = asyncio.Event()

        async def _hanging_encode_stream(*_a, **_kw):
            producer_reached_wait.set()
            try:
                await stall_forever.wait()
            except asyncio.CancelledError:
                # Simulates pydantic-ai's orchestrator run winding down when
                # the outer task is cancelled.
                encode_cancelled.set()
                raise
            yield 'data: {"type":"text-delta","id":"1","delta":"never"}\n\n'

        event_stream = MagicMock()
        event_stream.transform_stream = MagicMock(return_value=MagicMock())
        event_stream.encode_stream = _hanging_encode_stream

        adapter_instance = MagicMock()
        adapter_instance.build_event_stream = MagicMock(return_value=event_stream)
        adapter_instance.run_stream_native = MagicMock(return_value=MagicMock())
        adapter_cls = MagicMock(return_value=adapter_instance)

        db = MagicMock()
        service = MagicMock()
        service.persist_result = AsyncMock()
        service.persist_error_tombstone = AsyncMock()

        with patch("pydantic_ai.ui.vercel_ai.VercelAIAdapter", new=adapter_cls):
            response = _build_streaming_response(
                db, service, _fake_prepared_run(), file_parts=None
            )
            body_iter = response.body_iterator  # type: ignore[attr-defined]

            # Consume the instant-ack so the producer is definitely running.
            await asyncio.wait_for(body_iter.__anext__(), timeout=1.0)
            # Ensure the producer has entered the stall.
            await asyncio.wait_for(producer_reached_wait.wait(), timeout=1.0)

            # Simulate client disconnect by closing the generator.
            await body_iter.aclose()

        # Cancellation must reach the encode_stream generator (proxy for the
        # orchestrator run).
        await asyncio.wait_for(encode_cancelled.wait(), timeout=1.0)

        # No lingering producer tasks by name.
        pending = [
            t
            for t in asyncio.all_tasks()
            if t.get_name().startswith("chat-producer-") and not t.done()
        ]
        assert pending == []
