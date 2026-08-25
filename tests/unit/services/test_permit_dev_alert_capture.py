"""Evidence collected during a run has to survive the trip to the ticket.

Core's failure-capture scope holds the screenshot, the portal request trace
and the worker log while a permit run is happening. This module is the hand-
off: it reads that scope, uploads what needs a URL, and passes the rest into
the Linear body. These tests pin the hand-off, because a scope that fills up
correctly and is then never read produces exactly the empty tickets the
capture was added to fix.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from fleetmule_core.integrations.linear import LinearFiling
from fleetmule_core.integrations.permits.failure_capture import (
    capture_permit_run,
    record_http,
    record_screenshot,
)

from src.services import permit_dev_alert_service as svc
from src.services.permit_dev_alert_service import report_permit_failure


@pytest.fixture
def linear(monkeypatch) -> AsyncMock:
    """Capture what the reporter would have sent to Linear."""
    mock = AsyncMock()
    mock.return_value = LinearFiling(
        action="created", identifier="ENG-1", url="https://linear.app/x", occurrences=1
    )
    monkeypatch.setattr(
        "src.services.permit_linear_service.report_permit_failure_to_linear", mock
    )
    # The Slack/Telegram half is tested elsewhere; keep it out of the way.
    monkeypatch.setattr(svc, "get_dev_alerts_enabled", lambda: False)
    # Pinned rather than inherited: the reporter now collects evidence only
    # when a consumer will read it, so leaving this to the host's own
    # `LINEAR_PERMIT_FAILURE_ISSUES` would make every assertion below pass or
    # fail on whose machine it ran.
    monkeypatch.setattr(svc, "_linear_filing_enabled", lambda: True)
    return mock


@pytest.fixture
def uploads(monkeypatch) -> list[dict]:
    """Record every diagnostic upload and hand back a predictable URL."""
    calls: list[dict] = []

    def _upload(*, data, key, content_type, filename, disposition):
        calls.append(
            {
                "data": data,
                "key": key,
                "content_type": content_type,
                "filename": filename,
                "disposition": disposition,
            }
        )
        return f"https://s3.example/{filename}"

    monkeypatch.setattr(svc, "_upload_diagnostic_sync", _upload)
    return calls


class TestCapturedEvidenceReachesTheTicket:
    async def test_screenshot_log_and_trace_all_arrive(self, linear, uploads):
        with capture_permit_run():
            record_screenshot(
                b"PNGBYTES",
                page_url="https://oregon.example/checkout",
                page_text="Oops",
            )
            record_http("POST", "https://oregon.example/cart", 503)
            import logging

            logging.getLogger("portal").warning("or_wmt_timeout")

            await report_permit_failure(
                None,
                source="inventory_fetch",
                portal="oregon",
                carrier_id=7,
                error_message="The portal did not respond.",
            )

        kwargs = linear.await_args.kwargs
        assert kwargs["screenshot_url"] == "https://s3.example/portal_failure.png"
        assert kwargs["action_log_url"] == "https://s3.example/worker_log.txt"
        assert "or_wmt_timeout" in kwargs["action_log"]
        assert "503 POST https://oregon.example/cart" in kwargs["http_trace"]
        assert kwargs["page_url"] == "https://oregon.example/checkout"

    async def test_the_uploaded_screenshot_is_the_captured_bytes(self, linear, uploads):
        with capture_permit_run():
            record_screenshot(b"PNGBYTES")
            await report_permit_failure(
                None,
                source="credential_verify",
                portal="kentucky",
                carrier_id=7,
                error_message="Login stalled.",
            )

        shot = next(u for u in uploads if u["filename"] == "portal_failure.png")
        assert shot["data"] == b"PNGBYTES"
        assert shot["content_type"] == "image/png"
        # Inline so following the link from Linear opens the image.
        assert shot["disposition"] == "inline"
        # Engineering diagnostics, not carrier-visible vehicle documents.
        assert shot["key"].startswith("permit-diagnostics/7/kentucky/")

    async def test_an_existing_screenshot_is_not_uploaded_twice(self, linear, uploads):
        """The automation path files its own against the vehicle and passes it."""
        with capture_permit_run():
            record_screenshot(b"PNGBYTES")
            import logging

            logging.getLogger("portal").warning("or_wmt_timeout")

            await report_permit_failure(
                None,
                source="automation",
                portal="oregon",
                carrier_id=7,
                error_message="Failed.",
                screenshot_s3_key="https://s3/already-presigned.png",
            )

        assert linear.await_args.kwargs["screenshot_url"] == (
            "https://s3/already-presigned.png"
        )
        assert [u["filename"] for u in uploads] == ["worker_log.txt"]

    async def test_two_runs_get_distinct_upload_keys(self, linear, uploads):
        """Same portal, same carrier, same second — the keys must not collide."""
        for _ in range(2):
            with capture_permit_run():
                record_screenshot(b"PNGBYTES")
                await report_permit_failure(
                    None,
                    source="inventory_fetch",
                    portal="oregon",
                    carrier_id=7,
                    error_message="Failed.",
                )

        keys = [u["key"] for u in uploads]
        assert len(set(keys)) == len(keys)


class TestNoScopeIsNormal:
    async def test_a_caller_that_opened_no_scope_still_files(self, linear, uploads):
        """Nothing captured is a quiet case, not an error."""
        await report_permit_failure(
            None,
            source="automation",
            portal="oregon",
            carrier_id=7,
            error_message="Failed.",
        )

        kwargs = linear.await_args.kwargs
        assert kwargs["action_log"] is None
        assert kwargs["http_trace"] is None
        assert kwargs["screenshot_url"] is None
        assert uploads == []

    async def test_an_empty_scope_uploads_nothing(self, linear, uploads):
        with capture_permit_run():
            await report_permit_failure(
                None,
                source="automation",
                portal="oregon",
                carrier_id=7,
                error_message="Failed.",
            )

        assert [u["filename"] for u in uploads] == []


class TestUploadFailuresNeverCostTheTicket:
    async def test_a_dead_s3_still_files_with_the_inline_log(self, linear, monkeypatch):
        def _boom(**_kwargs):
            raise RuntimeError("S3 is down")

        monkeypatch.setattr(svc, "_upload_diagnostic_sync", _boom)

        with capture_permit_run():
            record_screenshot(b"PNGBYTES")
            import logging

            logging.getLogger("portal").warning("or_wmt_timeout")

            await report_permit_failure(
                None,
                source="automation",
                portal="oregon",
                carrier_id=7,
                error_message="Failed.",
            )

        linear.assert_awaited_once()
        kwargs = linear.await_args.kwargs
        assert kwargs["screenshot_url"] is None
        assert kwargs["action_log_url"] is None
        # The log itself still goes in the body — only the link was lost.
        assert "or_wmt_timeout" in kwargs["action_log"]

    async def test_a_slow_s3_is_abandoned_rather_than_waited_out(
        self, linear, monkeypatch
    ):
        import time

        monkeypatch.setattr(svc, "_ARTIFACT_UPLOAD_TIMEOUT_SECONDS", 0.05)

        def _slow(**_kwargs):
            time.sleep(2)
            return "https://s3.example/never-arrives"

        monkeypatch.setattr(svc, "_upload_diagnostic_sync", _slow)

        with capture_permit_run():
            record_screenshot(b"PNGBYTES")
            await report_permit_failure(
                None,
                source="automation",
                portal="oregon",
                carrier_id=7,
                error_message="Failed.",
            )

        linear.assert_awaited_once()
        assert linear.await_args.kwargs["screenshot_url"] is None


class TestVinReachesTheTicket:
    async def test_an_explicit_vin_is_passed_through(self, linear, uploads):
        await report_permit_failure(
            None,
            source="inventory_fetch",
            portal="oregon",
            carrier_id=7,
            error_message="Failed.",
            vin="1FUJA6CK",
        )

        assert linear.await_args.kwargs["vin"] == "1FUJA6CK"

    async def test_a_vin_stashed_in_evidence_is_found(self, linear, uploads):
        """Older call sites carry context under `evidence` rather than kwargs."""
        await report_permit_failure(
            None,
            source="inventory_fetch",
            portal="oregon",
            carrier_id=7,
            error_message="Failed.",
            summary={"category": "portal_unavailable", "evidence": {"vin": "1FUJA6CK"}},
        )

        assert linear.await_args.kwargs["vin"] == "1FUJA6CK"


class TestCarrierIdIsNotFakedToZero:
    async def test_an_unknown_carrier_is_reported_as_unknown(self, linear, uploads):
        """Filing as "carrier 0" put a nonexistent carrier on the ticket."""
        await report_permit_failure(
            None,
            source="automation",
            portal="oregon",
            carrier_id=None,
            error_message="Failed.",
        )

        assert linear.await_args.kwargs["carrier_id"] is None


class TestBrokenEvidenceNeverCostsTheTicket:
    """Precedence, all the way down: result > ticket > attachments."""

    async def test_an_evidence_object_that_cannot_be_read_still_files(
        self, linear, uploads
    ):
        with capture_permit_run() as evidence:
            # Whatever went wrong with the buffers, the ticket still goes out.
            object.__setattr__(evidence, "log_lines", None)

            await report_permit_failure(
                None,
                source="automation",
                portal="oregon",
                carrier_id=7,
                error_message="Failed.",
            )

        linear.assert_awaited_once()
        assert linear.await_args.kwargs["action_log"] is None

    async def test_a_capture_module_that_cannot_be_reached_still_files(
        self, linear, uploads, monkeypatch
    ):
        from fleetmule_core.integrations.permits import failure_capture

        def _boom():
            raise RuntimeError("contextvar machinery exploded")

        monkeypatch.setattr(failure_capture, "current_run", _boom)

        await report_permit_failure(
            None,
            source="automation",
            portal="oregon",
            carrier_id=7,
            error_message="Failed.",
        )

        linear.assert_awaited_once()


class TestThePermitResultOutranksAllOfIt:
    """What the operator gets back, with every diagnostic path broken at once.

    This is the whole promise in one test: reporting runs inline in the permit
    task, in the gap between the request failing and the operator being shown
    why. A carrier waiting on a permit must never be told something different,
    or told it later, because S3 was down or a log buffer was corrupt.
    """

    async def test_the_operator_s_payload_is_untouched(self, monkeypatch):
        from src.workers.tasks import permit_automation

        async def _linear_down(**_kwargs):
            raise RuntimeError("Linear is down")

        def _s3_down(**_kwargs):
            raise RuntimeError("S3 is down")

        def _render_down(_record):
            raise RuntimeError("log renderer is broken")

        from fleetmule_core.integrations.permits import failure_capture

        monkeypatch.setattr(
            "src.services.permit_linear_service.report_permit_failure_to_linear",
            _linear_down,
        )
        monkeypatch.setattr(svc, "_upload_diagnostic_sync", _s3_down)
        monkeypatch.setattr(failure_capture, "_render_record", _render_down)

        with capture_permit_run():
            record_screenshot(b"PNGBYTES")
            import logging

            logging.getLogger("portal").warning("or_wmt_timeout")

            result = await permit_automation._finalize_permit_result(
                {
                    "success": False,
                    "error": "portal_unavailable",
                    "message": "The portal did not respond.",
                },
                carrier_id=7,
                permit_type="oregon",
                vehicle_id=42,
                user_id=3,
                task_id="task-abc",
                auto_retry=False,
            )

        assert result["success"] is False
        assert result["error"] == "portal_unavailable"
        assert result["message"] == "The portal did not respond."
        assert result["failure"]["title"]
        assert result["failure"]["portal_name"] == "Oregon Trucking Online"
        assert result["failure"]["retry_eligible"] is True

    async def test_it_is_not_slower_than_the_budget_it_promises(self, monkeypatch):
        """A hung S3 and a hung Linear must not stack up on the operator."""
        import asyncio
        import time

        monkeypatch.setattr(svc, "_ARTIFACT_UPLOAD_TIMEOUT_SECONDS", 0.1)
        monkeypatch.setattr(svc, "_TOTAL_BUDGET_SECONDS", 0.6)
        monkeypatch.setattr(svc, "get_dev_alerts_enabled", lambda: False)

        async def _linear_hangs(**_kwargs):
            await asyncio.sleep(30)

        def _s3_hangs(**_kwargs):
            # Only has to outlast the 0.1s upload budget by a wide margin.
            # Kept short deliberately: `asyncio.to_thread` work cannot be
            # cancelled, so the thread runs to completion even once the await
            # has been abandoned — which is the point (the permit task is not
            # waiting on it) but would otherwise make this test sleep for as
            # long as the number here.
            time.sleep(1)

        monkeypatch.setattr(
            "src.services.permit_linear_service.report_permit_failure_to_linear",
            _linear_hangs,
        )
        monkeypatch.setattr(svc, "_upload_diagnostic_sync", _s3_hangs)

        with capture_permit_run():
            record_screenshot(b"PNGBYTES")
            started = time.monotonic()
            await report_permit_failure(
                None,
                source="automation",
                portal="oregon",
                carrier_id=7,
                error_message="Failed.",
            )
            elapsed = time.monotonic() - started

        assert elapsed < 2.0, f"reporting blocked the permit task for {elapsed:.1f}s"


class TestNothingIsWrittenForAReaderThatIsSwitchedOff:
    """Collecting evidence is not free, so it waits to be wanted.

    The screenshot is a photograph of an authenticated portal session and the
    log is the whole run, both written into the documents bucket. Their only
    two readers — the Linear issue and the Slack/Telegram message — are each
    behind a flag, and both flags ship false. A dark launch that still writes
    a permanent artifact per production failure is not a dark launch.
    """

    async def test_both_consumers_off_writes_nothing_to_s3(
        self, linear, uploads, monkeypatch
    ):
        monkeypatch.setattr(svc, "_linear_filing_enabled", lambda: False)
        monkeypatch.setattr(svc, "get_dev_alerts_enabled", lambda: False)

        with capture_permit_run():
            record_screenshot(b"PNGBYTES", page_url="https://oregon.example/checkout")
            record_http("POST", "https://oregon.example/cart", 503)
            import logging

            logging.getLogger("portal").warning("or_wmt_timeout")

            await report_permit_failure(
                None,
                source="inventory_fetch",
                portal="oregon",
                carrier_id=7,
                error_message="The portal did not respond.",
            )

        assert uploads == []

    async def test_both_consumers_off_still_reports(self, linear, uploads, monkeypatch):
        """The report itself is never what gets dropped — only its baggage."""
        monkeypatch.setattr(svc, "_linear_filing_enabled", lambda: False)
        monkeypatch.setattr(svc, "get_dev_alerts_enabled", lambda: False)

        with capture_permit_run():
            record_screenshot(b"PNGBYTES")
            await report_permit_failure(
                None,
                source="inventory_fetch",
                portal="oregon",
                carrier_id=7,
                error_message="The portal did not respond.",
            )

        assert linear.await_count == 1
        assert linear.await_args.kwargs["action_log"] is None
        assert linear.await_args.kwargs["screenshot_url"] is None

    async def test_the_fan_out_alone_still_gets_its_picture(
        self, linear, uploads, monkeypatch
    ):
        """Slack links the screenshot, so that flag alone justifies the upload.

        The log and the trace are rendered into the issue body and nowhere
        else, so they stay unwritten.
        """
        monkeypatch.setattr(svc, "_linear_filing_enabled", lambda: False)
        monkeypatch.setattr(svc, "get_dev_alerts_enabled", lambda: True)
        monkeypatch.setattr(svc, "_send_slack", AsyncMock())
        monkeypatch.setattr(svc, "_send_telegram", AsyncMock())

        with capture_permit_run():
            record_screenshot(b"PNGBYTES")
            import logging

            logging.getLogger("portal").warning("or_wmt_timeout")

            await report_permit_failure(
                None,
                source="inventory_fetch",
                portal="oregon",
                carrier_id=7,
                error_message="The portal did not respond.",
            )

        assert [call["filename"] for call in uploads] == ["portal_failure.png"]

    def test_an_unreadable_linear_flag_reads_as_off(self, monkeypatch):
        """The flag decides whether to write to S3, so it fails closed.

        Every other read in this module fails *open* — a broken step costs an
        attachment, never the report. This one is the exception: guessing "on"
        here would start writing the artifacts the flag exists to withhold.
        """

        def _boom() -> bool:
            raise RuntimeError("settings unavailable")

        monkeypatch.setattr(
            "src.services.permit_linear_service.linear_filing_enabled", _boom
        )

        assert svc._linear_filing_enabled() is False


class TestTheScreenshotCaptionIsHonest:
    """A mid-run page must never be captioned as the point of failure.

    The scope keeps the last page it was given, so what the automation path
    recovers from it when its own failure branch dropped the image may be a
    confirmation screen from the middle of a successful step. Captioning that
    as the failure sends a triager hunting for a bug on a page that worked.
    """

    async def test_a_mid_run_capture_is_reported_as_mid_run(self, linear, uploads):
        with capture_permit_run():
            record_screenshot(b"PNGBYTES", at_failure=False)
            await report_permit_failure(
                None,
                source="inventory_fetch",
                portal="oregon",
                carrier_id=7,
                error_message="The portal did not respond.",
            )

        assert linear.await_args.kwargs["screenshot_at_failure"] is False

    async def test_a_callers_own_answer_outranks_the_assumption(self, linear, uploads):
        """`_save_failure_proof` says so when it took its image off the scope."""
        summary = {
            "category": "portal_error",
            "evidence": {
                "screenshot_url": "https://s3.example/vehicle_copy.png",
                "screenshot_at_failure": False,
            },
        }

        with capture_permit_run():
            record_screenshot(b"PNGBYTES", at_failure=False)
            await report_permit_failure(
                None,
                source="automation",
                portal="oregon",
                carrier_id=7,
                error_message="The portal did not respond.",
                summary=summary,
            )

        assert linear.await_args.kwargs["screenshot_at_failure"] is False

    async def test_a_caller_that_says_nothing_is_still_assumed_to_have_failed(
        self, linear, uploads
    ):
        """The legacy sites thread an image only from a failure branch."""
        summary = {
            "category": "portal_error",
            "evidence": {"screenshot_url": "https://s3.example/vehicle_copy.png"},
        }

        with capture_permit_run():
            record_screenshot(b"PNGBYTES", at_failure=False)
            await report_permit_failure(
                None,
                source="automation",
                portal="oregon",
                carrier_id=7,
                error_message="The portal did not respond.",
                summary=summary,
            )

        assert linear.await_args.kwargs["screenshot_at_failure"] is True


class TestTheInlineDisposition:
    async def test_a_png_is_served_inline(self, linear, uploads):
        with capture_permit_run():
            record_screenshot(b"PNGBYTES", content_type="image/png")
            await report_permit_failure(
                None,
                source="inventory_fetch",
                portal="oregon",
                carrier_id=7,
                error_message="Failed.",
            )

        assert uploads[0]["disposition"] == "inline"

    async def test_an_unexpected_type_is_served_as_an_attachment(self, linear, uploads):
        """The type comes from whichever portal client took the shot.

        Nothing validates it on the way in, and a bucket domain serving a
        caller-chosen type inline is a delivery mechanism, not a diagnostic.
        """
        with capture_permit_run():
            record_screenshot(b"<svg/>", content_type="image/svg+xml")
            await report_permit_failure(
                None,
                source="inventory_fetch",
                portal="oregon",
                carrier_id=7,
                error_message="Failed.",
            )

        assert uploads[0]["disposition"] == "attachment"
