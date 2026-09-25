"""PERM-LEAK-02 worker hardening: the Celery task result itself — not just
the API's read-side sanitization — must never carry the presigned S3
screenshot URL (AWS STS credentials), an S3 key, or a Linear issue
reference.

Every permit task builds its result through one of a small number of shared
functions (``_summary_result``/``_op_result_payload`` in ``permit_sync.py``,
``_finalize_permit_result`` in ``permit_automation.py``), all of which run
*after* the dev-alert/Linear reporter (``report_permit_failure``) has already
mutated the in-process failure summary's ``evidence`` in place — that
reporter still needs the full object (it is the "internal channel" these
secrets belong to), but nothing built after it may carry that object
forward. These tests simulate that mutation and assert none of it survives
into what the task actually returns (i.e. what Celery/Redis stores as the
result, read verbatim by ``get_permit_task_status``).
"""

from __future__ import annotations

import pytest
from fleetmule_core.integrations.permits.http_base import PermitFailureSummary

from src.workers.tasks.permit_sync import _op_result_payload, _summary_result

_LEAKED_TERMS = (
    "evidence",
    "screenshot_url",
    "s3_key",
    "linear_issue",
    "AWSAccessKeyId",
    "x-amz-security-token",
    "Signature",
)


def _assert_clean(result: dict) -> None:
    dumped = str(result)
    for term in _LEAKED_TERMS:
        assert term not in dumped, f"{term!r} leaked into worker result: {dumped!r}"


class _FakeOpResult:
    def __init__(self, *, success, message, error, failure):
        self.success = success
        self.message = message
        self.error = error
        self.failure = failure


def _summary_with_leaked_evidence(**overrides) -> PermitFailureSummary:
    """A failure summary whose evidence carries exactly what the audit found
    in production (trace 01a064d599d5256d6737871985c8e030)."""
    kwargs = {
        "title": "Kentucky login failed",
        "detail": "internal technical detail nobody should see",
        "category": "kyid_setup_required",
        "suggested_action": "the KYID risk check may be blocking automated logins",
        "portal_name": "Kentucky KYU",
        "retry_eligible": False,
    }
    kwargs.update(overrides)
    summary = PermitFailureSummary(**kwargs)
    # Simulate `report_permit_failure`'s in-place mutation — by the time
    # `_summary_result`/`_op_result_payload` run, every call site in
    # `permit_sync.py` has already awaited `report(summary)`.
    summary.evidence["screenshot_url"] = (
        "https://fleetmule-platform-documents-production.s3.amazonaws.com/"
        "clients/67/vehicle/4090/failure.png"
        "?AWSAccessKeyId=ASIAEXAMPLE"
        "&x-amz-security-token=FQoGZXIvYXdzExampleToken"
        "&Signature=abc123%3D"
    )
    summary.evidence["s3_key"] = "clients/67/vehicle/4090/Permit/failure.png"
    summary.evidence["linear_issue"] = "ENG-4090"
    summary.evidence["linear_issue_url"] = "https://linear.app/fleetmule/issue/ENG-4090"
    return summary


class TestPermitSyncSummaryResultNeverLeaksEvidence:
    def test_summary_result_strips_presigned_url_and_linear_refs(self) -> None:
        summary = _summary_with_leaked_evidence()

        result = _summary_result(summary)

        _assert_clean(result)
        assert result["failure"]["category"] == "kyid_setup_required"
        assert result["failure"]["user_message"]

    def test_op_result_payload_strips_presigned_url_and_linear_refs(self) -> None:
        failure = _summary_with_leaked_evidence(category="portal_error")
        op_result = _FakeOpResult(
            success=False, message="msg", error="portal_error", failure=failure
        )

        result = _op_result_payload(op_result)

        _assert_clean(result)
        assert result["failure"]["category"] == "portal_error"

    def test_op_result_payload_success_has_no_failure_key_content(self) -> None:
        op_result = _FakeOpResult(
            success=True, message="Vehicle added successfully", error=None, failure=None
        )

        result = _op_result_payload(op_result)

        assert result["failure"] is None
        _assert_clean(result)

    def test_summary_result_message_scrubs_a_vendor_mention(self) -> None:
        """``message`` (``summary.detail``/``headline()``) is portal-client
        free text, not built from the catalogue — it must be scrubbed too,
        not just ``failure``, or the vendor name (a real production leak;
        see ``california_ctc_failures.py``) reaches the Celery result via
        this field instead."""
        summary = PermitFailureSummary(
            title="Portal check failed",
            detail="placeholder",
            category="captcha_failed",
        )
        # Reassign after construction so `__post_init__`'s
        # `looks_like_technical_text` heuristic (which would itself move a
        # Playwright-shaped string into `evidence["raw_error"]`) does not
        # interfere with this test's own, narrower assertion.
        summary.detail = (
            "SnapPay hCaptcha is rejecting the automated session (check the "
            "CapSolver API key)."
        )

        result = _summary_result(summary)

        assert "CapSolver" not in result["message"]
        assert "capsolver" not in result["message"].lower()
        assert "hcaptcha" not in result["message"].lower()
        _assert_clean(result)

    def test_op_result_payload_message_scrubs_a_vendor_mention(self) -> None:
        op_result = _FakeOpResult(
            success=False,
            message=(
                "SnapPay hCaptcha is rejecting the automated session (check "
                "the CapSolver API key)."
            ),
            error="captcha_failed",
            failure=None,
        )

        result = _op_result_payload(op_result)

        assert "CapSolver" not in result["message"]
        assert "capsolver" not in result["message"].lower()
        _assert_clean(result)


class TestFinalizePermitResultNeverLeaksEvidence:
    """`permit_automation._finalize_permit_result` — the CA/KY/OR/NY
    get-document path's own result builder, separate from `permit_sync.py`."""

    async def test_finalize_result_strips_presigned_screenshot_and_linear_refs(
        self, monkeypatch
    ) -> None:
        from src.workers.tasks import permit_automation

        async def fake_report_permit_failure(db, *, summary, **kwargs):
            # The real `report_permit_failure` mutates `summary["evidence"]`
            # in place with exactly this shape once Linear filing + the
            # screenshot upload complete.
            if isinstance(summary, dict):
                evidence = summary.setdefault("evidence", {})
                evidence["screenshot_url"] = (
                    "https://fleetmule-platform-documents-production"
                    ".s3.amazonaws.com/clients/7/vehicle/42/failure.png"
                    "?AWSAccessKeyId=ASIAEXAMPLE"
                    "&x-amz-security-token=FQoGZXIvYXdzExampleToken"
                    "&Signature=xyz789%3D"
                )
                evidence["s3_key"] = "clients/7/vehicle/42/Permit/failure.png"
                evidence["linear_issue"] = "ENG-500"
                evidence["linear_issue_url"] = (
                    "https://linear.app/fleetmule/issue/ENG-500"
                )

        monkeypatch.setattr(
            "src.services.permit_dev_alert_service.report_permit_failure",
            fake_report_permit_failure,
        )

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
            task_id="task-xyz",
            auto_retry=False,
        )

        _assert_clean(result)
        assert result["failure"]["category"] == "portal_unavailable"
        assert result["failure"]["user_message"]
        assert result["failure"]["portal_name"] == "Oregon Trucking Online"

    async def test_already_reported_branch_also_strips_evidence(
        self, monkeypatch
    ) -> None:
        """The early-return path for a failure `report()` already ran for
        (``evidence`` already carries ``linear_issue``) must be sanitized
        too — it is not exempt just because reporting happened earlier."""
        from src.workers.tasks import permit_automation

        async def report_should_not_be_called(*args, **kwargs):
            raise AssertionError(
                "report_permit_failure must not run a second time for an "
                "already-reported failure"
            )

        monkeypatch.setattr(
            "src.services.permit_dev_alert_service.report_permit_failure",
            report_should_not_be_called,
        )

        result = await permit_automation._finalize_permit_result(
            {
                "success": False,
                "error": "portal_unavailable",
                "message": "The portal did not respond.",
                "failure": {
                    "title": "x",
                    "detail": "x",
                    "category": "portal_unavailable",
                    "suggested_action": "x",
                    "portal_issue": None,
                    "portal_name": "Oregon Trucking Online",
                    "retry_eligible": False,
                    "evidence": {
                        "screenshot_url": "https://x?AWSAccessKeyId=A&x-amz-security-token=B&Signature=C",
                        "s3_key": "clients/7/vehicle/42/x.png",
                        "linear_issue": "ENG-1",
                        "linear_issue_url": "https://linear.app/x/ENG-1",
                    },
                },
            },
            carrier_id=7,
            permit_type="oregon",
            vehicle_id=42,
            user_id=3,
            task_id="task-xyz",
            auto_retry=False,
        )

        _assert_clean(result)
