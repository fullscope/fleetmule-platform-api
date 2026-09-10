"""Linear reporting must never damage the permit flow it reports on.

Filing an engineering ticket runs inline in the permits worker, in the gap
between an operator's permit request failing and them being shown why. Every
way that can go wrong — the API being down, the key being wrong, the team
being renamed, the response hanging, the failure payload being an odd shape —
has to end with the operator still getting their result, on time.

These tests assert that from both directions: the reporter itself never
raises, and the worker's failure funnel returns an intact payload even when
reporting explodes.
"""

from __future__ import annotations

import asyncio

import pytest
from fleetmule_core.integrations.linear import IssueSource, issue_filer

from src.services import permit_linear_service
from src.services.permit_linear_service import report_permit_failure_to_linear

VALID_FAILURE = {
    "title": "The Oregon Trucking Online portal did not respond as expected",
    "detail": "Oregon Trucking Online did not load one of the pages needed.",
    "category": "portal_unavailable",
    "suggested_action": "Try again in a few minutes.",
    "portal_issue": "The Oregon Trucking Online portal is having issues right now",
    "portal_name": "Oregon Trucking Online",
    "retry_eligible": True,
    "evidence": {"raw_error": "TimeoutError: Timeout 15000ms exceeded"},
}


@pytest.fixture
def enabled(monkeypatch):
    """Pretend Linear is configured so the reporter runs its full path."""
    monkeypatch.setattr(permit_linear_service, "linear_filing_enabled", lambda: True)
    monkeypatch.setattr(
        permit_linear_service, "_engineering_team", lambda: "Engineering"
    )

    async def _no_db_context(carrier_id, vehicle_id, *, vin=None):
        return {
            "carrier_name": "Acme Trucking",
            "unit_number": "104",
            "vin": vin or "1FUJ",
            "vehicle_id": vehicle_id,
        }

    monkeypatch.setattr(permit_linear_service, "_load_context", _no_db_context)


def _stub_service(monkeypatch, create_issue, *, existing=None, comments=None):
    """Point the shared filer at a stub Linear.

    Patched inside ``issue_filer`` rather than at this module's own seam, so
    the de-duplication the reporter now goes through is real code under test
    and not stubbed away with everything else.

    Args:
        create_issue: Stands in for ``LinearService.create_issue``.
        existing: What a fingerprint search finds — ``None`` for a first
            occurrence, or an issue dict for a repeat.
        comments: Collector the stub appends ``(issue_id, body)`` to.
    """

    class _Svc:
        def is_configured(self) -> bool:
            return True

        async def find_open_issue_by_fingerprint(self, *args, **kwargs):
            return existing

        async def add_comment(self, issue_id, body):
            if comments is not None:
                comments.append((issue_id, body))

        @staticmethod
        def render_occurrence_comment(occurrence, detail=None):
            from fleetmule_core.integrations.linear import LinearService

            return LinearService.render_occurrence_comment(occurrence, detail)

        async def create_issue(self, *args, **kwargs):
            return await create_issue(*args, **kwargs)

    monkeypatch.setattr(issue_filer, "get_linear_service", lambda: _Svc())
    # The Redis claim is an optimisation over Linear's own search; granting it
    # keeps these tests off Redis without changing the path they exercise.
    monkeypatch.setattr(issue_filer, "_claim", _granted)


async def _granted(*args, **kwargs) -> bool:
    return True


async def _report(**overrides):
    kwargs = {
        "carrier_id": 7,
        "vehicle_id": 42,
        "permit_type": "oregon",
        "error_code": "portal_unavailable",
        "user_message": "The portal did not respond.",
        "failure": VALID_FAILURE,
    }
    kwargs.update(overrides)
    return await report_permit_failure_to_linear(**kwargs)


class TestReporterNeverRaises:
    async def test_api_error_is_swallowed(self, enabled, monkeypatch):
        async def boom(*args, **kwargs):
            raise RuntimeError("Linear GraphQL errors: team not found")

        _stub_service(monkeypatch, boom)

        assert await _report() is None

    async def test_a_hang_is_bounded_by_the_timeout(self, enabled, monkeypatch):
        """An unresponsive Linear must not hold the operator's modal hostage."""
        monkeypatch.setattr(permit_linear_service, "_REPORT_TIMEOUT_SECONDS", 0.05)

        async def hang(*args, **kwargs):
            await asyncio.sleep(30)

        _stub_service(monkeypatch, hang)

        result = await asyncio.wait_for(_report(), timeout=5)

        assert result is None

    async def test_a_malformed_failure_payload_still_files_a_ticket(
        self, enabled, monkeypatch
    ):
        """The description builder walks the failure dict, and a wrong shape
        there used to escape as an AttributeError. It must now not only be
        survived but reported: a malformed payload is itself a bug."""
        bodies: list[str] = []

        async def create(title, description, **kwargs):
            bodies.append(description)
            return {"identifier": "ENG-1", "url": "https://linear.app/x"}

        _stub_service(monkeypatch, create)

        # `failure` is a list, not a dict — the shape a future caller could
        # plausibly get wrong.
        filing = await _report(failure=["not", "a", "dict"])
        assert filing.identifier == "ENG-1"
        assert filing.url == "https://linear.app/x"
        # The ticket still carries the context that does not come from the
        # failure summary, so it is triageable.
        assert "Unit 104" in bodies[0]
        assert "portal_unavailable" in bodies[0]

    async def test_a_broken_settings_lookup_is_survived(self, monkeypatch):
        def boom():
            raise RuntimeError("settings blew up")

        monkeypatch.setattr(permit_linear_service, "linear_filing_enabled", boom)

        assert await _report() is None

    async def test_returns_the_full_filing_on_the_happy_path(
        self, enabled, monkeypatch
    ):
        """The guard rails must not have broken the thing they protect.

        B4/ticket 5: the caller needs the full ``LinearFiling`` — not just the
        identifier — so downstream Slack/Telegram alerts can link straight to
        the issue via ``.url``.
        """

        async def create(title, description, **kwargs):
            assert "Oregon Trucking Online" in title
            assert "Unit 104" in title
            assert "Acme Trucking" in title
            assert "Timeout 15000ms exceeded" in description
            return {"identifier": "ENG-214", "url": "https://linear.app/x"}

        _stub_service(monkeypatch, create)

        filing = await _report()
        assert filing.identifier == "ENG-214"
        assert filing.url == "https://linear.app/x"
        assert filing.action == "created"


class TestSourceTaggingAndDeduplication:
    """Triage has to be able to tell this worker's tickets from the other
    automations sharing the Linear API key, and a portal that fails on every
    retry has to land on one ticket rather than a queue full of them."""

    async def test_filing_carries_the_permits_worker_source_label(
        self, enabled, monkeypatch
    ):
        seen: dict = {}

        async def create(title, description, **kwargs):
            seen.update(kwargs)
            return {"identifier": "ENG-480", "url": "https://linear.app/x"}

        _stub_service(monkeypatch, create)
        await _report()

        assert seen["source"] is IssueSource.permits_worker
        assert seen["source"].label == "created-by/permits-worker"
        assert seen["fingerprint"].startswith("permits-worker/")

    async def test_the_same_failure_twice_produces_one_fingerprint(
        self, enabled, monkeypatch
    ):
        """ENG-480 and ENG-481 were the same failure three seconds apart. The
        only field that differed was the timestamp, which is deliberately not
        part of the identity."""
        fingerprints: list[str] = []

        async def create(title, description, **kwargs):
            fingerprints.append(kwargs["fingerprint"])
            return {"identifier": "ENG-480", "url": "https://linear.app/x"}

        _stub_service(monkeypatch, create)
        await _report(task_id="task-a")
        await _report(task_id="task-b", auto_retry=True)

        assert fingerprints[0] == fingerprints[1]

    @pytest.mark.parametrize(
        "changed",
        [
            {"permit_type": "kentucky"},
            {"carrier_id": 8},
            {"vehicle_id": 43},
            {"error_code": "login_failed"},
            {"operation": "Add vehicle"},
        ],
    )
    async def test_a_genuinely_different_failure_gets_a_different_fingerprint(
        self, enabled, monkeypatch, changed
    ):
        fingerprints: list[str] = []

        async def create(title, description, **kwargs):
            fingerprints.append(kwargs["fingerprint"])
            return {"identifier": "ENG-480", "url": "https://linear.app/x"}

        _stub_service(monkeypatch, create)
        await _report()
        await _report(**changed)

        assert fingerprints[0] != fingerprints[1]

    async def test_a_repeat_comments_on_the_open_issue_instead_of_filing(
        self, enabled, monkeypatch
    ):
        """The acceptance case: one issue, one "seen again" comment, no second
        issue — and the caller still gets an identifier to record."""
        created: list[str] = []
        comments: list[tuple[str, str]] = []

        async def create(title, description, **kwargs):
            created.append(title)
            return {"identifier": "ENG-999", "url": "https://linear.app/x"}

        _stub_service(
            monkeypatch,
            create,
            existing={
                "id": "uuid-eng-480",
                "identifier": "ENG-480",
                "url": "https://linear.app/fleetmule/issue/ENG-480",
                "occurrences": 1,
            },
            comments=comments,
        )

        filing = await _report(task_id="task-b")
        assert filing.identifier == "ENG-480"
        assert filing.action == "bumped"
        assert created == []
        assert len(comments) == 1
        issue_id, body = comments[0]
        assert issue_id == "uuid-eng-480"
        assert body.startswith("**Seen again**")
        assert "occurrence 2" in body
        # What differs between occurrences is worth keeping; what does not is
        # already in the issue body.
        assert "task-b" in body

    async def test_a_suppressed_occurrence_reports_no_identifier(
        self, enabled, monkeypatch
    ):
        """Losing the concurrency claim must not file a second issue.

        The caller still gets back a ``LinearFiling`` (not bare ``None``) so
        it can tell "suppressed" apart from "the integration is off/broken"
        — but with no identifier or URL, since nothing was filed here.
        """
        created: list[str] = []

        async def create(title, description, **kwargs):
            created.append(title)
            return {"identifier": "ENG-999", "url": "https://linear.app/x"}

        _stub_service(monkeypatch, create)

        async def denied(*args, **kwargs):
            return False

        monkeypatch.setattr(issue_filer, "_claim", denied)
        monkeypatch.setattr(issue_filer, "_CLAIM_LOSER_BACKOFF_SECONDS", 0)

        filing = await _report()
        assert filing.action == "suppressed"
        assert filing.identifier is None
        assert filing.url is None
        assert created == []


class TestPermitResultSurvivesReportingFailure:
    """The other direction: the worker's funnel keeps its contract regardless."""

    async def test_finalize_still_returns_the_failure_payload(self, monkeypatch):
        from src.workers.tasks import permit_automation

        async def boom(**kwargs):
            raise RuntimeError("Linear is down")

        monkeypatch.setattr(
            "src.services.permit_linear_service.report_permit_failure_to_linear",
            boom,
        )

        result = await permit_automation._finalize_permit_result(
            {
                "success": False,
                "error": "enrolled_but_no_pdf",
                "message": "The permit PDF isn't ready yet.",
            },
            carrier_id=7,
            permit_type="oregon",
            vehicle_id=42,
            user_id=3,
            task_id="task-abc",
            auto_retry=False,
        )

        # The operator's result is intact and complete...
        assert result["success"] is False
        assert result["error"] == "enrolled_but_no_pdf"
        assert result["failure"]["title"]
        assert result["failure"]["portal_name"] == "Oregon Trucking Online"
        # ...and the retry verdict was still decided.
        assert result["failure"]["retry_eligible"] is True

    async def test_evidence_never_reaches_the_operator_facing_result(
        self, enabled, monkeypatch
    ):
        """`report_permit_failure_to_linear` returns the full `LinearFiling`,
        and both halves of it (identifier + URL, needed for the Slack/
        Telegram fan-out) are written into the in-process summary's
        ``evidence`` — see ``test_permit_dev_alert_service.py`` for that half
        of the contract, still true and unaffected here.

        PERM-LEAK-02: none of that may survive into what
        ``_finalize_permit_result`` returns. That return value becomes this
        task's Celery result, read verbatim by ``get_permit_task_status``
        and, from there, by the web app and the AI agent — so `evidence`
        (and the presigned screenshot URL / Linear reference inside it) must
        never appear in it, regardless of whether Linear filing succeeded.
        """
        from src.workers.tasks import permit_automation

        created: list[str] = []

        async def create(title, description, **kwargs):
            created.append(title)
            return {"identifier": "ENG-777", "url": "https://linear.app/x/ENG-777"}

        _stub_service(monkeypatch, create)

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

        # Linear filing did run (the internal channel still gets the
        # identifier/URL — see test_permit_dev_alert_service.py)...
        assert created, "Linear filing should have run for this failure"
        # ...but nothing about it reaches the operator-facing result.
        assert "evidence" not in result["failure"]
        assert "ENG-777" not in str(result)
        assert "linear.app" not in str(result)

    async def test_finalize_leaves_a_success_untouched(self, monkeypatch):
        from src.workers.tasks import permit_automation

        async def boom(*args, **kwargs):
            raise RuntimeError("retry cleanup is down")

        monkeypatch.setattr(
            "src.services.permit_retry_service.cancel_pending_retries_for", boom
        )

        success = {"action": "enrolled_and_fetched", "document_id": 9}
        result = await permit_automation._finalize_permit_result(
            dict(success),
            carrier_id=7,
            permit_type="oregon",
            vehicle_id=42,
            user_id=3,
            task_id="task-abc",
            auto_retry=False,
        )

        assert result == success
