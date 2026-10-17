"""A prohibited result found by the consent poll takes the same urgent,
human-only follow-up as the browser path (P4R-25): urgent notice + owned task,
review without a second notice, one shared claim, claim released on failure.

The poll only ever resolves *full* queries; limited results reach the same
follow-up through the browser path (test_clearinghouse_result_claims.py and
test_clearinghouse_browser_followup.py cover limited).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

FOLLOWUP = "src.services.clearinghouse_result_followup"


def _driver():
    d = MagicMock()
    d.id = 6581
    d.client_id = 6
    d.first_name = "Lorenzo"
    d.last_name = "Gastelum"
    d.license_number = "B-1234567"
    d.clearinghouse_query_id = "known-uuid"
    d.status = None
    d.save = AsyncMock()
    return d


def _exec_result(items):
    r = MagicMock()
    r.all.return_value = items
    return r


class _Poll:
    def __init__(self, result, *, claim=True, prohibited_error=None):
        self.driver = _driver()
        self.result = result
        self.prohibited = AsyncMock(side_effect=prohibited_error)
        self.review = MagicMock()
        self.release = MagicMock()
        self.claim_mock = MagicMock(return_value=claim)

    async def run(self):
        db = MagicMock()
        db.exec = AsyncMock(side_effect=[_exec_result([self.driver]), _exec_result([])])
        db.rollback = AsyncMock()
        db.commit = AsyncMock()
        self.db = db
        db_ctx = MagicMock()
        db_ctx.__aenter__ = AsyncMock(return_value=db)
        db_ctx.__aexit__ = AsyncMock(return_value=False)

        service = MagicMock()
        service.is_configured.return_value = True
        service.find_query_ids = AsyncMock(return_value={})
        service.check_pending_queries = AsyncMock(
            return_value=[
                SimpleNamespace(
                    query_id="known-uuid",
                    resolved=True,
                    result=self.result,
                    screenshot_bytes=None,
                    pdf_bytes=None,
                    indeterminate=False,
                )
            ]
        )
        activity = MagicMock()
        activity.save = AsyncMock()
        review_task = MagicMock()
        review_task.delay = self.review
        with (
            patch(
                "src.workers.tasks.clearinghouse_consent_poll.get_async_db",
                return_value=db_ctx,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.get_clearinghouse_check",
                return_value=service,
            ),
            patch(
                "fleetmule_core.integrations.clearinghouse.DriverQueryLookup",
                new=SimpleNamespace,
                create=True,
            ),
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review",
                new=review_task,
            ),
            patch(
                "fleetmule_core.services.hiring_service.maybe_auto_advance",
                new=AsyncMock(),
            ),
            patch(
                "fleetmule_core.models.candidate.CandidateActivity",
                return_value=activity,
            ),
            patch(f"{FOLLOWUP}.claim_result_once", new=self.claim_mock),
            patch(f"{FOLLOWUP}.release_result_claim", new=self.release),
            patch(f"{FOLLOWUP}.handle_prohibited_result", new=self.prohibited),
        ):
            from src.workers.tasks.clearinghouse_consent_poll import (
                _poll_clearinghouse_consents,
            )

            await _poll_clearinghouse_consents()
        return self


class TestConsentPollProhibited:
    async def test_prohibited_is_urgent_and_review_sends_no_second_notice(self):
        p = await _Poll("prohibited").run()

        p.prohibited.assert_awaited_once()
        assert p.prohibited.await_args.kwargs["query_type"] == "full"
        assert p.prohibited.await_args.kwargs["query_ref"] == "known-uuid"
        p.review.assert_called_once_with(
            driver_id=6581, screening_type="clearinghouse", send_notification=False
        )

    async def test_prohibited_is_recorded_on_the_driver(self):
        from fleetmule_core.models.driver import ClearinghouseResult

        p = await _Poll("prohibited").run()

        assert p.driver.clearinghouse_result == ClearinghouseResult.prohibited

    async def test_not_prohibited_keeps_the_ordinary_review_notice(self):
        p = await _Poll("not_prohibited").run()

        p.prohibited.assert_not_awaited()
        p.review.assert_called_once_with(
            driver_id=6581, screening_type="clearinghouse", send_notification=True
        )

    async def test_claim_key_matches_the_browser_path_key(self):
        from src.services import clearinghouse_result_followup as f

        p = await _Poll("prohibited").run()

        assert p.claim_mock.call_args.args[1] == f.result_claim_key(
            6581, "full", "known-uuid"
        )

    async def test_result_already_announced_by_another_path_is_not_repeated(self):
        p = await _Poll("prohibited", claim=False).run()

        p.prohibited.assert_not_awaited()
        p.review.assert_not_called()
        p.release.assert_not_called()

    async def test_followup_failure_releases_the_claim_and_keeps_the_result(self):
        from fleetmule_core.models.driver import ClearinghouseResult

        p = await _Poll("prohibited", prohibited_error=RuntimeError("boom")).run()

        p.release.assert_called_once()
        assert p.release.call_args.args[1].endswith(":6581:full:known-uuid")
        p.db.rollback.assert_awaited()
        p.review.assert_not_called()
        assert p.driver.clearinghouse_result == ClearinghouseResult.prohibited
