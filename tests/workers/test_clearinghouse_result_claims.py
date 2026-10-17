"""Claim/dedup behaviour of the shared Clearinghouse result follow-up (P4R-25).

Covers the Redis SET NX claim, its fail-open branch, the client being closed,
the claim being released when the follow-up fails, and limited/full routing.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.services import clearinghouse_result_followup as f

URL = "redis://example.invalid:6379/0"


class TestClaimResultOnce:
    def test_set_nx_with_ttl_wins_the_claim_and_closes_the_client(self):
        client = MagicMock()
        client.set.return_value = True
        with patch("redis.from_url", return_value=client) as from_url:
            assert f.claim_result_once(URL, "k") is True

        from_url.assert_called_once_with(URL)
        client.set.assert_called_once_with("k", "1", nx=True, ex=7 * 24 * 3600)
        client.close.assert_called_once()

    def test_second_claim_of_the_same_key_is_refused(self):
        client = MagicMock()
        client.set.return_value = None  # SET NX on an existing key
        with patch("redis.from_url", return_value=client):
            assert f.claim_result_once(URL, "k") is False

        client.close.assert_called_once()

    def test_redis_error_fails_open_and_still_closes_the_client(self):
        client = MagicMock()
        client.set.side_effect = ConnectionError("down")
        with patch("redis.from_url", return_value=client):
            assert f.claim_result_once(URL, "k") is True

        client.close.assert_called_once()

    def test_unreachable_redis_at_connect_fails_open(self):
        with patch("redis.from_url", side_effect=ConnectionError("down")):
            assert f.claim_result_once(URL, "k") is True

    def test_no_redis_url_fails_open_without_connecting(self):
        with patch("redis.from_url") as from_url:
            assert f.claim_result_once(None, "k") is True

        from_url.assert_not_called()


class TestReleaseResultClaim:
    def test_deletes_the_key_and_closes_the_client(self):
        client = MagicMock()
        with patch("redis.from_url", return_value=client):
            f.release_result_claim(URL, "k")

        client.delete.assert_called_once_with("k")
        client.close.assert_called_once()

    def test_no_redis_is_a_no_op(self):
        with patch("redis.from_url") as from_url:
            f.release_result_claim(None, "k")

        from_url.assert_not_called()

    def test_redis_error_is_swallowed(self):
        client = MagicMock()
        client.delete.side_effect = ConnectionError("down")
        with patch("redis.from_url", return_value=client):
            f.release_result_claim(URL, "k")

        client.close.assert_called_once()


def _driver():
    d = MagicMock()
    d.id = 7
    d.client_id = 3
    d.first_name = "Pat"
    d.last_name = "Lee"
    return d


class TestRunCompletedFollowup:
    async def _run(self, query_type, result, *, claim=True, prohibited_error=None):
        prohibited = AsyncMock(side_effect=prohibited_error)
        notify = AsyncMock()
        review = MagicMock()
        release = MagicMock()
        db = MagicMock()
        db.commit = AsyncMock()
        exc = None
        with (
            patch.object(f, "claim_result_once", return_value=claim),
            patch.object(f, "release_result_claim", new=release),
            patch.object(f, "handle_prohibited_result", new=prohibited),
            patch(
                "fleetmule_core.services.notification_service."
                "notify_screening_complete",
                new=notify,
            ),
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review.delay",
                new=review,
            ),
        ):
            try:
                await f.run_completed_followup(
                    db,
                    driver=_driver(),
                    query_type=query_type,
                    result=result,
                    query_ref="q-9",
                    redis_url=URL,
                )
            except Exception as e:
                exc = e
        return prohibited, notify, review, release, exc

    async def test_full_prohibited_is_urgent_and_review_sends_no_notice(self):
        prohibited, notify, review, _, _ = await self._run("full", "prohibited")

        prohibited.assert_awaited_once()
        review.assert_called_once_with(
            driver_id=7, screening_type="clearinghouse", send_notification=False
        )
        notify.assert_not_awaited()

    async def test_limited_prohibited_is_urgent_with_no_review_or_passed_notice(
        self,
    ):
        prohibited, notify, review, _, _ = await self._run("limited", "prohibited")

        prohibited.assert_awaited_once()
        review.assert_not_called()
        notify.assert_not_awaited()

    async def test_full_not_prohibited_review_sends_the_notice(self):
        prohibited, _, review, _, _ = await self._run("full", "not_prohibited")

        prohibited.assert_not_awaited()
        review.assert_called_once_with(
            driver_id=7, screening_type="clearinghouse", send_notification=True
        )

    async def test_limited_not_found_notifies_directly(self):
        _, notify, review, _, _ = await self._run("limited", "not_found")

        notify.assert_awaited_once()
        assert notify.await_args.kwargs["passed"] is False
        review.assert_not_called()

    async def test_lost_claim_does_nothing_and_releases_nothing(self):
        prohibited, _, review, release, exc = await self._run(
            "full", "prohibited", claim=False
        )

        assert exc is None
        prohibited.assert_not_awaited()
        review.assert_not_called()
        release.assert_not_called()

    async def test_failure_after_the_claim_deletes_it_and_reraises(self):
        _, _, review, release, exc = await self._run(
            "full", "prohibited", prohibited_error=RuntimeError("boom")
        )

        assert isinstance(exc, RuntimeError)
        release.assert_called_once_with(URL, f.result_claim_key(7, "full", "q-9"))
        review.assert_not_called()


@pytest.mark.parametrize("qt", ["full", "limited"])
def test_claim_key_is_per_query_type(qt):
    assert f.result_claim_key(1, qt, "q") == f"p4r25:ch-result:1:{qt}:q"
