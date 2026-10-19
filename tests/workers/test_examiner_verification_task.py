"""Celery auto-verify of a medical card's examiner (NRCME-4).

The registry is never called: ``src.services.nrcme.verify_examiner`` is
replaced, S3 is an in-memory fake and the broker is never reached.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from fnmatch import fnmatch
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
from celery.exceptions import Retry
from fleetmule_core.integrations import nrcme

from src.services import examiner_verification as service
from src.services import nrcme as nrcme_service
from src.workers.tasks import examiner_verification as task_module
from tests.conftest import requires_registry_correction_core
from tests.integration.test_document_examiner_verification import (  # noqa: F401
    NR,
    _document,
    _registry_docs,
    _rows,
    _setup,
    lookups,
    s3,
)

TASK_NAME = "src.workers.tasks.examiner_verification.verify_medical_card_examiner"


@pytest.fixture(autouse=True)
def _task_session(db, monkeypatch):
    @asynccontextmanager
    async def _fake_db():
        yield db

    monkeypatch.setattr(task_module, "get_async_db", _fake_db)


@pytest.fixture(autouse=True)
def capsolver(monkeypatch):
    monkeypatch.setattr(service, "capsolver_configured", lambda: True)


@pytest.fixture(autouse=True)
def rescan(monkeypatch):
    from src.workers.tasks import driver_post_save

    fake = MagicMock()
    monkeypatch.setattr(driver_post_save.run_compliance_scan, "delay", fake)
    return fake


class TestRegistration:
    def test_task_is_registered_on_the_default_queue(self):
        from src.workers.celery_app import AGENT_TASK_GLOBS, app

        assert "src.workers.tasks.examiner_verification" in app.conf.include
        assert TASK_NAME in app.tasks
        assert app.amqp.router.route({}, TASK_NAME)["queue"].name == "celery"
        assert not any(fnmatch(TASK_NAME, glob) for glob in AGENT_TASK_GLOBS)
        assert TASK_NAME not in app.conf.task_routes


class TestVerifyBody:
    async def test_verifies_once(self, db, admin_user, s3, lookups):
        carrier, _driver, card = await _setup(db, admin_user, "9530001", s3)

        result = await task_module._verify(card.id, carrier.id, "upload")

        assert result == {"status": "verified", "outcome": "verified"}
        rows = await _rows(db, carrier)
        assert len(rows) == 1
        assert rows[0].source == "upload"
        assert rows[0].checked_by_user_id is None
        assert len(lookups) == 1
        assert len(await _registry_docs(db, carrier)) == 1

    async def test_second_run_for_the_same_triple_does_no_lookup(
        self, db, admin_user, s3, lookups
    ):
        carrier, _driver, card = await _setup(db, admin_user, "9530002", s3)

        first = await task_module._verify(card.id, carrier.id, "upload")
        second = await task_module._verify(card.id, carrier.id, "backfill")

        assert first["status"] == "verified"
        assert second == {"status": "already_verified"}
        assert len(lookups) == 1
        assert len(await _rows(db, carrier)) == 1
        assert len(await _registry_docs(db, carrier)) == 1

    async def test_changed_exam_date_is_a_new_check(self, db, admin_user, s3, lookups):
        carrier, _driver, card = await _setup(db, admin_user, "9530003", s3)
        await task_module._verify(card.id, carrier.id, "upload")
        card.extracted_data = {"registry_number": NR, "exam_date": "2026-04-01"}
        await card.save(db)

        result = await task_module._verify(card.id, carrier.id, "upload")

        assert result["status"] == "verified"
        assert len(lookups) == 2
        assert len(await _rows(db, carrier)) == 2

    async def test_missing_or_other_carrier_document(self, db, admin_user, s3, lookups):
        carrier, _driver, card = await _setup(db, admin_user, "9530004", s3)

        missing = {"status": "missing"}
        assert await task_module._verify(card.id + 999, carrier.id, "upload") == missing
        assert await task_module._verify(card.id, carrier.id + 999, "upload") == missing
        assert lookups == []

    async def test_no_longer_eligible_is_skipped(
        self, db, admin_user, s3, lookups, monkeypatch
    ):
        carrier, driver, card = await _setup(db, admin_user, "9530005", s3)
        no_number = await _document(
            db, carrier, driver, s3, extracted_data={"registry_number": "123"}
        )
        cdl = await _document(
            db,
            carrier,
            driver,
            s3,
            document_type="CDL Front",
            extracted_data={"registry_number": NR},
        )

        for doc in (no_number, cdl):
            result = await task_module._verify(doc.id, carrier.id, "upload")
            assert result == {"status": "skipped"}
        monkeypatch.setattr(service, "capsolver_configured", lambda: False)
        result = await task_module._verify(card.id, carrier.id, "upload")
        assert result == {"status": "skipped"}
        assert lookups == []
        assert await _rows(db, carrier) == []

    @requires_registry_correction_core
    async def test_low_confidence_card_is_skipped_without_lookup(
        self, db, admin_user, s3, lookups
    ):
        carrier, _driver, card = await _setup(db, admin_user, "9530007", s3)
        card.extracted_data = {
            "registry_number": NR,
            "exam_date": "2026-03-01",
            "registry_number_confidence": 0.4,
        }
        await card.save(db)

        result = await task_module._verify(card.id, carrier.id, "upload")

        assert result == {"status": "skipped"}
        assert lookups == []
        assert await _rows(db, carrier) == []
        assert await _registry_docs(db, carrier) == []

    async def test_registry_failure_propagates_and_persists_nothing(
        self, db, admin_user, s3, monkeypatch
    ):
        carrier, _driver, card = await _setup(db, admin_user, "9530006", s3)

        async def boom(*_a, **_k):
            raise nrcme.NrcmeUnavailableError(detail="503")

        monkeypatch.setattr(nrcme_service, "verify_examiner", boom)

        with pytest.raises(nrcme.NrcmeUnavailableError):
            await task_module._verify(card.id, carrier.id, "upload")
        assert await _rows(db, carrier) == []
        assert await _registry_docs(db, carrier) == []


class _FakeTask:
    max_retries = 3

    def __init__(self, retries: int) -> None:
        self.request = MagicMock(retries=retries)
        self.retry_kwargs: dict | None = None

    def retry(self, **kwargs):
        self.retry_kwargs = kwargs
        return Retry()


class TestRetries:
    @pytest.mark.parametrize(("attempt", "countdown"), [(0, 300), (1, 900), (2, 2700)])
    def test_registry_failure_is_retried_with_backoff(self, attempt, countdown):
        fake = _FakeTask(attempt)
        exc = nrcme.NrcmeAuthError(detail="solver down")

        with pytest.raises(Retry):
            task_module._retry_or_give_up(fake, exc, 1, 2)

        assert fake.retry_kwargs["countdown"] == countdown
        assert fake.retry_kwargs["exc"] is exc

    def test_gives_up_after_the_last_retry(self):
        fake = _FakeTask(3)

        result = task_module._retry_or_give_up(
            fake, nrcme.NrcmeUnavailableError(detail="503"), 1, 2
        )

        assert result == {"status": "registry_unavailable"}
        assert fake.retry_kwargs is None

    def test_task_body_retries_on_a_registry_error(self, monkeypatch):
        """The wrapper turns a ``NrcmeError`` from the body into a retry."""

        def _raise(coro):
            coro.close()
            raise nrcme.NrcmeUnavailableError(detail="503")

        monkeypatch.setattr(task_module, "run_async", _raise)
        retried = MagicMock(side_effect=Retry())
        monkeypatch.setattr(task_module.verify_medical_card_examiner, "retry", retried)

        with pytest.raises(Retry):
            task_module.verify_medical_card_examiner.run(1, 2, "upload")

        assert retried.call_args.kwargs["countdown"] == 300


class TestComplianceRescan:
    def _run_with(self, monkeypatch, result: dict):
        def _fake(coro):
            coro.close()
            return result

        monkeypatch.setattr(task_module, "run_async", _fake)
        return task_module.verify_medical_card_examiner.run(1, 2, "upload")

    def test_verified_triggers_exactly_one_rescan(self, monkeypatch, rescan):
        self._run_with(monkeypatch, {"status": "verified", "outcome": "verified"})
        rescan.assert_called_once_with(2)

    @pytest.mark.parametrize("status", ["already_verified", "skipped", "missing"])
    def test_other_results_do_not_rescan(self, monkeypatch, rescan, status):
        self._run_with(monkeypatch, {"status": status})
        rescan.assert_not_called()


class TestAlertSyncFailure:
    @pytest_asyncio.fixture(autouse=True)
    async def _rollback_only_expires(self, db, monkeypatch):
        """Stand in for a real rollback of just the failed sync.

        The shared ``db`` fixture joins the test's outer transaction, so a real
        ``rollback()`` would also wipe the test's setup and the "committed" row.
        What matters here is its ORM effect: every loaded object is expired.
        """

        async def rollback():
            db.expire_all()

        monkeypatch.setattr(db, "rollback", rollback)

    async def test_a_failing_alert_sync_still_verifies_and_files_the_pdf(
        self, db, admin_user, s3, lookups, monkeypatch
    ):
        from fleetmule_core.services import compliance_service

        async def broken(*_a, **_k):
            raise RuntimeError("alert sync down")

        monkeypatch.setattr(compliance_service, "sync_examiner_alert", broken)
        carrier, _driver, card = await _setup(db, admin_user, "9530002", s3)

        result = await task_module._verify(card.id, carrier.id, "upload")

        assert result == {"status": "verified", "outcome": "verified"}
        await db.refresh(carrier)
        assert len(await _rows(db, carrier)) == 1
        assert len(await _registry_docs(db, carrier)) == 1


class TestAcrossDocuments:
    async def test_rescanned_card_does_not_look_up_again(
        self, db, admin_user, s3, lookups
    ):
        carrier, driver, card = await _setup(db, admin_user, "9530010", s3)
        again = await _document(
            db,
            carrier,
            driver,
            s3,
            extracted_data={"registry_number": NR, "exam_date": "2026-03-01"},
        )

        first = await task_module._verify(card.id, carrier.id, "upload")
        second = await task_module._verify(again.id, carrier.id, "upload")

        assert first["status"] == "verified"
        assert second["status"] == "already_verified"
        assert len(lookups) == 1
        # The re-scanned card gets its own row (a copy), and no second PDF.
        rows = await _rows(db, carrier)
        assert {r.document_id for r in rows} == {card.id, again.id}
        assert len(await _registry_docs(db, carrier)) == 1


def test_retry_countdowns_stay_under_the_redis_visibility_timeout():
    assert max(task_module.RETRY_COUNTDOWNS) < 3600
