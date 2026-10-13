"""``send_new_pev_requests``: the first PEV email for requests opened elsewhere.

The driver portal's apply opens PEV requests in ``fleetmule-driver-api`` and
queues them here by name rather than emailing from that host (B5-12). Driven
against the test's real session, with only the email send stubbed: what is
under test is which requests are sent, and that a redelivery sends nothing
twice.
"""

from __future__ import annotations

import inspect
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from unittest.mock import patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.pev import (
    PevAttempt,
    PevAttemptMethod,
    PevRequest,
    PevRequestStatus,
)
from sqlalchemy.ext.asyncio import AsyncSession

from src.workers.tasks import pev_retry

_usdot = iter(range(7_710_001, 7_719_999))


async def _carrier(db: AsyncSession) -> Client:
    carrier = Client(
        name="PEV First Send Co",
        usdot_number=str(next(_usdot)),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _request(
    db: AsyncSession,
    carrier: Client,
    *,
    driver_status: DriverStatus = DriverStatus.screening,
    employer_email: str | None = "hr@oldtrucking.example.com",
    status: PevRequestStatus = PevRequestStatus.pending,
) -> PevRequest:
    driver = Driver(
        client_id=carrier.id,
        first_name="Jane",
        last_name="Doe",
        status=driver_status,
    )
    await driver.save(db)
    pev = PevRequest(
        driver_id=driver.id,
        client_id=carrier.id,
        employer_name="Old Trucking Co",
        employer_email=employer_email,
        status=status,
    )
    await pev.save(db)
    return pev


@pytest.fixture()
def sent(db: AsyncSession):
    """Stub the send the way the real one leaves a request: attempt + ``sent``."""
    calls: list[tuple[int, PevAttemptMethod]] = []

    async def send_pev_email(*, db, pev_request, method, **kwargs):
        calls.append((pev_request.id, method))
        attempt = PevAttempt(
            pev_request_id=pev_request.id,
            email_sent_to=pev_request.employer_email,
            method=method,
            sent_at=datetime.now(UTC),
            success=True,
        )
        await attempt.save(db)
        pev_request.status = PevRequestStatus.sent
        await pev_request.save(db)
        return attempt

    @asynccontextmanager
    async def session():
        yield db

    with (
        patch.object(pev_retry, "get_async_db", new=session),
        patch(
            "fleetmule_core.services.pev_service.pev_service.send_pev_email",
            new=send_pev_email,
        ),
    ):
        yield calls


class TestSendNewPevRequests:
    async def test_a_pending_request_is_sent_once_as_the_first_automatic_send(
        self, db: AsyncSession, sent: list
    ):
        carrier = await _carrier(db)
        pev = await _request(db, carrier)

        first = await pev_retry._send_new_pev_requests([pev.id], carrier.id)
        # A redelivery, or Celery's retry of the whole list.
        again = await pev_retry._send_new_pev_requests([pev.id], carrier.id)

        assert (first, again) == (1, 0)
        # ``auto`` is what starts the reminder cycle.
        assert sent == [(pev.id, PevAttemptMethod.auto)]

    async def test_a_request_already_delivered_is_not_sent_again(
        self, db: AsyncSession, sent: list
    ):
        """Pending with a successful attempt: a send whose save never landed."""
        carrier = await _carrier(db)
        pev = await _request(db, carrier)
        await PevAttempt(
            pev_request_id=pev.id,
            email_sent_to=pev.employer_email,
            method=PevAttemptMethod.auto,
            sent_at=datetime.now(UTC),
            success=True,
        ).save(db)

        assert await pev_retry._send_new_pev_requests([pev.id], carrier.id) == 0
        assert sent == []

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"employer_email": None},
            {"status": PevRequestStatus.sent},
            {"status": PevRequestStatus.completed},
            {"driver_status": DriverStatus.archived},
            {"driver_status": DriverStatus.terminated},
        ],
        ids=["no-email", "sent", "completed", "archived", "terminated"],
    )
    async def test_requests_that_must_not_go_out_are_left_alone(
        self, db: AsyncSession, sent: list, kwargs: dict
    ):
        carrier = await _carrier(db)
        pev = await _request(db, carrier, **kwargs)

        assert await pev_retry._send_new_pev_requests([pev.id], carrier.id) == 0
        assert sent == []

    async def test_an_id_from_another_carrier_is_ignored(
        self, db: AsyncSession, sent: list
    ):
        carrier = await _carrier(db)
        other = await _carrier(db)
        pev = await _request(db, other)

        assert await pev_retry._send_new_pev_requests([pev.id], carrier.id) == 0
        assert sent == []

    async def test_an_unknown_id_does_not_stop_the_rest(
        self, db: AsyncSession, sent: list
    ):
        carrier = await _carrier(db)
        pev = await _request(db, carrier)

        assert await pev_retry._send_new_pev_requests([987654, pev.id], carrier.id) == 1
        assert sent == [(pev.id, PevAttemptMethod.auto)]


def _core_queues_pev_sends() -> bool:
    from fleetmule_core.workers import dispatch

    return hasattr(dispatch, "enqueue_pev_sends")


@pytest.mark.skipif(
    not _core_queues_pev_sends(),
    reason="the pinned fleetmule-core predates enqueue_pev_sends",
)
class TestCoreQueuesThisTask:
    """fleetmule-core queues this task by name from the driver portal's apply;
    the name, the keyword arguments and the queue it sends are a contract with
    the task registered here."""

    def test_the_name_is_this_tasks(self) -> None:
        from fleetmule_core.workers.dispatch import PEV_SEND_TASK_NAME

        from src.workers.celery_app import app

        assert PEV_SEND_TASK_NAME == pev_retry.send_new_pev_requests.name
        assert PEV_SEND_TASK_NAME in app.tasks

    def test_the_keyword_arguments_are_its_parameters(self) -> None:
        from fleetmule_core.workers import dispatch

        with patch.object(dispatch, "send_task") as send:
            dispatch.enqueue_pev_sends(pev_request_ids=[1], client_id=2)

        sent = set(send.call_args.kwargs["kwargs"])
        params = set(inspect.signature(pev_retry.send_new_pev_requests.run).parameters)
        assert sent == params

    def test_the_queue_is_one_a_worker_consumes(self) -> None:
        from fleetmule_core.workers.dispatch import PEV_SEND_QUEUE

        from src.workers.celery_app import app

        assert PEV_SEND_QUEUE == app.conf.task_default_queue
