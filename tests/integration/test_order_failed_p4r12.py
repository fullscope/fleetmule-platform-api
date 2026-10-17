"""P4R-12: real order failures emit ``screening_order_failed`` and open one task.

The two producers that used to send ``notify_screening_complete(passed=False)``
- the MVR provider webhook's cancelled/error branch and the Starpoint TTL
expiry - now also emit the honest event, which is what ``order_failed_task``
listens to. Real producers, the real handler.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip(
    "fleetmule_core.services.screening_order_failure",
    reason="fleetmule-core pin predates P4R-12",
)

from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.domain_event import DomainEvent
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.task import Task
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.order_failure_events import (
    record_order_failed,
    record_order_failed_from_exception,
)
from src.workers.tasks import event_handlers
from tests.integration.test_webhooks import (
    _TAZWORKS_URL,
    _TW_ORDER_GUID,
    _make_tw_session_factory,
    _tw_payload,
)
from tests.workers.test_event_handlers import _ctx


@pytest.fixture
async def carrier(db: AsyncSession) -> Carrier:
    c = Carrier(name="Failing Orders LLC", usdot_number="9400123", driver_count=0)
    await c.save(db)
    return c


@pytest.fixture
async def driver(db: AsyncSession, carrier: Carrier) -> Driver:
    d = Driver(
        client_id=carrier.id,
        first_name="Fail",
        last_name="Order",
        email="fail.order@example.com",
        mvr_order_id=_TW_ORDER_GUID,
        mvr_provider="tazworks",
        mvr_status="pending",
        status=DriverStatus.background_check,
    )
    await d.save(db)
    return d


async def _failed_events(db: AsyncSession) -> list[DomainEvent]:
    return [
        e
        for e in (await db.exec(select(DomainEvent))).all()
        if e.event_type == "screening_order_failed"
    ]


async def _handle(db, carrier, event) -> dict:
    return await event_handlers.order_failed_task(db, await _ctx(db, carrier, event))


async def _tasks(db: AsyncSession) -> list[Task]:
    return list((await db.exec(select(Task))).all())


class TestMvrWebhookCancelled:
    async def _deliver(self, client: AsyncClient, db, raw_status: str) -> int:
        mock_mvr = MagicMock()
        mock_mvr.get_order_status = AsyncMock(
            return_value={"orderDetail": {"status": raw_status}}
        )
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=None)
        with (
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _make_tw_session_factory(db),
            ),
            patch(
                "fleetmule_core.services.mvr_service.get_mvr_service",
                return_value=mock_mvr,
            ),
        ):
            resp = await client.post(
                _TAZWORKS_URL, json=_tw_payload("order.canceled", _TW_ORDER_GUID)
            )
        return resp.status_code

    async def test_a_cancelled_order_emits_one_event_and_opens_one_task(
        self, client: AsyncClient, db: AsyncSession, carrier, driver
    ):
        assert await self._deliver(client, db, "canceled") == 200
        # The provider redelivers: still one occurrence.
        assert await self._deliver(client, db, "canceled") == 200

        events = await _failed_events(db)
        assert len(events) == 1
        assert events[0].entity_id == driver.id
        assert events[0].payload == {
            "screening_type": "mvr",
            "reason_code": "cancelled",
            "provider": "tazworks",
        }

        assert (await _handle(db, carrier, events[0]))["created"] == 1
        assert len(await _tasks(db)) == 1

    async def test_a_provider_error_status_is_a_failure_with_its_own_code(
        self, client: AsyncClient, db: AsyncSession, carrier, driver
    ):
        assert await self._deliver(client, db, "internal-error") == 200
        (event,) = await _failed_events(db)
        assert event.payload["reason_code"] == "provider_error"

    async def test_a_flagged_result_is_not_a_failed_order(
        self, client: AsyncClient, db: AsyncSession, carrier, driver
    ):
        await self._deliver(client, db, "complete")
        assert await _failed_events(db) == []


class TestStarpointTtlExpiry:
    async def test_an_aged_out_order_emits_one_event_and_opens_one_task(
        self, db: AsyncSession, carrier, driver
    ):
        from src.workers.tasks.starpoint_mvr_poll import _age_out_starpoint_mvr

        driver.mvr_provider = "starpoint"
        driver.mvr_ordered_at = datetime.now(UTC) - timedelta(days=10)
        await driver.save(db)

        await _age_out_starpoint_mvr(db, driver)
        # The poll visits the same driver again only if the write failed to
        # stick; the key makes a second attempt a no-op regardless.
        await _age_out_starpoint_mvr(db, driver)

        events = await _failed_events(db)
        assert len(events) == 1
        assert events[0].payload == {
            "screening_type": "mvr",
            "reason_code": "ttl_expiry",
            "provider": "starpoint",
        }
        assert (await _handle(db, carrier, events[0]))["created"] == 1
        assert len(await _tasks(db)) == 1


class TestTheHelper:
    async def test_it_degrades_when_the_event_cannot_be_written(
        self, db: AsyncSession, carrier, driver
    ):
        """Recording a failure must never be what breaks the failure path."""
        with patch(
            "fleetmule_core.services.screening_order_failure.record_order_failure",
            new=AsyncMock(side_effect=RuntimeError("boom")),
        ):
            assert (
                await record_order_failed(
                    db,
                    driver,
                    screening_type="mvr",
                    reason_code="cancelled",
                    provider="tazworks",
                )
                is False
            )

    async def test_an_untagged_exception_records_nothing(
        self, db: AsyncSession, carrier, driver
    ):
        assert (
            await record_order_failed_from_exception(db, ValueError("x"), driver)
            is False
        )
        assert await _failed_events(db) == []

    async def test_a_tagged_exception_is_recorded_after_a_rollback(
        self, db: AsyncSession, carrier, driver
    ):
        from fleetmule_core.services.screening_order_failure import (
            mark_order_failure,
        )

        exc = mark_order_failure(
            ValueError("provider said no"),
            screening_type="mvr",
            reason_code="provider_rejected",
            provider="accusource",
        )
        # The suite's session joins an outer transaction, where a real rollback
        # would undo the fixtures and leak the commit into later tests.
        with patch.object(db, "rollback", new=AsyncMock()) as rollback:
            assert await record_order_failed_from_exception(db, exc, driver) is True
        rollback.assert_awaited_once()
        (event,) = await _failed_events(db)
        assert event.payload["reason_code"] == "provider_rejected"


class TestRunMvrEndpointErrorBranch:
    async def _run(self, db, carrier, driver, error):
        from fastapi import HTTPException

        from src.api.v1.endpoints.candidates import _run_mvr_and_debit

        user = MagicMock()
        user.id = 1
        # The suite's session joins an outer transaction, where a rollback
        # would also undo the fixtures; production's rollback is the real one.
        with patch.object(db, "rollback", new=AsyncMock()) as rollback:
            with pytest.raises(HTTPException) as caught:
                await _run_mvr_and_debit(
                    db,
                    current_user=user,
                    client=carrier,
                    candidate=driver,
                    order_fn=AsyncMock(side_effect=error),
                    charge=False,
                )
        return caught.value, rollback

    async def test_a_provider_stage_failure_is_recorded_and_still_answers_the_error(
        self, db: AsyncSession, carrier, driver
    ):
        from fleetmule_core.exceptions import ValidationError
        from fleetmule_core.services.screening_order_failure import (
            mark_order_failure,
        )

        error = mark_order_failure(
            ValidationError("MVR screening is not configured on this server"),
            screening_type="mvr",
            reason_code="provider_not_configured",
            provider="tazworks",
        )
        exc, rollback = await self._run(db, carrier, driver, error)
        assert exc.status_code >= 400
        # The failed order's half-written state goes; only the event is kept.
        rollback.assert_awaited_once()
        (event,) = await _failed_events(db)
        assert event.payload["reason_code"] == "provider_not_configured"
        assert event.entity_id == driver.id

    async def test_a_plain_validation_error_records_nothing(
        self, db: AsyncSession, carrier, driver
    ):
        from fleetmule_core.exceptions import ValidationError

        await self._run(
            db,
            carrier,
            driver,
            ValidationError("FCRA and PSP consents are required before running MVR"),
        )
        assert await _failed_events(db) == []

    async def test_the_licence_refusal_is_never_an_order_failure(
        self, db: AsyncSession, carrier, driver
    ):
        from fleetmule_core.services.screening_license_check import (
            LicenseMismatchError,
        )

        exc, _ = await self._run(
            db,
            carrier,
            driver,
            LicenseMismatchError(
                ordered_license_number="D1111111",
                from_record=True,
                cdl_license_number="D2222222",
                cdl_document_id=1,
                purpose="MVR",
            ),
        )
        assert exc.status_code == 409
        assert await _failed_events(db) == []
