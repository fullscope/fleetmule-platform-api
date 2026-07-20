"""Tests for the video-dispatch enqueue site in
src/workers/tasks/safety_event_sync.py::_dispatch_safety_notifications.

Covers the fix for the "forward camera only, never inward" bug: instead of
a single Celery task handling up to 5 safety events (and therefore up to 15
video downloads/uploads) within one soft_time_limit, dispatch now sends one
``notifications.send_safety_event_videos`` task per event, each with a
single-element ``safety_event_ids`` list.

- One event with media_urls -> exactly one send_task call, args a
  1-element list.
- Multiple events with media_urls -> one send_task call per event (not one
  call for the whole batch).
- Capped at MAX_VIDEO_EVENTS (5): events beyond the cap are not dispatched.
- Events without media_urls never trigger a dispatch.
- A dispatch failure for one event (send_task raises) does not prevent
  dispatch for the other events in the batch.
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationRegion,
    IntegrationStatus,
    TelematicsProvider,
)
from fleetmule_core.models.safety_event import SafetyEvent, SafetyEventState
from sqlmodel.ext.asyncio.session import AsyncSession


@pytest_asyncio.fixture
async def carrier(db: AsyncSession) -> Client:
    c = Client(name="Safety Sync Test Carrier", usdot_number="8882222")
    await c.save(db)
    return c


@pytest_asyncio.fixture
async def integration(db: AsyncSession, carrier: Client) -> CarrierIntegration:
    i = CarrierIntegration(
        client_id=carrier.id,
        provider=TelematicsProvider.samsara,
        api_token_encrypted="encrypted-token",
        region=IntegrationRegion.us,
        status=IntegrationStatus.active,
    )
    await i.save(db)
    return i


async def _make_event(
    db: AsyncSession,
    carrier: Client,
    integration: CarrierIntegration,
    *,
    external_event_id: str,
    media_urls: list[str] | None,
) -> SafetyEvent:
    now = datetime.now(UTC)
    evt = SafetyEvent(
        client_id=carrier.id,
        integration_id=integration.id,
        external_event_id=external_event_id,
        event_state=SafetyEventState.needs_review,
        behavior_labels=["mobileUsage"],
        event_time=now,
        created_at_source=now,
        asset_name="Truck 7",
        media_urls=media_urls,
    )
    await evt.save(db)
    return evt


def _mock_celery_send_task(mock_send_task: MagicMock) -> tuple:
    """Return the two patches needed to mock the celery dispatch call site."""
    mock_celery_app = MagicMock()
    mock_celery_app.send_task = mock_send_task
    mock_celery_module = MagicMock()
    mock_celery_module.current_app = mock_celery_app
    return patch.dict("sys.modules", {"celery": mock_celery_module})


class TestDispatchSafetyVideoTasks:
    async def test_single_event_with_video_dispatches_one_task_with_single_element_list(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
    ):
        from src.workers.tasks.safety_event_sync import _dispatch_safety_notifications

        evt = await _make_event(
            db,
            carrier,
            integration,
            external_event_id="evt-1",
            media_urls=["https://samsara.example.com/forward.mp4"],
        )

        mock_send_task = MagicMock()
        with (
            patch(
                "fleetmule_core.services.notification_service.notify_client_users_rbac",
                new=AsyncMock(),
            ),
            _mock_celery_send_task(mock_send_task),
        ):
            await _dispatch_safety_notifications(db, carrier.id, [evt], integration.id)

        mock_send_task.assert_called_once()
        call = mock_send_task.call_args
        assert call.args[0] == "notifications.send_safety_event_videos"
        assert call.kwargs["args"] == [carrier.id, [evt.id], integration.id]

    async def test_multiple_events_dispatch_one_task_per_event(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
    ):
        """Previously a single send_task call carried up to 5 event ids in
        one list; now each event gets its own task/call."""
        from src.workers.tasks.safety_event_sync import _dispatch_safety_notifications

        events = [
            await _make_event(
                db,
                carrier,
                integration,
                external_event_id=f"evt-multi-{i}",
                media_urls=[f"https://samsara.example.com/video-{i}.mp4"],
            )
            for i in range(3)
        ]

        mock_send_task = MagicMock()
        with (
            patch(
                "fleetmule_core.services.notification_service.notify_client_users_rbac",
                new=AsyncMock(),
            ),
            _mock_celery_send_task(mock_send_task),
        ):
            await _dispatch_safety_notifications(db, carrier.id, events, integration.id)

        assert mock_send_task.call_count == 3
        dispatched_ids = [
            call.kwargs["args"][1][0] for call in mock_send_task.call_args_list
        ]
        assert sorted(dispatched_ids) == sorted(e.id for e in events)
        # Every call must carry a single-element safety_event_ids list.
        for call in mock_send_task.call_args_list:
            assert len(call.kwargs["args"][1]) == 1

    async def test_caps_dispatch_at_max_video_events(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
    ):
        from src.workers.tasks.safety_event_sync import _dispatch_safety_notifications

        events = [
            await _make_event(
                db,
                carrier,
                integration,
                external_event_id=f"evt-cap-{i}",
                media_urls=[f"https://samsara.example.com/video-{i}.mp4"],
            )
            for i in range(7)
        ]

        mock_send_task = MagicMock()
        with (
            patch(
                "fleetmule_core.services.notification_service.notify_client_users_rbac",
                new=AsyncMock(),
            ),
            _mock_celery_send_task(mock_send_task),
        ):
            await _dispatch_safety_notifications(db, carrier.id, events, integration.id)

        assert mock_send_task.call_count == 5

    async def test_events_without_media_urls_are_never_dispatched(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
    ):
        from src.workers.tasks.safety_event_sync import _dispatch_safety_notifications

        evt_no_video = await _make_event(
            db,
            carrier,
            integration,
            external_event_id="evt-no-video",
            media_urls=None,
        )

        mock_send_task = MagicMock()
        with (
            patch(
                "fleetmule_core.services.notification_service.notify_client_users_rbac",
                new=AsyncMock(),
            ),
            _mock_celery_send_task(mock_send_task),
        ):
            await _dispatch_safety_notifications(
                db, carrier.id, [evt_no_video], integration.id
            )

        mock_send_task.assert_not_called()

    async def test_dispatch_failure_for_one_event_does_not_block_others(
        self,
        db: AsyncSession,
        carrier: Client,
        integration: CarrierIntegration,
    ):
        """send_task raising for one event's dispatch must not prevent the
        other events in the same batch from being dispatched."""
        from src.workers.tasks.safety_event_sync import _dispatch_safety_notifications

        events = [
            await _make_event(
                db,
                carrier,
                integration,
                external_event_id=f"evt-fail-{i}",
                media_urls=[f"https://samsara.example.com/video-{i}.mp4"],
            )
            for i in range(3)
        ]

        mock_send_task = MagicMock(
            side_effect=[RuntimeError("broker unavailable"), None, None]
        )
        with (
            patch(
                "fleetmule_core.services.notification_service.notify_client_users_rbac",
                new=AsyncMock(),
            ),
            _mock_celery_send_task(mock_send_task),
        ):
            # Must not raise despite the first call failing.
            await _dispatch_safety_notifications(db, carrier.id, events, integration.id)

        assert mock_send_task.call_count == 3
