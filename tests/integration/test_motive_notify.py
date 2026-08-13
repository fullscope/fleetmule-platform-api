"""End-to-end: a Motive webhook must produce a real notification."""

import pytest


@pytest.fixture(autouse=True)
def _enabled():
    from unittest.mock import patch

    from src.settings.settings import get_settings

    with patch.object(get_settings().motive, "enabled", True):
        yield


class TestMotiveNotificationDispatch:
    async def test_actionable_event_notifies_carrier_users(self, db, test_user):
        """The full worker path: upsert -> notify -> user_notifications row."""
        from unittest.mock import patch

        from fleetmule_core.models.notification import UserNotification
        from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
        from sqlmodel import select

        from src.workers.tasks.motive_safety_event import (
            _dispatch_motive_notification,
        )
        from tests.integration.test_integrations import _make_carrier
        from tests.integration.test_motive_e2e import _make_motive, _payload

        carrier = await _make_carrier(db, test_user, usdot="7400001")
        await auto_assign_carrier_owner(db, user=test_user, carrier=carrier)
        integ = await _make_motive(db, carrier)

        from fleetmule_core.services import motive_safety_event_service as svc

        event, created = await svc.upsert_motive_safety_event(
            db, _payload(), integration_id=integ.id, client_id=carrier.id
        )
        assert created is True

        # notification_service resolves celery lazily via celery.current_app
        # and enqueues by name; stub it so only in-app rows are written here.
        with patch("celery.current_app") as mock_celery:
            mock_celery.send_task.return_value = None
            notified = await _dispatch_motive_notification(db, carrier.id, event)
        assert notified is True, "actionable Motive event must notify"

        rows = (
            await db.exec(
                select(UserNotification).where(UserNotification.client_id == carrier.id)
            )
        ).all()
        assert rows, "no in-app notification created"
        assert any("Motive" in (r.title or "") for r in rows), (
            f"expected a Motive-titled notification, got {[r.title for r in rows]}"
        )

    async def test_non_actionable_state_does_not_notify(self, db, test_user):
        """Coached/dismissed events must not spam users."""
        from fleetmule_core.models.safety_event import SafetyEventState
        from fleetmule_core.services import motive_safety_event_service as svc

        from src.workers.tasks.motive_safety_event import (
            _dispatch_motive_notification,
        )
        from tests.integration.test_integrations import _make_carrier
        from tests.integration.test_motive_e2e import _make_motive, _payload

        carrier = await _make_carrier(db, test_user, usdot="7400002")
        integ = await _make_motive(db, carrier)

        p = _payload(event_id=99001)
        p["coaching_status"] = "coached"
        event, _ = await svc.upsert_motive_safety_event(
            db, p, integration_id=integ.id, client_id=carrier.id
        )
        assert event.event_state == SafetyEventState.coached
        assert await _dispatch_motive_notification(db, carrier.id, event) is False
