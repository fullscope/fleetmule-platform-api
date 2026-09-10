"""End-to-end: a Motive webhook must produce a real notification."""

import pytest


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


class TestMotiveWorkerIdempotency:
    """The worker claims the dedup key before doing any work, so the unique
    index — not a check-then-insert window — is what serialises retries."""

    @staticmethod
    def _db_ctx(db):
        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def _ctx():
            yield db

        return _ctx()

    async def test_redelivery_is_deduped_and_notifies_once(self, db, test_user):
        from unittest.mock import patch

        from fleetmule_core.models.notification import UserNotification
        from fleetmule_core.models.safety_event import SafetyEvent
        from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
        from sqlmodel import select

        from src.workers.tasks import motive_safety_event as task
        from tests.integration.test_integrations import _make_carrier
        from tests.integration.test_motive_e2e import _make_motive, _payload

        carrier = await _make_carrier(db, test_user, usdot="7400003")
        await auto_assign_carrier_owner(db, user=test_user, carrier=carrier)
        integ = await _make_motive(db, carrier)
        payload = _payload(event_id=99100)

        async def _run():
            with (
                patch.object(task, "get_async_db", lambda: self._db_ctx(db)),
                patch("celery.current_app") as mock_celery,
            ):
                mock_celery.send_task.return_value = None
                return await task._process(payload, integ.id)

        first = await _run()
        assert first["status"] == "processed"
        assert first["created"] is True and first["notified"] is True

        # Assert the single-effect invariants before the redelivery: the test
        # session is bound to an outer transaction, so the rollback inside the
        # dedup path would discard these rows.
        events = (
            await db.exec(
                select(SafetyEvent).where(SafetyEvent.integration_id == integ.id)
            )
        ).all()
        assert len(events) == 1
        notifications = (
            await db.exec(
                select(UserNotification).where(UserNotification.client_id == carrier.id)
            )
        ).all()
        assert len(notifications) == 1, "one incident, one notification"

        second = await _run()
        assert second["status"] == "duplicate", (
            "an identical redelivery must be dropped, not reprocessed"
        )

    async def test_only_the_dedup_violation_counts_as_a_duplicate(self):
        """A foreign-key failure (carrier deleted mid-delivery) must surface
        and retry, not be swallowed as a duplicate and dropped forever."""
        from sqlalchemy.exc import IntegrityError

        from src.workers.tasks.motive_safety_event import _is_dedup_conflict

        sqlite_dedup = IntegrityError(
            "INSERT INTO motive_webhook_events ...",
            {},
            Exception("UNIQUE constraint failed: motive_webhook_events.dedup_key"),
        )
        postgres_dedup = IntegrityError(
            "INSERT INTO motive_webhook_events ...",
            {},
            Exception(
                "duplicate key value violates unique constraint "
                '"uq_motive_webhook_dedup"'
            ),
        )
        fk_violation = IntegrityError(
            "INSERT INTO motive_webhook_events ...",
            {},
            Exception(
                'insert or update on table "motive_webhook_events" violates '
                'foreign key constraint "motive_webhook_events_integration_id_fkey"'
            ),
        )

        assert _is_dedup_conflict(sqlite_dedup) is True
        assert _is_dedup_conflict(postgres_dedup) is True
        assert _is_dedup_conflict(fk_violation) is False
