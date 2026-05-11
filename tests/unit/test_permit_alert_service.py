"""Unit tests for permit_alert_service."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fleetmule_core.models.permit import PermitStatus, PermitType, VehiclePermit
from fleetmule_core.models.task import TaskPriority, TaskStatus


def _make_permit(
    *,
    id: int = 1,
    client_id: int = 10,
    vehicle_id: int = 20,
    permit_type: PermitType = PermitType.oregon,
    status: PermitStatus = PermitStatus.failed,
    retry_count: int = 0,
) -> VehiclePermit:
    """Build a VehiclePermit without persisting it."""
    permit = VehiclePermit(
        client_id=client_id,
        vehicle_id=vehicle_id,
        permit_type=permit_type,
        status=status,
        retry_count=retry_count,
    )
    permit.id = id
    return permit


def _make_db() -> AsyncMock:
    """Return a lightweight mock of AsyncSession."""
    db = AsyncMock()
    db.add = MagicMock()
    return db


class TestCreatePermitFailureTask:
    """Unit tests for create_permit_failure_task."""

    async def test_create_permit_failure_task_returns_task_with_correct_fields(self):
        """create_permit_failure_task must return a Task with expected fields."""
        from src.services.permit_alert_service import create_permit_failure_task

        permit = _make_permit()
        db = _make_db()

        # Mock task.save to do nothing
        saved_tasks = []

        async def fake_save(session):
            saved_tasks.append(session)

        with pytest.MonkeyPatch.context() as mp:
            from fleetmule_core.models import task as task_module

            original_save = task_module.Task.save

            async def patched_save(self, session):
                saved_tasks.append(self)

            mp.setattr(task_module.Task, "save", patched_save)

            task = await create_permit_failure_task(
                db, permit, "Portal timed out"
            )

        assert task.client_id == permit.client_id
        assert task.module == "permits"
        assert task.priority == TaskPriority.high
        assert task.status == TaskStatus.todo
        assert task.linked_entity_type == "vehicle"
        assert task.linked_entity_id == permit.vehicle_id
        assert "oregon" in task.title
        assert f"permit #{permit.id}" in task.title

    async def test_create_permit_failure_task_includes_error_in_description(self):
        """Description must contain the error message."""
        from src.services.permit_alert_service import create_permit_failure_task

        permit = _make_permit()
        db = _make_db()
        error_msg = "Login failed: invalid credentials"

        with pytest.MonkeyPatch.context() as mp:
            from fleetmule_core.models import task as task_module

            async def patched_save(self, session):
                pass

            mp.setattr(task_module.Task, "save", patched_save)

            task = await create_permit_failure_task(db, permit, error_msg)

        assert error_msg in task.description

    async def test_create_permit_failure_task_includes_screenshot_key_when_provided(
        self,
    ):
        """Description must include screenshot S3 key when provided."""
        from src.services.permit_alert_service import create_permit_failure_task

        permit = _make_permit()
        db = _make_db()
        s3_key = "permits/screenshots/10/1/error.png"

        with pytest.MonkeyPatch.context() as mp:
            from fleetmule_core.models import task as task_module

            async def patched_save(self, session):
                pass

            mp.setattr(task_module.Task, "save", patched_save)

            task = await create_permit_failure_task(
                db, permit, "Some error", screenshot_s3_key=s3_key
            )

        assert s3_key in task.description

    async def test_create_permit_failure_task_includes_retry_count_when_nonzero(self):
        """Description must include retry count when permit.retry_count > 0."""
        from src.services.permit_alert_service import create_permit_failure_task

        permit = _make_permit(retry_count=2)
        db = _make_db()

        with pytest.MonkeyPatch.context() as mp:
            from fleetmule_core.models import task as task_module

            async def patched_save(self, session):
                pass

            mp.setattr(task_module.Task, "save", patched_save)

            task = await create_permit_failure_task(db, permit, "Error")

        assert "Retry count: 2" in task.description

    async def test_create_permit_failure_task_omits_retry_count_when_zero(self):
        """Description must not include retry count when permit.retry_count == 0."""
        from src.services.permit_alert_service import create_permit_failure_task

        permit = _make_permit(retry_count=0)
        db = _make_db()

        with pytest.MonkeyPatch.context() as mp:
            from fleetmule_core.models import task as task_module

            async def patched_save(self, session):
                pass

            mp.setattr(task_module.Task, "save", patched_save)

            task = await create_permit_failure_task(db, permit, "Error")

        assert "Retry count" not in task.description

    async def test_create_permit_failure_task_uses_db_fixture(self, db):
        """Integration-style: create_permit_failure_task persists via real db fixture."""
        from src.services.permit_alert_service import create_permit_failure_task

        permit = _make_permit()

        task = await create_permit_failure_task(db, permit, "DB test error")

        assert task.id is not None
        assert task.client_id == permit.client_id
        assert task.module == "permits"
