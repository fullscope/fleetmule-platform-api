"""Unit tests for permit_alert_service."""

import pytest_asyncio
from fleetmule_core.models.carrier import Carrier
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


@pytest_asyncio.fixture(autouse=True)
async def _transaction_begun(db):
    """Write a row first so SQLite has begun the test's outer transaction.

    ``create_or_touch`` opens a savepoint as its first statement. On SQLite
    (pysqlite) a savepoint taken before any write starts no transaction, so
    releasing it commits for real and the task outlives the test, which then
    shows up in every later test that counts tasks. Production runs Postgres,
    where this does not happen.
    """
    await Carrier(
        name="Alert Carrier", usdot_number="PA10", driver_count=0, vehicle_count=0
    ).save(db)


class TestCreatePermitFailureTask:
    """Unit tests for create_permit_failure_task."""

    async def test_create_permit_failure_task_returns_task_with_correct_fields(
        self, db
    ):
        """create_permit_failure_task must return a Task with expected fields."""
        from src.services.permit_alert_service import create_permit_failure_task

        permit = _make_permit(id=101)

        task = await create_permit_failure_task(db, permit, "Portal timed out")

        assert task.client_id == permit.client_id
        assert task.module == "permits"
        assert task.priority == TaskPriority.high
        assert task.status == TaskStatus.todo
        assert task.linked_entity_type == "vehicle"
        assert task.linked_entity_id == permit.vehicle_id
        assert "oregon" in task.title
        assert f"permit #{permit.id}" in task.title

    async def test_create_permit_failure_task_includes_error_in_description(self, db):
        """Description must contain the error message."""
        from src.services.permit_alert_service import create_permit_failure_task

        permit = _make_permit(id=102)
        error_msg = "Login failed: invalid credentials"

        task = await create_permit_failure_task(db, permit, error_msg)

        assert error_msg in task.description

    async def test_create_permit_failure_task_includes_screenshot_key_when_provided(
        self, db
    ):
        """Description must include screenshot S3 key when provided."""
        from src.services.permit_alert_service import create_permit_failure_task

        permit = _make_permit(id=103)
        s3_key = "permits/screenshots/10/1/error.png"

        task = await create_permit_failure_task(
            db, permit, "Some error", screenshot_s3_key=s3_key
        )

        assert s3_key in task.description

    async def test_create_permit_failure_task_includes_retry_count_when_nonzero(
        self, db
    ):
        """Description must include retry count when permit.retry_count > 0."""
        from src.services.permit_alert_service import create_permit_failure_task

        permit = _make_permit(id=104, retry_count=2)

        task = await create_permit_failure_task(db, permit, "Error")

        assert "Retry count: 2" in task.description

    async def test_create_permit_failure_task_omits_retry_count_when_zero(self, db):
        """Description must not include retry count when permit.retry_count == 0."""
        from src.services.permit_alert_service import create_permit_failure_task

        permit = _make_permit(id=105, retry_count=0)

        task = await create_permit_failure_task(db, permit, "Error")

        assert "Retry count" not in task.description

    async def test_create_permit_failure_task_uses_db_fixture(self, db):
        """Integration-style: create_permit_failure_task persists via real db fixture."""
        from src.services.permit_alert_service import create_permit_failure_task

        permit = _make_permit(id=106)

        task = await create_permit_failure_task(db, permit, "DB test error")

        assert task.id is not None
        assert task.client_id == permit.client_id
        assert task.module == "permits"
