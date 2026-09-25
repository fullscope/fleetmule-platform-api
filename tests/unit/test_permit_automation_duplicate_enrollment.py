"""Unit tests for the duplicate-enrollment handling in _run_automation.

When a permit automation returns error="duplicate_enrollment" (or
"duplicate_vin"), the vehicle is already active on the portal — this is NOT
a failure.  The task must:
  - Set permit.status = PermitStatus.synced
  - Clear permit.error_message
  - Set permit.acquired_at (if not already set)
  - Set permit.last_synced_at
  - Dispatch get_permit_document_browser.delay(...)
  - Return {"success": True, "synced": True, ...}
  - NOT call create_permit_failure_task
  - NOT increment permit.retry_count
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.credential import CredentialStatus
from fleetmule_core.models.driver import Vehicle
from fleetmule_core.models.permit import PermitStatus, PermitType, VehiclePermit

from tests.conftest import requires_agent_policy_core

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _create_carrier(db, usdot: str = "9111001") -> Client:
    carrier = Client(
        name="Duplicate Enroll Test Carrier",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=1,
    )
    await carrier.save(db)
    return carrier


async def _create_vehicle(db, client_id: int) -> Vehicle:
    vehicle = Vehicle(
        client_id=client_id,
        unit_number="UNIT-DE-01",
        vin="1HGBH41JXMN109187",
        vehicle_type="tractor",
        status="active",
        year=2020,
        make="Kenworth",
        model="T680",
    )
    await vehicle.save(db)
    return vehicle


async def _create_permit(
    db,
    client_id: int,
    vehicle_id: int,
    permit_type: PermitType = PermitType.new_mexico,
    status: PermitStatus = PermitStatus.pending,
    retry_count: int = 0,
) -> VehiclePermit:
    permit = VehiclePermit(
        client_id=client_id,
        vehicle_id=vehicle_id,
        permit_type=permit_type,
        status=status,
        retry_count=retry_count,
    )
    await permit.save(db)
    return permit


def _make_automation_result(error: str) -> MagicMock:
    """Build a fake AutomationResult that reports a duplicate error."""
    result = MagicMock()
    result.success = False
    result.error = error
    result.message = f"Vehicle already enrolled: {error}"
    result.permit_number = None
    result.cost_cents = None
    result.document_bytes = None
    return result


def _make_mock_credential(
    username: str = "u",
    password: str = "p",
    permit_type: PermitType = PermitType.new_mexico,
) -> MagicMock:
    """A vault row explicitly bound to *permit_type*'s portal."""
    credential = MagicMock()
    credential.id = 1
    credential.username = username
    credential.password = password
    credential.totp_secret = None
    credential.secondary_identifier = None
    credential.notes = None
    credential.permit_type = permit_type
    credential.portal_name = f"{permit_type.value}_permit_portal"
    credential.status = CredentialStatus.verified
    return credential


def _make_patched_db_execute(mock_credential):
    """Return a fake db.execute coroutine that satisfies credential + payment queries.

    The credential lookup goes through ``resolve_permit_credential``, which
    scans every vault row for the carrier — so the ClientCredential query has to
    yield the mock from ``.all()``. Other queries (payment cards, carrier roles)
    keep returning nothing.
    """

    def _entity_name(stmt) -> str:
        try:
            return stmt.column_descriptions[0]["entity"].__name__
        except Exception:
            return ""

    async def fake_execute(stmt):
        r = MagicMock()
        r.scalars.return_value.first.return_value = mock_credential
        is_credential_query = _entity_name(stmt) == "ClientCredential"
        r.scalars.return_value.all.return_value = (
            [mock_credential] if is_credential_query else []
        )
        r.scalar_one_or_none.return_value = None
        return r

    return fake_execute


def _make_patched_db_get(original_get, vehicle, mock_carrier_obj):
    """Return a fake db.get that returns the right object per model type."""

    async def fake_get(model_class, pk):
        if model_class.__name__ == "VehiclePermit":
            return await original_get(VehiclePermit, pk)
        if model_class.__name__ == "Vehicle":
            return vehicle
        if model_class.__name__ in ("Client", "Carrier"):
            return mock_carrier_obj
        return await original_get(model_class, pk)

    return fake_get


# ---------------------------------------------------------------------------
# TestDuplicateEnrollmentSynced
# ---------------------------------------------------------------------------


class TestDuplicateEnrollmentSynced:
    """_run_automation must treat duplicate_enrollment as a sync, not a failure."""

    async def test_duplicate_enrollment_sets_status_synced(self, db):
        """permit.status must be synced, not failed, on duplicate_enrollment."""
        carrier = await _create_carrier(db)
        vehicle = await _create_vehicle(db, carrier.id)
        permit = await _create_permit(db, carrier.id, vehicle.id)
        permit_id = permit.id

        mock_automation_result = _make_automation_result("duplicate_enrollment")
        mock_credential = _make_mock_credential("user", "pass")
        mock_carrier_obj = MagicMock()
        mock_carrier_obj.name = carrier.name
        mock_carrier_obj.usdot_number = carrier.usdot_number
        # No billing owner → no permit card lookup (a MagicMock owner_id would
        # be handed to a real User.find()).
        mock_carrier_obj.owner_id = None
        mock_automation = AsyncMock()
        mock_automation.run = AsyncMock(return_value=mock_automation_result)
        mock_automation_class = MagicMock(return_value=mock_automation)
        mock_delay = MagicMock()

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        db.execute = _make_patched_db_execute(mock_credential)
        db.get = _make_patched_db_get(db.get, vehicle, mock_carrier_obj)

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "src.workers.tasks.permit_automation._get_automation_class",
                return_value=mock_automation_class,
            ),
            patch(
                "src.workers.tasks.permit_automation.get_permit_document_browser"
            ) as mock_doc_task,
            patch(
                "src.services.permit_alert_service.create_permit_failure_task",
                new_callable=AsyncMock,
            ),
        ):
            mock_doc_task.delay = mock_delay
            from src.workers.tasks.permit_automation import _run_automation

            await _run_automation(permit_id)

        updated = await db.get(VehiclePermit, permit_id)
        assert updated.status == PermitStatus.synced, (
            f"Expected synced, got {updated.status}"
        )

    async def test_duplicate_enrollment_does_not_create_failure_task(self, db):
        """create_permit_failure_task must NOT be called on duplicate_enrollment."""
        carrier = await _create_carrier(db, usdot="9111002")
        vehicle = await _create_vehicle(db, carrier.id)
        permit = await _create_permit(db, carrier.id, vehicle.id)
        permit_id = permit.id

        mock_automation_result = _make_automation_result("duplicate_enrollment")
        mock_credential = _make_mock_credential("u", "p")
        mock_carrier_obj = MagicMock()
        mock_carrier_obj.name = "Test"
        mock_carrier_obj.usdot_number = "9111002"
        mock_carrier_obj.owner_id = None
        mock_automation = AsyncMock()
        mock_automation.run = AsyncMock(return_value=mock_automation_result)
        mock_automation_class = MagicMock(return_value=mock_automation)
        mock_delay = MagicMock()

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        db.execute = _make_patched_db_execute(mock_credential)
        db.get = _make_patched_db_get(db.get, vehicle, mock_carrier_obj)

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "src.workers.tasks.permit_automation._get_automation_class",
                return_value=mock_automation_class,
            ),
            patch(
                "src.workers.tasks.permit_automation.get_permit_document_browser"
            ) as mock_doc_task,
            patch(
                "src.services.permit_alert_service.create_permit_failure_task",
                new_callable=AsyncMock,
            ) as mock_failure_task,
        ):
            mock_doc_task.delay = mock_delay
            from src.workers.tasks.permit_automation import _run_automation

            await _run_automation(permit_id)

        mock_failure_task.assert_not_called()

    async def test_duplicate_enrollment_dispatches_document_browser(self, db):
        """get_permit_document_browser.delay must be called on duplicate_enrollment."""
        carrier = await _create_carrier(db, usdot="9111003")
        vehicle = await _create_vehicle(db, carrier.id)
        permit = await _create_permit(db, carrier.id, vehicle.id)
        permit_id = permit.id

        mock_automation_result = _make_automation_result("duplicate_enrollment")
        mock_credential = _make_mock_credential("u", "p")
        mock_carrier_obj = MagicMock()
        mock_carrier_obj.name = "Test"
        mock_carrier_obj.usdot_number = "9111003"
        mock_carrier_obj.owner_id = None
        mock_automation = AsyncMock()
        mock_automation.run = AsyncMock(return_value=mock_automation_result)
        mock_automation_class = MagicMock(return_value=mock_automation)
        mock_delay = MagicMock()

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        db.execute = _make_patched_db_execute(mock_credential)
        db.get = _make_patched_db_get(db.get, vehicle, mock_carrier_obj)

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "src.workers.tasks.permit_automation._get_automation_class",
                return_value=mock_automation_class,
            ),
            patch(
                "src.workers.tasks.permit_automation.get_permit_document_browser"
            ) as mock_doc_task,
            patch(
                "src.services.permit_alert_service.create_permit_failure_task",
                new_callable=AsyncMock,
            ),
        ):
            mock_doc_task.delay = mock_delay
            from src.workers.tasks.permit_automation import _run_automation

            await _run_automation(permit_id)

        mock_delay.assert_called_once()
        call_args = mock_delay.call_args[0]
        # Args order: (carrier_id, permit_type_str, vehicle_id, user_id)
        assert call_args[0] == carrier.id
        assert call_args[2] == vehicle.id

    @requires_agent_policy_core
    async def test_the_attributed_uploader_is_never_the_service_account(self, db):
        """A permit carries no requesting user, so the fetch is attributed to
        "the first carrier member" by id — and Molly, holding a role, is that
        member whenever her account is the older one. A service account is not
        a person to attribute an upload to; the person beside her is."""
        from fleetmule_core.models.carrier_role import CarrierRole
        from fleetmule_core.models.user import SystemRoleEnum, User
        from fleetmule_core.models.user_carrier_role import UserCarrierRole
        from sqlmodel import select

        carrier = await _create_carrier(db, usdot="9111009")
        vehicle = await _create_vehicle(db, carrier.id)
        permit = await _create_permit(db, carrier.id, vehicle.id)
        viewer = (
            await db.exec(
                select(CarrierRole).where(
                    CarrierRole.name == "viewer", CarrierRole.carrier_id.is_(None)
                )
            )
        ).first()
        molly = User(
            email="molly@agents.fleetmule.internal",
            first_name="Molly",
            role=SystemRoleEnum.user,
            is_active=True,
            is_service=True,
        )
        await molly.save(db)
        person = User(
            email="permit-person@example.com",
            first_name="Pat",
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await person.save(db)
        for member in (molly, person):
            await UserCarrierRole(
                user_id=member.id, carrier_id=carrier.id, carrier_role_id=viewer.id
            ).save(db)
        assert molly.id < person.id, "the fixture must make her the first member"

        mock_carrier_obj = MagicMock()
        mock_carrier_obj.name = "Test"
        mock_carrier_obj.usdot_number = "9111009"
        mock_carrier_obj.owner_id = None
        mock_automation = AsyncMock()
        mock_automation.run = AsyncMock(
            return_value=_make_automation_result("duplicate_enrollment")
        )
        mock_delay = MagicMock()

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        # The attribution lookup is the query under test, so it reaches the real
        # database; every other statement keeps the shared fakes.
        real_execute = db.execute
        faked_execute = _make_patched_db_execute(_make_mock_credential("u", "p"))

        async def execute(stmt):
            if "ORDER BY user_carrier_roles.user_id" in str(stmt):
                return await real_execute(stmt)
            return await faked_execute(stmt)

        db.execute = execute
        db.get = _make_patched_db_get(db.get, vehicle, mock_carrier_obj)

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "src.workers.tasks.permit_automation._get_automation_class",
                return_value=MagicMock(return_value=mock_automation),
            ),
            patch(
                "src.workers.tasks.permit_automation.get_permit_document_browser"
            ) as mock_doc_task,
            patch(
                "src.services.permit_alert_service.create_permit_failure_task",
                new_callable=AsyncMock,
            ),
        ):
            mock_doc_task.delay = mock_delay
            from src.workers.tasks.permit_automation import _run_automation

            await _run_automation(permit.id)

        mock_delay.assert_called_once()
        # Args order: (carrier_id, permit_type_str, vehicle_id, user_id)
        assert mock_delay.call_args[0][3] == person.id

    async def test_duplicate_enrollment_returns_synced_success(self, db):
        """Return value must be {success: True, synced: True} on duplicate_enrollment."""
        carrier = await _create_carrier(db, usdot="9111004")
        vehicle = await _create_vehicle(db, carrier.id)
        permit = await _create_permit(db, carrier.id, vehicle.id)
        permit_id = permit.id

        mock_automation_result = _make_automation_result("duplicate_enrollment")
        mock_credential = _make_mock_credential("u", "p")
        mock_carrier_obj = MagicMock()
        mock_carrier_obj.name = "Test"
        mock_carrier_obj.usdot_number = "9111004"
        mock_carrier_obj.owner_id = None
        mock_automation = AsyncMock()
        mock_automation.run = AsyncMock(return_value=mock_automation_result)
        mock_automation_class = MagicMock(return_value=mock_automation)
        mock_delay = MagicMock()

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        db.execute = _make_patched_db_execute(mock_credential)
        db.get = _make_patched_db_get(db.get, vehicle, mock_carrier_obj)

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "src.workers.tasks.permit_automation._get_automation_class",
                return_value=mock_automation_class,
            ),
            patch(
                "src.workers.tasks.permit_automation.get_permit_document_browser"
            ) as mock_doc_task,
            patch(
                "src.services.permit_alert_service.create_permit_failure_task",
                new_callable=AsyncMock,
            ),
        ):
            mock_doc_task.delay = mock_delay
            from src.workers.tasks.permit_automation import _run_automation

            result = await _run_automation(permit_id)

        assert result.get("success") is True, f"Expected success=True, got {result}"
        assert result.get("synced") is True, f"Expected synced=True, got {result}"
        assert result.get("permit_id") == permit_id
        # User-facing toast explains the vehicle already had a permit + sync.
        assert "already has an active" in result.get("message", "").lower()
        assert "vehicle's documents" in result.get("message", "").lower()

    async def test_duplicate_vin_also_treated_as_synced(self, db):
        """duplicate_vin (KY parity) must also result in status=synced."""
        carrier = await _create_carrier(db, usdot="9111005")
        vehicle = await _create_vehicle(db, carrier.id)
        permit = await _create_permit(
            db, carrier.id, vehicle.id, permit_type=PermitType.kentucky
        )
        permit_id = permit.id

        mock_automation_result = _make_automation_result("duplicate_vin")
        mock_credential = _make_mock_credential(permit_type=PermitType.kentucky)
        mock_carrier_obj = MagicMock()
        mock_carrier_obj.name = "Test"
        mock_carrier_obj.usdot_number = "9111005"
        mock_carrier_obj.owner_id = None
        mock_automation = AsyncMock()
        mock_automation.run = AsyncMock(return_value=mock_automation_result)
        mock_automation_class = MagicMock(return_value=mock_automation)
        mock_delay = MagicMock()

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        db.execute = _make_patched_db_execute(mock_credential)
        db.get = _make_patched_db_get(db.get, vehicle, mock_carrier_obj)

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "src.workers.tasks.permit_automation._get_automation_class",
                return_value=mock_automation_class,
            ),
            patch(
                "src.workers.tasks.permit_automation.get_permit_document_browser"
            ) as mock_doc_task,
            patch(
                "src.services.permit_alert_service.create_permit_failure_task",
                new_callable=AsyncMock,
            ) as mock_failure_task,
        ):
            mock_doc_task.delay = mock_delay
            from src.workers.tasks.permit_automation import _run_automation

            result = await _run_automation(permit_id)

        updated = await db.get(VehiclePermit, permit_id)
        assert updated.status == PermitStatus.synced
        mock_failure_task.assert_not_called()
        mock_delay.assert_called_once()
        assert result.get("success") is True
        assert result.get("synced") is True

    async def test_non_duplicate_error_still_fails(self, db):
        """Other errors (e.g. login_failed) must still set status=failed."""
        carrier = await _create_carrier(db, usdot="9111006")
        vehicle = await _create_vehicle(db, carrier.id)
        permit = await _create_permit(db, carrier.id, vehicle.id)
        permit_id = permit.id

        mock_automation_result = MagicMock()
        mock_automation_result.success = False
        mock_automation_result.error = "login_failed"
        mock_automation_result.message = "Login failed"
        mock_automation_result.permit_number = None
        mock_automation_result.cost_cents = None
        mock_automation_result.document_bytes = None

        mock_credential = _make_mock_credential("u", "p")
        mock_carrier_obj = MagicMock()
        mock_carrier_obj.name = "Test"
        mock_carrier_obj.usdot_number = "9111006"
        mock_carrier_obj.owner_id = None
        mock_automation = AsyncMock()
        mock_automation.run = AsyncMock(return_value=mock_automation_result)
        mock_automation_class = MagicMock(return_value=mock_automation)
        mock_delay = MagicMock()

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        db.execute = _make_patched_db_execute(mock_credential)
        db.get = _make_patched_db_get(db.get, vehicle, mock_carrier_obj)

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "src.workers.tasks.permit_automation._get_automation_class",
                return_value=mock_automation_class,
            ),
            patch(
                "src.workers.tasks.permit_automation.get_permit_document_browser"
            ) as mock_doc_task,
            patch(
                "src.services.permit_alert_service.create_permit_failure_task",
                new_callable=AsyncMock,
            ) as mock_failure_task,
        ):
            mock_doc_task.delay = mock_delay
            from src.workers.tasks.permit_automation import _run_automation

            result = await _run_automation(permit_id)

        updated = await db.get(VehiclePermit, permit_id)
        assert updated.status == PermitStatus.failed
        # failure task must be called
        mock_failure_task.assert_called_once()
        # document browser must NOT be dispatched
        mock_delay.assert_not_called()
        assert result.get("success") is False
