"""Integration tests for the _run_automation Celery task helper.

Covers the four outcome paths documented in the function's docstring:
  1. Success → permit completed, document optionally attached.
  2. Payment error + backup card available → retry succeeds → completed.
  3. Other failure → permit failed, retry_count incremented, failure task created.
  4. No automation class registered for permit type → early failure.

Duplicate-enrollment (→ synced) is tested exhaustively in
tests/unit/test_permit_automation_duplicate_enrollment.py; only the public
_get_automation_class helper is spot-checked here to avoid heavy overlap.

NOTE: attach_permit_document and create_permit_failure_task are imported
inside _run_automation via lazy `from X import Y` statements, so they must be
patched at their source-module paths, not at the permit_automation module path.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.credential import CredentialStatus
from fleetmule_core.models.driver import Vehicle
from fleetmule_core.models.permit import PermitStatus, PermitType, VehiclePermit
from sqlmodel.ext.asyncio.session import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_PATCH_ATTACH = "src.services.permit_document_service.attach_permit_document"
_PATCH_FAILURE_TASK = "src.services.permit_alert_service.create_permit_failure_task"


async def _create_carrier(db: AsyncSession, usdot: str = "8999001") -> Client:
    carrier = Client(
        name="Automation Task Test Carrier",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=1,
    )
    await carrier.save(db)
    return carrier


async def _create_vehicle(db: AsyncSession, client_id: int) -> Vehicle:
    vehicle = Vehicle(
        client_id=client_id,
        unit_number="UNIT-PA-01",
        vin="1HGBH41JXMN109186",
        vehicle_type="tractor",
        status="active",
        year=2020,
        make="Kenworth",
        model="T680",
    )
    await vehicle.save(db)
    return vehicle


async def _create_permit(
    db: AsyncSession,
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


def _make_success_result(
    permit_number: str = "PA-001",
    cost_cents: int = 1000,
    document_bytes: bytes | None = b"%PDF test",
) -> MagicMock:
    """Build a fake AutomationResult that reports success."""
    result = MagicMock()
    result.success = True
    result.error = None
    result.message = "Success"
    result.permit_number = permit_number
    result.cost_cents = cost_cents
    result.document_bytes = document_bytes
    return result


def _make_failure_result(
    error: str = "login_failed",
    message: str = "Portal login failed",
) -> MagicMock:
    """Build a fake AutomationResult that reports failure."""
    result = MagicMock()
    result.success = False
    result.error = error
    result.message = message
    result.permit_number = None
    result.cost_cents = None
    result.document_bytes = None
    return result


def _make_db_execute(credential: MagicMock, cards: list | None = None):
    """Return a patched db.execute that satisfies credential + card queries.

    The credential goes through ``resolve_permit_credential``, which scans every
    vault row for the carrier — so the ClientCredential query answers ``.all()``
    with the mock, while the card query keeps answering with *cards*.
    """
    if cards is None:
        cards = []

    def _entity_name(stmt) -> str:
        try:
            return stmt.column_descriptions[0]["entity"].__name__
        except Exception:
            return ""

    async def fake_execute(stmt):
        r = MagicMock()
        is_credential_query = _entity_name(stmt) == "ClientCredential"
        # credential query: .scalars().first() / .scalars().all()
        r.scalars.return_value.first.return_value = credential
        # card query: .scalars().all()
        r.scalars.return_value.all.return_value = (
            [credential] if is_credential_query else cards
        )
        # UserCarrierRole scalar query: .scalar_one_or_none()
        r.scalar_one_or_none.return_value = None
        return r

    return fake_execute


def _make_db_get(original_get, vehicle: Vehicle, carrier_obj: MagicMock):
    """Return a patched db.get that routes by model class name."""

    async def fake_get(model_class, pk):
        name = model_class.__name__
        if name == "VehiclePermit":
            return await original_get(VehiclePermit, pk)
        if name == "Vehicle":
            return vehicle
        if name in ("Client", "Carrier"):
            return carrier_obj
        return await original_get(model_class, pk)

    return fake_get


def _make_mock_credential(
    username: str = "user",
    password: str = "pass",
    permit_type: PermitType = PermitType.new_mexico,
) -> MagicMock:
    """A vault row explicitly bound to *permit_type*'s portal."""
    cred = MagicMock()
    cred.id = 1
    cred.username = username
    cred.password = password
    cred.totp_secret = None
    cred.secondary_identifier = None
    cred.notes = None
    cred.permit_type = permit_type
    cred.portal_name = f"{permit_type.value}_permit_portal"
    cred.status = CredentialStatus.verified
    return cred


def _make_mock_carrier(
    name: str = "Test Carrier",
    usdot: str = "8999001",
    owner_id: int | None = None,
) -> MagicMock:
    obj = MagicMock()
    obj.name = name
    obj.usdot_number = usdot
    # A MagicMock owner_id would reach a real User.find(); the permit-card
    # lookup is driven by the mocked card query instead.
    obj.owner_id = owner_id
    return obj


def _make_mock_card(
    number: str = "4111111111111111",
    expiry: str = "12/27",
    cvv: str = "123",
    billing_zip: str = "10001",
    is_default_backup: bool = False,
) -> MagicMock:
    card = MagicMock()
    card.card_number_decrypted = number
    card.card_expiry_decrypted = expiry
    card.card_cvv_decrypted = cvv
    card.card_holder_name = "Test Driver"
    card.billing_zip = billing_zip
    card.billing_email = "test@example.com"
    card.billing_phone = "555-1234"
    card.is_default_backup = is_default_backup
    return card


# ---------------------------------------------------------------------------
# Tests: _run_automation success path
# ---------------------------------------------------------------------------


class TestRunAutomationSuccess:
    """_run_automation must complete the permit and optionally attach a document."""

    async def test_success_with_document_sets_completed_and_attaches(self, db):
        """On success with document_bytes, permit is completed and document attached."""
        carrier = await _create_carrier(db)
        vehicle = await _create_vehicle(db, carrier.id)
        permit = await _create_permit(db, carrier.id, vehicle.id)
        permit_id = permit.id

        success_result = _make_success_result(document_bytes=b"%PDF test content")
        credential = _make_mock_credential()
        carrier_obj = _make_mock_carrier()
        card = _make_mock_card()

        mock_automation = AsyncMock()
        mock_automation.run = AsyncMock(return_value=success_result)
        mock_automation_class = MagicMock(return_value=mock_automation)
        original_get = db.get

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        db.execute = _make_db_execute(credential, cards=[card])
        db.get = _make_db_get(original_get, vehicle, carrier_obj)

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "src.workers.tasks.permit_automation._get_automation_class",
                return_value=mock_automation_class,
            ),
            patch(_PATCH_ATTACH, new_callable=AsyncMock) as mock_attach,
            patch(_PATCH_FAILURE_TASK, new_callable=AsyncMock) as mock_failure_task,
        ):
            from src.workers.tasks.permit_automation import _run_automation

            result = await _run_automation(permit_id)

        updated = await db.get(VehiclePermit, permit_id)
        assert updated.status == PermitStatus.completed
        assert updated.acquired_at is not None
        assert updated.permit_number == "PA-001"
        assert updated.error_message is None
        mock_attach.assert_called_once()
        mock_failure_task.assert_not_called()
        assert result["success"] is True
        assert result["permit_number"] == "PA-001"
        # User-facing toast message mentions the cert was attached.
        assert "permit acquired" in result["message"].lower()
        assert "vehicle's documents" in result["message"].lower()

    async def test_success_without_document_does_not_attach(self, db):
        """On success without document_bytes, permit is completed and no document attached."""
        carrier = await _create_carrier(db, usdot="8999002")
        vehicle = await _create_vehicle(db, carrier.id)
        permit = await _create_permit(db, carrier.id, vehicle.id)
        permit_id = permit.id

        success_result = _make_success_result(document_bytes=None)
        credential = _make_mock_credential()
        carrier_obj = _make_mock_carrier(usdot="8999002")
        original_get = db.get

        mock_automation = AsyncMock()
        mock_automation.run = AsyncMock(return_value=success_result)
        mock_automation_class = MagicMock(return_value=mock_automation)

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        db.execute = _make_db_execute(credential, cards=[])
        db.get = _make_db_get(original_get, vehicle, carrier_obj)

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "src.workers.tasks.permit_automation._get_automation_class",
                return_value=mock_automation_class,
            ),
            patch(_PATCH_ATTACH, new_callable=AsyncMock) as mock_attach,
            patch(_PATCH_FAILURE_TASK, new_callable=AsyncMock),
        ):
            from src.workers.tasks.permit_automation import _run_automation

            result = await _run_automation(permit_id)

        updated = await db.get(VehiclePermit, permit_id)
        assert updated.status == PermitStatus.completed
        assert updated.acquired_at is not None
        mock_attach.assert_not_called()
        assert result["success"] is True


# ---------------------------------------------------------------------------
# Tests: _run_automation payment-retry path
# ---------------------------------------------------------------------------


class TestRunAutomationPaymentRetry:
    """A carrier has one permit card, so a payment failure is final."""

    async def test_payment_failure_does_not_retry_with_one_card(self, db):
        """The backup-card retry cannot fire: `dda53381` moved card resolution to
        ``card_service.assigned_permit_card_for_carrier``, which returns the
        carrier's single assigned card, so ``len(cards) > 1`` in the retry guard
        is never true — the resolver's own docstring says so.

        Pinned as the failure it now is, rather than deleted, so re-introducing
        a multi-card pool has a test that visibly contradicts it.
        """
        carrier = await _create_carrier(db, usdot="8999003")
        vehicle = await _create_vehicle(db, carrier.id)
        permit = await _create_permit(db, carrier.id, vehicle.id)
        permit_id = permit.id

        primary_card = _make_mock_card(
            number="4111111111111111", is_default_backup=False
        )
        backup_card = _make_mock_card(number="5500005555555559", is_default_backup=True)

        payment_fail = _make_failure_result(
            error="payment_declined", message="Payment declined"
        )
        retry_success = _make_success_result(
            permit_number="PA-RETRY-001", document_bytes=None
        )

        credential = _make_mock_credential()
        carrier_obj = _make_mock_carrier(usdot="8999003")
        original_get = db.get

        mock_automation = AsyncMock()
        mock_automation.run = AsyncMock(side_effect=[payment_fail, retry_success])
        mock_automation_class = MagicMock(return_value=mock_automation)

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        db.execute = _make_db_execute(credential, cards=[primary_card, backup_card])
        db.get = _make_db_get(original_get, vehicle, carrier_obj)

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "src.workers.tasks.permit_automation._get_automation_class",
                return_value=mock_automation_class,
            ),
            patch(_PATCH_ATTACH, new_callable=AsyncMock),
            patch(_PATCH_FAILURE_TASK, new_callable=AsyncMock) as mock_failure_task,
        ):
            from src.workers.tasks.permit_automation import _run_automation

            result = await _run_automation(permit_id)

        updated = await db.get(VehiclePermit, permit_id)
        assert updated.status == PermitStatus.failed, (
            f"Expected failed, got {updated.status}"
        )
        assert result["success"] is False
        # Run once, with the one card there is — no second attempt.
        assert mock_automation.run.call_count == 1
        mock_failure_task.assert_called_once()


# ---------------------------------------------------------------------------
# Tests: _run_automation failure path
# ---------------------------------------------------------------------------


class TestRunAutomationFailure:
    """Other failures must set permit to failed and create a failure task."""

    async def test_generic_failure_sets_failed_status_and_creates_task(self, db):
        """On a non-duplicate, non-payment failure, permit is failed and task created."""
        carrier = await _create_carrier(db, usdot="8999004")
        vehicle = await _create_vehicle(db, carrier.id)
        permit = await _create_permit(db, carrier.id, vehicle.id, retry_count=1)
        permit_id = permit.id

        failure_result = _make_failure_result(
            error="login_failed", message="Portal login failed"
        )
        credential = _make_mock_credential()
        carrier_obj = _make_mock_carrier(usdot="8999004")
        original_get = db.get

        mock_automation = AsyncMock()
        mock_automation.run = AsyncMock(return_value=failure_result)
        mock_automation_class = MagicMock(return_value=mock_automation)

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        db.execute = _make_db_execute(credential, cards=[])
        db.get = _make_db_get(original_get, vehicle, carrier_obj)

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "src.workers.tasks.permit_automation._get_automation_class",
                return_value=mock_automation_class,
            ),
            patch(_PATCH_FAILURE_TASK, new_callable=AsyncMock) as mock_failure_task,
        ):
            from src.workers.tasks.permit_automation import _run_automation

            result = await _run_automation(permit_id)

        updated = await db.get(VehiclePermit, permit_id)
        assert updated.status == PermitStatus.failed
        assert updated.retry_count == 2  # incremented from 1
        assert updated.error_message is not None
        mock_failure_task.assert_called_once()
        assert result["success"] is False
        assert "error" in result

    async def test_no_automation_class_fails_permit_early(self, db):
        """When _get_automation_class returns None, permit is set to failed immediately."""
        carrier = await _create_carrier(db, usdot="8999005")
        vehicle = await _create_vehicle(db, carrier.id)
        permit = await _create_permit(db, carrier.id, vehicle.id)
        permit_id = permit.id

        credential = _make_mock_credential()
        carrier_obj = _make_mock_carrier(usdot="8999005")
        original_get = db.get

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        db.execute = _make_db_execute(credential, cards=[])
        db.get = _make_db_get(original_get, vehicle, carrier_obj)

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "src.workers.tasks.permit_automation._get_automation_class",
                return_value=None,
            ),
            patch(_PATCH_FAILURE_TASK, new_callable=AsyncMock) as mock_failure_task,
        ):
            from src.workers.tasks.permit_automation import _run_automation

            result = await _run_automation(permit_id)

        updated = await db.get(VehiclePermit, permit_id)
        assert updated.status == PermitStatus.failed
        assert "No automation class" in (updated.error_message or "")
        mock_failure_task.assert_called_once()
        assert result["success"] is False


class TestRunAutomationVehicleScope:
    """A permit naming another carrier's vehicle never reaches a portal."""

    async def test_another_carriers_vehicle_fails_before_the_portal(self, db):
        """A permit written before the route checked the id still names it."""
        carrier = await _create_carrier(db, usdot="8999006")
        other = await _create_carrier(db, usdot="8999007")
        foreign_vehicle = await _create_vehicle(db, other.id)
        permit = await _create_permit(db, carrier.id, foreign_vehicle.id)
        permit_id = permit.id

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "src.workers.tasks.permit_automation._get_automation_class",
            ) as get_automation_class,
        ):
            from src.workers.tasks.permit_automation import _run_automation

            result = await _run_automation(permit_id)

        updated = await db.get(VehiclePermit, permit_id)
        assert updated.status == PermitStatus.failed
        assert updated.error_message == "Vehicle not found"
        assert result == {"success": False, "error": "Vehicle not found"}
        get_automation_class.assert_not_called()


# ---------------------------------------------------------------------------
# Tests: _get_automation_class
# ---------------------------------------------------------------------------


class TestGetAutomationClass:
    """_get_automation_class must return None for unregistered permit types."""

    def test_returns_none_for_unknown_permit_type(self):
        """Unregistered permit type must return None."""
        from src.workers.tasks.permit_automation import _get_automation_class

        result = _get_automation_class("unknown_state")
        assert result is None

    def test_returns_none_for_empty_string(self):
        """Empty string permit type must return None without raising."""
        from src.workers.tasks.permit_automation import _get_automation_class

        result = _get_automation_class("")
        assert result is None

    @pytest.mark.parametrize("permit_type", ["oregon", "new_york", "new_mexico"])
    def test_returns_class_for_registered_permit_types(self, permit_type: str):
        """Registered permit types must return a non-None automation class."""
        from src.workers.tasks.permit_automation import _get_automation_class

        result = _get_automation_class(permit_type)
        assert result is not None, (
            f"Expected a class for permit_type={permit_type!r}, got None"
        )
