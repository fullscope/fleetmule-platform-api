"""Batch A — NULL-tolerance regression tests for Read schemas.

Each test constructs a schema via model_validate() with the previously-fragile
field set to None and asserts it coerces to the expected default without raising
a ValidationError.  These guard against the CORS-bypass crash class where
model_validate() on a DB row with a legacy NULL non-Optional field raises
ValidationError, escapes CORSMiddleware, and the browser sees net::ERR_FAILED.
"""

from datetime import UTC, datetime

import pytest

# ---------------------------------------------------------------------------
# Tier 1 — previously had NO default (guaranteed crash on NULL)
# ---------------------------------------------------------------------------


class TestVehiclePermitReadNullTolerance:
    """VehiclePermitRead.retry_count: int — no default before fix."""

    def _base(self, **overrides):
        from fleetmule_core.models.permit import PermitStatus, PermitType

        data = {
            "id": 1,
            "client_id": 1,
            "vehicle_id": 1,
            "permit_type": PermitType.irp,
            "status": PermitStatus.pending,
            "auto_renew": False,
        }
        data.update(overrides)
        return data

    def test_retry_count_none_coerces_to_zero(self):
        from src.schemas.permit import VehiclePermitRead

        obj = VehiclePermitRead.model_validate(self._base(retry_count=None))
        assert obj.retry_count == 0

    def test_retry_count_explicit_value_preserved(self):
        from src.schemas.permit import VehiclePermitRead

        obj = VehiclePermitRead.model_validate(self._base(retry_count=3))
        assert obj.retry_count == 3


class TestMaintenanceRecordReadNullTolerance:
    """MaintenanceRecordRead.cost_total: float — no default before fix."""

    def _base(self, **overrides):
        data = {
            "id": 1,
            "vehicle_id": 1,
            "performed_at": datetime.now(UTC),
        }
        data.update(overrides)
        return data

    def test_cost_total_none_coerces_to_zero(self):
        from src.schemas.fleet_maintenance import MaintenanceRecordRead

        obj = MaintenanceRecordRead.model_validate(self._base(cost_total=None))
        assert obj.cost_total == 0.0

    def test_cost_total_explicit_value_preserved(self):
        from src.schemas.fleet_maintenance import MaintenanceRecordRead

        obj = MaintenanceRecordRead.model_validate(self._base(cost_total=150.75))
        assert obj.cost_total == 150.75


class TestMaintenanceAlertReadNullTolerance:
    """MaintenanceAlertRead.is_read: bool — no default before fix."""

    def _base(self, **overrides):
        from fleetmule_core.models.fleet_maintenance import (
            MaintenanceAlertSeverity,
            MaintenanceAlertType,
        )

        data = {
            "id": 1,
            "client_id": 1,
            "type": MaintenanceAlertType.pm_due_soon,
            "severity": MaintenanceAlertSeverity.warning,
            "title": "Test alert",
            "dedupe_key": "key-1",
        }
        data.update(overrides)
        return data

    def test_is_read_none_coerces_to_false(self):
        from src.schemas.fleet_maintenance import MaintenanceAlertRead

        obj = MaintenanceAlertRead.model_validate(self._base(is_read=None))
        assert obj.is_read is False

    def test_is_read_true_preserved(self):
        from src.schemas.fleet_maintenance import MaintenanceAlertRead

        obj = MaintenanceAlertRead.model_validate(self._base(is_read=True))
        assert obj.is_read is True


class TestDVIRDefectReadNullTolerance:
    """DVIRDefectRead.requires_repair: bool — no default before fix."""

    def _base(self, **overrides):
        from fleetmule_core.models.fleet_maintenance import (
            DVIRDefectCategory,
            DVIRDefectSeverity,
            DVIRDefectStatus,
        )

        data = {
            "id": 1,
            "client_id": 1,
            "dvir_id": 1,
            "vehicle_id": 1,
            "category": DVIRDefectCategory.brakes,
            "severity": DVIRDefectSeverity.major,
            "description": "Brake failure",
            "status": DVIRDefectStatus.open,
        }
        data.update(overrides)
        return data

    def test_requires_repair_none_coerces_to_true(self):
        from src.schemas.fleet_maintenance import DVIRDefectRead

        obj = DVIRDefectRead.model_validate(self._base(requires_repair=None))
        # Model default is True (conservative — unknown = assume repair needed).
        assert obj.requires_repair is True

    def test_requires_repair_false_preserved(self):
        from src.schemas.fleet_maintenance import DVIRDefectRead

        obj = DVIRDefectRead.model_validate(self._base(requires_repair=False))
        assert obj.requires_repair is False


class TestViolationReadNullTolerance:
    """ViolationRead.violation_type: str — no default before fix."""

    def _base(self, **overrides):
        data = {
            "id": 1,
            "inspection_id": 1,
            "violation_code": "392.2",
        }
        data.update(overrides)
        return data

    def test_violation_type_none_coerces_to_empty_string(self):
        from src.schemas.compliance import ViolationRead

        obj = ViolationRead.model_validate(self._base(violation_type=None))
        assert obj.violation_type == ""

    def test_violation_type_value_preserved(self):
        from src.schemas.compliance import ViolationRead

        obj = ViolationRead.model_validate(self._base(violation_type="driver"))
        assert obj.violation_type == "driver"


# ---------------------------------------------------------------------------
# Tier 2 — had a default but no mode="before" coercer (explicit NULL crashed)
# ---------------------------------------------------------------------------


class TestInspectionReadNullTolerance:
    """InspectionRead int violation counts — had defaults but no coercers."""

    def _base(self, **overrides):
        from datetime import date

        data = {
            "id": 1,
            "report_number": "RPT-001",
            "inspection_date": date.today(),
        }
        data.update(overrides)
        return data

    def test_total_violations_count_none_coerces_to_zero(self):
        from src.schemas.compliance import InspectionRead

        obj = InspectionRead.model_validate(self._base(total_violations_count=None))
        assert obj.total_violations_count == 0

    def test_vehicle_violations_count_none_coerces_to_zero(self):
        from src.schemas.compliance import InspectionRead

        obj = InspectionRead.model_validate(self._base(vehicle_violations_count=None))
        assert obj.vehicle_violations_count == 0

    def test_driver_violations_count_none_coerces_to_zero(self):
        from src.schemas.compliance import InspectionRead

        obj = InspectionRead.model_validate(self._base(driver_violations_count=None))
        assert obj.driver_violations_count == 0

    def test_oos_total_none_coerces_to_zero(self):
        from src.schemas.compliance import InspectionRead

        obj = InspectionRead.model_validate(self._base(oos_total=None))
        assert obj.oos_total == 0

    def test_all_counts_none_at_once(self):
        from src.schemas.compliance import InspectionRead

        obj = InspectionRead.model_validate(
            self._base(
                total_violations_count=None,
                vehicle_violations_count=None,
                driver_violations_count=None,
                oos_total=None,
            )
        )
        assert obj.total_violations_count == 0
        assert obj.vehicle_violations_count == 0
        assert obj.driver_violations_count == 0
        assert obj.oos_total == 0


class TestCrashReadNullTolerance:
    """CrashRead tow_away / hazmat_released — had defaults but no coercers."""

    def _base(self, **overrides):
        from datetime import date

        data = {
            "id": 1,
            "report_number": "CRASH-001",
            "crash_date": date.today(),
        }
        data.update(overrides)
        return data

    def test_tow_away_none_coerces_to_false(self):
        from src.schemas.compliance import CrashRead

        obj = CrashRead.model_validate(self._base(tow_away=None))
        assert obj.tow_away is False

    def test_hazmat_released_none_coerces_to_false(self):
        from src.schemas.compliance import CrashRead

        obj = CrashRead.model_validate(self._base(hazmat_released=None))
        assert obj.hazmat_released is False

    def test_both_bools_none_at_once(self):
        from src.schemas.compliance import CrashRead

        obj = CrashRead.model_validate(self._base(tow_away=None, hazmat_released=None))
        assert obj.tow_away is False
        assert obj.hazmat_released is False


class TestAlertReadNullTolerance:
    """AlertRead severity / status enums — no defaults before fix."""

    def _base(self, **overrides):
        data = {
            "id": 1,
            "client_id": 1,
            "category": "cdl",
            "title": "CDL Expiring",
            "message": "Driver CDL expires in 30 days.",
        }
        data.update(overrides)
        return data

    def test_severity_none_coerces_to_warning(self):
        from fleetmule_core.models.carrier import AlertSeverity

        from src.schemas.compliance import AlertRead

        obj = AlertRead.model_validate(self._base(severity=None))
        assert obj.severity == AlertSeverity.warning

    def test_status_none_coerces_to_active(self):
        from fleetmule_core.models.carrier import AlertStatus

        from src.schemas.compliance import AlertRead

        obj = AlertRead.model_validate(self._base(status=None))
        assert obj.status == AlertStatus.active

    def test_both_enums_none_at_once(self):
        from fleetmule_core.models.carrier import AlertSeverity, AlertStatus

        from src.schemas.compliance import AlertRead

        obj = AlertRead.model_validate(self._base(severity=None, status=None))
        assert obj.severity == AlertSeverity.warning
        assert obj.status == AlertStatus.active


class TestClientCredentialReadNullTolerance:
    """ClientCredentialRead.status: CredentialStatus — no default before fix."""

    def _base(self, **overrides):
        data = {
            "id": 1,
            "client_id": 1,
            "portal_name": "FMCSA",
            "username": "admin",
        }
        data.update(overrides)
        return data

    def test_status_none_coerces_to_missing(self):
        from fleetmule_core.models.credential import CredentialStatus

        from src.schemas.credential import ClientCredentialRead

        obj = ClientCredentialRead.model_validate(self._base(status=None))
        assert obj.status == CredentialStatus.missing

    def test_status_value_preserved(self):
        from fleetmule_core.models.credential import CredentialStatus

        from src.schemas.credential import ClientCredentialRead

        obj = ClientCredentialRead.model_validate(
            self._base(status=CredentialStatus.verified)
        )
        assert obj.status == CredentialStatus.verified


class TestMyAgreementStatsReadNullTolerance:
    """MyAgreementStatsRead int counts — had defaults but no coercers."""

    def test_all_counts_none_coerce_to_zero(self):
        from src.schemas.esign import MyAgreementStatsRead

        obj = MyAgreementStatsRead.model_validate(
            {
                "out_for_signature": None,
                "completed": None,
                "drafts": None,
                "dismissed": None,
                "total": None,
                "pending": None,
                "partially_signed": None,
                "voided": None,
            }
        )
        assert obj.out_for_signature == 0
        assert obj.completed == 0
        assert obj.drafts == 0
        assert obj.dismissed == 0
        assert obj.total == 0
        assert obj.pending == 0
        assert obj.partially_signed == 0
        assert obj.voided == 0

    def test_explicit_values_preserved(self):
        from src.schemas.esign import MyAgreementStatsRead

        obj = MyAgreementStatsRead(completed=5, total=10)
        assert obj.completed == 5
        assert obj.total == 10


class TestNotificationReadNullTolerance:
    """NotificationRead type / priority / is_read — no defaults before fix."""

    def _base(self, **overrides):
        data = {
            "id": 1,
            "user_id": 1,
            "title": "Test",
            "message": "Test message",
        }
        data.update(overrides)
        return data

    def test_type_none_coerces_to_system(self):
        from fleetmule_core.models.notification import NotificationType

        from src.schemas.notification import NotificationRead

        obj = NotificationRead.model_validate(self._base(type=None))
        assert obj.type == NotificationType.system

    def test_priority_none_coerces_to_normal(self):
        from fleetmule_core.models.notification import NotificationPriority

        from src.schemas.notification import NotificationRead

        obj = NotificationRead.model_validate(self._base(priority=None))
        assert obj.priority == NotificationPriority.normal

    def test_is_read_none_coerces_to_false(self):
        from src.schemas.notification import NotificationRead

        obj = NotificationRead.model_validate(self._base(is_read=None))
        assert obj.is_read is False

    def test_all_fragile_fields_none_at_once(self):
        from fleetmule_core.models.notification import (
            NotificationPriority,
            NotificationType,
        )

        from src.schemas.notification import NotificationRead

        obj = NotificationRead.model_validate(
            self._base(type=None, priority=None, is_read=None)
        )
        assert obj.type == NotificationType.system
        assert obj.priority == NotificationPriority.normal
        assert obj.is_read is False
