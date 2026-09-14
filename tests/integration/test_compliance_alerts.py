"""
Integration tests for the compliance alert generation system.
"""

from datetime import UTC, datetime, timedelta

import pytest_asyncio
from fleetmule_core.constants.required_documents import resolve_effective_required_types
from fleetmule_core.models.carrier import (
    CDL_CATEGORY,
    DOC_CATEGORY_PREFIX,
    Alert,
    AlertSeverity,
    AlertStatus,
    doc_category,
)
from fleetmule_core.models.carrier import (
    Carrier as Client,
)
from fleetmule_core.models.document import DocumentStatus, EntityDocument
from fleetmule_core.models.driver import (
    Driver,
    DriverStatus,
    LifecycleStage,
    Vehicle,
    VehicleStatus,
)
from fleetmule_core.services.compliance_service import (
    EXPIRY_ALERT_WINDOW_DAYS,
    EXPIRY_CRITICAL_THRESHOLD_DAYS,
    _auto_resolve_stale_alerts,
    _check_cdl_expiry,
    _check_document_expiry,
    _get_required_doc_types,
    _upsert_alert,
    generate_client_alerts,
)
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def sqlmodel_db(engine: AsyncEngine):
    async with engine.connect() as connection:
        transaction = await connection.begin()
        session = AsyncSession(bind=connection, expire_on_commit=False)
        yield session
        await session.close()
        await transaction.rollback()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, usdot: str = "8880001") -> Client:
    carrier = Client(
        name="Alert Test Carrier LLC",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _make_alert(
    db: AsyncSession,
    client_id: int,
    *,
    category: str = CDL_CATEGORY,
    status: AlertStatus = AlertStatus.active,
    entity_type: str = "driver",
    entity_id: int = 1,
    severity: AlertSeverity = AlertSeverity.warning,
    title: str = "Test Alert",
    message: str = "Test message",
) -> Alert:
    alert = Alert(
        client_id=client_id,
        category=category,
        status=status,
        entity_type=entity_type,
        entity_id=entity_id,
        entity_name="Test Entity",
        severity=severity,
        title=title,
        message=message,
    )
    if status == AlertStatus.resolved:
        alert.resolved_at = datetime.now(UTC)
        alert.resolved_by = "user:1"
    await alert.save(db)
    return alert


async def _make_driver(
    db: AsyncSession,
    client_id: int,
    *,
    status: DriverStatus = DriverStatus.active,
    license_expiry: datetime | None = None,
    first_name: str = "Test",
    last_name: str = "Driver",
    lifecycle_stage: LifecycleStage = LifecycleStage.lead,
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name=first_name,
        last_name=last_name,
        status=status,
        license_expiry=license_expiry,
        lifecycle_stage=lifecycle_stage,
    )
    await driver.save(db)
    return driver


async def _make_vehicle(
    db: AsyncSession,
    client_id: int,
    *,
    unit_number: str = "T-100",
    status: VehicleStatus = VehicleStatus.active,
) -> Vehicle:
    vehicle = Vehicle(
        client_id=client_id,
        unit_number=unit_number,
        status=status,
    )
    await vehicle.save(db)
    return vehicle


async def _make_document(
    db: AsyncSession,
    client_id: int,
    entity_type: str,
    entity_id: int,
    document_type: str,
    *,
    expiry_date: datetime | None = None,
    status: DocumentStatus = DocumentStatus.valid,
) -> EntityDocument:
    doc = EntityDocument(
        client_id=client_id,
        entity_type=entity_type,
        entity_id=entity_id,
        document_type=document_type,
        status=status,
        expiry_date=expiry_date,
    )
    await doc.save(db)
    return doc


# ---------------------------------------------------------------------------
# Tests — _upsert_alert
# ---------------------------------------------------------------------------


class TestUpsertAlert:
    async def test_dismissed_reactivated_on_recurrence(self, sqlmodel_db: AsyncSession):
        """A previously dismissed alert reactivates when the condition recurs.

        ALERT-1: manual resolve/dismiss endpoints were removed — alerts only
        ever close via the system compliance scan's auto-resolve. Dismissed
        alerts must reactivate exactly like resolved ones.
        """
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880001")
        existing = await _make_alert(
            db,
            carrier.id,
            status=AlertStatus.dismissed,
            entity_id=99,
            title="Original Title",
            message="Original message",
        )
        existing.resolved_at = datetime.now(UTC)
        existing.resolved_by = "user:1"
        await existing.save(db)
        original_id = existing.id

        alert, is_new = await _upsert_alert(
            db,
            client_id=carrier.id,
            category=CDL_CATEGORY,
            entity_type="driver",
            entity_id=99,
            entity_name="Test Entity",
            severity=AlertSeverity.critical,
            title="New Title",
            message="New message",
        )
        await db.flush()

        # Dismissed reactivates — same behaviour as resolved.
        assert is_new is False
        assert alert.id == original_id
        assert alert.status == AlertStatus.active
        assert alert.resolved_at is None
        assert alert.resolved_by is None
        assert alert.title == "New Title"

    async def test_resolved_reactivated(self, sqlmodel_db: AsyncSession):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880002")
        existing = await _make_alert(
            db,
            carrier.id,
            status=AlertStatus.resolved,
            entity_id=88,
            severity=AlertSeverity.warning,
            title="Old Title",
            message="Old message",
        )
        original_id = existing.id

        alert, is_new = await _upsert_alert(
            db,
            client_id=carrier.id,
            category=CDL_CATEGORY,
            entity_type="driver",
            entity_id=88,
            entity_name="Test Entity",
            severity=AlertSeverity.critical,
            title="Updated Title",
            message="Updated message",
        )
        await db.flush()

        assert is_new is False
        assert alert.id == original_id
        assert alert.status == AlertStatus.active
        assert alert.resolved_at is None
        assert alert.resolved_by is None
        assert alert.severity == AlertSeverity.critical
        assert alert.title == "Updated Title"

    async def test_active_updated(self, sqlmodel_db: AsyncSession):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880003")
        existing = await _make_alert(
            db,
            carrier.id,
            status=AlertStatus.active,
            entity_id=77,
            severity=AlertSeverity.warning,
            title="Original Title",
            message="Original message",
        )
        original_id = existing.id

        alert, is_new = await _upsert_alert(
            db,
            client_id=carrier.id,
            category=CDL_CATEGORY,
            entity_type="driver",
            entity_id=77,
            entity_name="Test Entity",
            severity=AlertSeverity.critical,
            title="Changed Title",
            message="Changed message",
        )
        await db.flush()

        assert is_new is False
        assert alert.id == original_id
        assert alert.status == AlertStatus.active
        assert alert.severity == AlertSeverity.critical
        assert alert.title == "Changed Title"

    async def test_new_when_no_existing(self, sqlmodel_db: AsyncSession):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880004")

        alert, is_new = await _upsert_alert(
            db,
            client_id=carrier.id,
            category=CDL_CATEGORY,
            entity_type="driver",
            entity_id=55,
            entity_name="Brand New Driver",
            severity=AlertSeverity.warning,
            title="New Alert",
            message="No prior alert existed",
        )
        await db.flush()
        await db.refresh(alert)

        assert is_new is True
        assert alert.id is not None
        assert alert.status == AlertStatus.active
        assert alert.title == "New Alert"


# ---------------------------------------------------------------------------
# Tests — _check_cdl_expiry
# ---------------------------------------------------------------------------


class TestCheckCdlExpiry:
    async def test_skips_inactive_driver(self, sqlmodel_db: AsyncSession):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880005")
        driver = await _make_driver(
            db,
            carrier.id,
            status=DriverStatus.inactive,
            license_expiry=datetime.now(UTC) + timedelta(days=15),
        )

        new_count, updated_count = await _check_cdl_expiry(db, carrier.id, driver)
        await db.flush()

        assert new_count == 0
        assert updated_count == 0
        result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id, Alert.category == CDL_CATEGORY
            )
        )
        assert len(result.all()) == 0

    async def test_skips_none_license_expiry(self, sqlmodel_db: AsyncSession):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880006")
        driver = await _make_driver(db, carrier.id, status=DriverStatus.active)

        new_count, updated_count = await _check_cdl_expiry(db, carrier.id, driver)
        await db.flush()

        assert new_count == 0
        assert updated_count == 0

    async def test_critical_when_expiring_soon(self, sqlmodel_db: AsyncSession):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880007")
        expiry = datetime.now(UTC) + timedelta(days=EXPIRY_CRITICAL_THRESHOLD_DAYS)
        driver = await _make_driver(
            db,
            carrier.id,
            status=DriverStatus.active,
            license_expiry=expiry,
            lifecycle_stage=LifecycleStage.active,
        )

        new_count, _ = await _check_cdl_expiry(db, carrier.id, driver)
        await db.flush()

        assert new_count == 1
        result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id, Alert.category == CDL_CATEGORY
            )
        )
        alert = result.one()
        assert alert.severity == AlertSeverity.critical
        assert "Expiring in" in alert.title

    async def test_warning_when_expiring_moderately(self, sqlmodel_db: AsyncSession):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880008")
        expiry = datetime.now(UTC) + timedelta(days=EXPIRY_ALERT_WINDOW_DAYS - 5)
        driver = await _make_driver(
            db,
            carrier.id,
            status=DriverStatus.active,
            license_expiry=expiry,
            lifecycle_stage=LifecycleStage.active,
        )

        new_count, _ = await _check_cdl_expiry(db, carrier.id, driver)
        await db.flush()

        assert new_count == 1
        result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id, Alert.category == CDL_CATEGORY
            )
        )
        alert = result.one()
        assert alert.severity == AlertSeverity.warning

    async def test_no_alert_when_far_future(self, sqlmodel_db: AsyncSession):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880009")
        expiry = datetime.now(UTC) + timedelta(days=120)
        driver = await _make_driver(
            db,
            carrier.id,
            status=DriverStatus.active,
            license_expiry=expiry,
        )

        new_count, updated_count = await _check_cdl_expiry(db, carrier.id, driver)
        await db.flush()

        assert new_count == 0
        assert updated_count == 0

    async def test_critical_when_already_expired(self, sqlmodel_db: AsyncSession):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880010")
        expiry = datetime.now(UTC) - timedelta(days=10)
        driver = await _make_driver(
            db,
            carrier.id,
            status=DriverStatus.active,
            license_expiry=expiry,
            lifecycle_stage=LifecycleStage.active,
        )

        new_count, _ = await _check_cdl_expiry(db, carrier.id, driver)
        await db.flush()

        assert new_count == 1
        result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id, Alert.category == CDL_CATEGORY
            )
        )
        alert = result.one()
        assert alert.severity == AlertSeverity.critical
        assert "Expired" in alert.title


# ---------------------------------------------------------------------------
# Tests — _check_document_expiry
# ---------------------------------------------------------------------------


class TestCheckDocumentExpiry:
    async def test_no_alert_when_no_document(self, sqlmodel_db: AsyncSession):
        """No doc uploaded -> fires a 'Missing' warning alert."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880020")
        driver = await _make_driver(db, carrier.id)

        new_count, updated_count = await _check_document_expiry(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Test Driver",
            "Medical card",
        )
        await db.flush()

        assert new_count == 1
        assert updated_count == 0
        category = doc_category("Medical card")
        result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.category == category,
            )
        )
        alert = result.one()
        assert alert.severity == AlertSeverity.warning
        assert alert.title == "Missing Medical card"
        assert alert.metadata_ is not None
        assert alert.metadata_["check"] == "missing_document"
        assert alert.metadata_["document_type"] == "Medical card"

    async def test_no_alert_when_expiry_null(self, sqlmodel_db: AsyncSession):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880021")
        driver = await _make_driver(db, carrier.id)
        await _make_document(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Medical Card",
            expiry_date=None,
        )

        new_count, updated_count = await _check_document_expiry(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Test Driver",
            "Medical Card",
        )
        await db.flush()

        assert new_count == 0
        assert updated_count == 0

    async def test_no_alert_when_far_future(self, sqlmodel_db: AsyncSession):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880022")
        driver = await _make_driver(db, carrier.id)
        await _make_document(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Medical Card",
            expiry_date=datetime.now(UTC) + timedelta(days=120),
        )

        new_count, updated_count = await _check_document_expiry(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Test Driver",
            "Medical Card",
        )
        await db.flush()

        assert new_count == 0
        assert updated_count == 0

    async def test_warning_when_expiring_moderately(self, sqlmodel_db: AsyncSession):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880023")
        driver = await _make_driver(db, carrier.id)
        await _make_document(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Medical Card",
            expiry_date=datetime.now(UTC)
            + timedelta(days=EXPIRY_ALERT_WINDOW_DAYS - 5),
        )

        new_count, _ = await _check_document_expiry(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Test Driver",
            "Medical Card",
        )
        await db.flush()

        assert new_count == 1
        category = doc_category("Medical Card")
        result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.category == category,
            )
        )
        alert = result.one()
        assert alert.severity == AlertSeverity.warning
        assert "Expiring in" in alert.title

    async def test_critical_when_expiring_soon(self, sqlmodel_db: AsyncSession):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880024")
        driver = await _make_driver(db, carrier.id)
        await _make_document(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Medical Card",
            expiry_date=datetime.now(UTC)
            + timedelta(days=EXPIRY_CRITICAL_THRESHOLD_DAYS),
        )

        new_count, _ = await _check_document_expiry(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Test Driver",
            "Medical Card",
        )
        await db.flush()

        assert new_count == 1
        category = doc_category("Medical Card")
        result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.category == category,
            )
        )
        alert = result.one()
        assert alert.severity == AlertSeverity.critical

    async def test_expired_doc_treated_as_missing(self, sqlmodel_db: AsyncSession):
        """An expired document triggers a critical expiry alert.

        The service marks the document as expired then fires an expiry alert
        (severity=critical, title contains 'Expired') rather than treating it
        as absent.
        """
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880025")
        driver = await _make_driver(db, carrier.id)
        await _make_document(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Medical Card",
            expiry_date=datetime.now(UTC) - timedelta(days=5),
        )

        new_count, _ = await _check_document_expiry(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Test Driver",
            "Medical Card",
        )
        await db.flush()

        assert new_count == 1
        category = doc_category("Medical Card")
        result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.category == category,
            )
        )
        alert = result.one()
        # Expired doc gets a critical expiry alert, not a missing alert
        assert alert.severity == AlertSeverity.critical
        assert "Expired" in alert.title

    async def test_skips_rejected_document(self, sqlmodel_db: AsyncSession):
        """All docs rejected -> fires a 'Missing' warning (rejected docs don't count)."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880026")
        driver = await _make_driver(db, carrier.id)
        await _make_document(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Medical Card",
            expiry_date=datetime.now(UTC)
            + timedelta(days=EXPIRY_CRITICAL_THRESHOLD_DAYS),
            status=DocumentStatus.rejected,
        )

        new_count, updated_count = await _check_document_expiry(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Test Driver",
            "Medical Card",
        )
        await db.flush()

        assert new_count == 1
        assert updated_count == 0
        category = doc_category("Medical Card")
        result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.category == category,
            )
        )
        alert = result.one()
        assert alert.title == "Missing Medical Card"
        assert alert.metadata_["check"] == "missing_document"

    async def test_vehicle_document_expiry(self, sqlmodel_db: AsyncSession):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880027")
        vehicle = await _make_vehicle(db, carrier.id, unit_number="T-200")
        await _make_document(
            db,
            carrier.id,
            "vehicle",
            vehicle.id,
            "Annual vehicle inspection certificate",
            expiry_date=datetime.now(UTC)
            + timedelta(days=EXPIRY_CRITICAL_THRESHOLD_DAYS),
        )

        new_count, _ = await _check_document_expiry(
            db,
            carrier.id,
            "vehicle",
            vehicle.id,
            "T-200",
            "Annual vehicle inspection certificate",
        )
        await db.flush()

        assert new_count == 1
        category = doc_category("Annual vehicle inspection certificate")
        result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.category == category,
            )
        )
        alert = result.one()
        assert alert.severity == AlertSeverity.critical
        assert alert.entity_type == "vehicle"

    async def test_pending_review_doc_also_fires(self, sqlmodel_db: AsyncSession):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880028")
        driver = await _make_driver(db, carrier.id)
        await _make_document(
            db,
            carrier.id,
            "driver",
            driver.id,
            "CDL Front",
            expiry_date=datetime.now(UTC)
            + timedelta(days=EXPIRY_ALERT_WINDOW_DAYS - 5),
            status=DocumentStatus.pending_review,
        )

        new_count, _ = await _check_document_expiry(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Test Driver",
            "CDL Front",
        )
        await db.flush()

        assert new_count == 1

    async def test_missing_doc_alert_resolves_when_uploaded_no_expiry(
        self, sqlmodel_db: AsyncSession
    ):
        """Seeded missing alert resolves when a valid doc with no expiry is uploaded."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880030")
        driver = await _make_driver(db, carrier.id)
        category = doc_category("Medical card")

        # Seed the missing alert
        missing_alert = await _make_alert(
            db,
            carrier.id,
            category=category,
            entity_type="driver",
            entity_id=driver.id,
            title="Missing Medical card",
            message="Test Driver is missing required document: Medical card.",
        )
        missing_alert.metadata_ = {
            "check": "missing_document",
            "document_type": "Medical card",
        }
        db.add(missing_alert)
        await db.flush()

        # Upload a valid doc with no expiry
        await _make_document(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Medical card",
            expiry_date=None,
            status=DocumentStatus.valid,
        )
        await db.flush()

        vehicles: list[Vehicle] = []
        resolved = await _auto_resolve_stale_alerts(
            # No VehicleAssignment rows anywhere in this module, so no driver is
            # assigned. The argument only decides whether an
            # ``unassigned_vehicle`` alert resolves; the alerts here are
            # document ones.
            db,
            carrier.id,
            carrier,
            [driver],
            vehicles,
            set(),
        )
        await db.flush()

        assert resolved == 1
        result = await db.exec(select(Alert).where(Alert.id == missing_alert.id))
        alert = result.one()
        assert alert.status == AlertStatus.resolved

    async def test_missing_doc_alert_resolves_when_uploaded_far_future(
        self, sqlmodel_db: AsyncSession
    ):
        """Seeded missing alert resolves when a valid doc with far-future expiry is uploaded."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880031")
        driver = await _make_driver(db, carrier.id)
        category = doc_category("Medical card")

        missing_alert = await _make_alert(
            db,
            carrier.id,
            category=category,
            entity_type="driver",
            entity_id=driver.id,
            title="Missing Medical card",
            message="Test Driver is missing required document: Medical card.",
        )
        missing_alert.metadata_ = {
            "check": "missing_document",
            "document_type": "Medical card",
        }
        db.add(missing_alert)
        await db.flush()

        # Upload a valid doc with expiry far in the future (> 90 days)
        await _make_document(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Medical card",
            expiry_date=datetime.now(UTC) + timedelta(days=200),
            status=DocumentStatus.valid,
        )
        await db.flush()

        vehicles: list[Vehicle] = []
        resolved = await _auto_resolve_stale_alerts(
            # No VehicleAssignment rows anywhere in this module, so no driver is
            # assigned. The argument only decides whether an
            # ``unassigned_vehicle`` alert resolves; the alerts here are
            # document ones.
            db,
            carrier.id,
            carrier,
            [driver],
            vehicles,
            set(),
        )
        await db.flush()

        assert resolved == 1
        result = await db.exec(select(Alert).where(Alert.id == missing_alert.id))
        alert = result.one()
        assert alert.status == AlertStatus.resolved

    async def test_missing_doc_alert_stays_active_when_only_rejected_doc(
        self, sqlmodel_db: AsyncSession
    ):
        """Missing alert stays active when only a rejected doc exists."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880032")
        driver = await _make_driver(db, carrier.id)
        category = doc_category("Medical card")

        missing_alert = await _make_alert(
            db,
            carrier.id,
            category=category,
            entity_type="driver",
            entity_id=driver.id,
            title="Missing Medical card",
            message="Test Driver is missing required document: Medical card.",
        )
        missing_alert.metadata_ = {
            "check": "missing_document",
            "document_type": "Medical card",
        }
        db.add(missing_alert)
        await db.flush()

        # Upload only a rejected doc
        await _make_document(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Medical card",
            expiry_date=datetime.now(UTC) + timedelta(days=200),
            status=DocumentStatus.rejected,
        )
        await db.flush()

        vehicles: list[Vehicle] = []
        resolved = await _auto_resolve_stale_alerts(
            # No VehicleAssignment rows anywhere in this module, so no driver is
            # assigned. The argument only decides whether an
            # ``unassigned_vehicle`` alert resolves; the alerts here are
            # document ones.
            db,
            carrier.id,
            carrier,
            [driver],
            vehicles,
            set(),
        )
        await db.flush()

        assert resolved == 0
        result = await db.exec(select(Alert).where(Alert.id == missing_alert.id))
        alert = result.one()
        assert alert.status == AlertStatus.active

    async def test_missing_doc_alert_transitions_to_expiring_on_upload(
        self, sqlmodel_db: AsyncSession
    ):
        """Missing alert transitions to expiry alert when doc with near-term expiry is uploaded."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880033")
        driver = await _make_driver(db, carrier.id)
        name = "Test Driver"

        # Start with a missing alert
        _, _ = await _check_document_expiry(
            db, carrier.id, "driver", driver.id, name, "Medical card"
        )
        await db.flush()

        category = doc_category("Medical card")
        result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id, Alert.category == category
            )
        )
        missing_alert = result.one()
        assert missing_alert.title == "Missing Medical card"
        alert_id = missing_alert.id

        # Upload a doc with near-term expiry (15 days)
        await _make_document(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Medical card",
            expiry_date=datetime.now(UTC)
            + timedelta(days=EXPIRY_CRITICAL_THRESHOLD_DAYS),
            status=DocumentStatus.valid,
        )
        await db.flush()

        # Run the check again — should transition the same alert row
        _, _ = await _check_document_expiry(
            db, carrier.id, "driver", driver.id, name, "Medical card"
        )
        await db.flush()

        result = await db.exec(select(Alert).where(Alert.id == alert_id))
        transitioned = result.one()
        assert transitioned.severity == AlertSeverity.critical
        assert "Expiring in" in transitioned.title
        assert transitioned.metadata_ is not None
        assert "document_id" in transitioned.metadata_
        assert "days_until_expiry" in transitioned.metadata_

    async def test_doc_type_normalization_matches_trailing_whitespace_and_case(
        self, sqlmodel_db: AsyncSession
    ):
        """Required type 'Medical card' matches stored '  Medical Card  ' (lower + trim)."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880034")
        driver = await _make_driver(db, carrier.id)

        # Upload doc with leading/trailing whitespace and wrong casing
        await _make_document(
            db,
            carrier.id,
            "driver",
            driver.id,
            "  Medical Card  ",
            expiry_date=None,
            status=DocumentStatus.valid,
        )
        await db.flush()

        # Query with canonical required type — should find the doc (no missing alert)
        new_count, updated_count = await _check_document_expiry(
            db,
            carrier.id,
            "driver",
            driver.id,
            "Test Driver",
            "Medical card",
        )
        await db.flush()

        # Doc found (no expiry) -> no alert at all
        assert new_count == 0
        assert updated_count == 0


# ---------------------------------------------------------------------------
# Tests — generate_client_alerts (end-to-end)
# ---------------------------------------------------------------------------


class TestGenerateClientAlerts:
    async def test_active_driver_no_docs_generates_missing_alerts(
        self, sqlmodel_db: AsyncSession
    ):
        """Active driver with no docs generates one missing alert per required driver doc type."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880040")
        driver = await _make_driver(
            db,
            carrier.id,
            status=DriverStatus.active,
            lifecycle_stage=LifecycleStage.active,
        )

        await generate_client_alerts(carrier.id, db)

        required_driver_docs = _get_required_doc_types(carrier, "driver")

        # Verify driver-scoped missing doc alerts
        alerts_result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.status == AlertStatus.active,
                Alert.entity_type == "driver",
                Alert.entity_id == driver.id,
                # Document alerts only. A scan of an active driver with no
                # vehicle also raises an ``unassigned_vehicle`` alert on the
                # same driver, which these counts are not about.
                col(Alert.category).startswith(DOC_CATEGORY_PREFIX),
            )
        )
        driver_alerts = list(alerts_result.all())
        assert len(driver_alerts) == len(required_driver_docs)
        for alert in driver_alerts:
            assert alert.category.startswith("doc:")
            assert alert.metadata_ is not None
            assert alert.metadata_["check"] == "missing_document"

    async def test_legacy_global_driver_key_no_longer_merged(
        self, sqlmodel_db: AsyncSession
    ):
        """PR #126's additive ``global_driver`` settings key is neutralized by
        ENG-310 — it's no longer merged into the per-driver required list or
        scanned for compliance."""
        from sqlalchemy.orm.attributes import flag_modified

        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880050")
        carrier.settings = {
            "required_documents": {
                "driver": ["CDL Front"],
                "global_driver": ["Fleet Handbook"],
            }
        }
        flag_modified(carrier, "settings")
        await carrier.save(db)

        driver = await _make_driver(
            db,
            carrier.id,
            status=DriverStatus.active,
            lifecycle_stage=LifecycleStage.active,
        )

        await generate_client_alerts(carrier.id, db)

        required_docs = _get_required_doc_types(carrier, "driver")
        assert required_docs == ["CDL Front"]

        alerts_result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.status == AlertStatus.active,
                Alert.entity_type == "driver",
                Alert.entity_id == driver.id,
                # Document alerts only. A scan of an active driver with no
                # vehicle also raises an ``unassigned_vehicle`` alert on the
                # same driver, which these counts are not about.
                col(Alert.category).startswith(DOC_CATEGORY_PREFIX),
            )
        )
        driver_alerts = list(alerts_result.all())
        assert len(driver_alerts) == 1
        titles = {a.title for a in driver_alerts}
        assert titles == {"Missing CDL Front"}

    async def test_global_prefixed_carrier_type_generates_single_carrier_alert(
        self, sqlmodel_db: AsyncSession
    ):
        """ENG-310: a ``Global Drivers Document::`` prefixed entry in the
        carrier's own required-documents list produces exactly one
        carrier-level missing-doc alert — not a per-driver one — even though
        it's also included in the driver's *display* required-types list."""
        from fleetmule_core.constants.required_documents import (
            GLOBAL_DRIVERS_DOC_PREFIX,
        )
        from sqlalchemy.orm.attributes import flag_modified

        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880053")
        global_type = f"{GLOBAL_DRIVERS_DOC_PREFIX}Fleet Handbook"
        carrier.settings = {
            "required_documents": {
                "driver": ["CDL Front"],
                "vehicle": [],
                "carrier": [global_type],
            }
        }
        flag_modified(carrier, "settings")
        await carrier.save(db)

        driver = await _make_driver(
            db,
            carrier.id,
            status=DriverStatus.active,
            lifecycle_stage=LifecycleStage.active,
        )

        # Display list (used by the frontend) includes the matching global.
        display_required_docs = resolve_effective_required_types(
            carrier.settings, "driver"
        )
        assert display_required_docs == ["CDL Front", global_type]

        # Compliance-scan list (used internally) excludes it — the global
        # file's presence is checked once, at the carrier level.
        scan_required_docs = _get_required_doc_types(carrier, "driver")
        assert scan_required_docs == ["CDL Front"]

        await generate_client_alerts(carrier.id, db)

        driver_alerts_result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.status == AlertStatus.active,
                Alert.entity_type == "driver",
                Alert.entity_id == driver.id,
                # Document alerts only. A scan of an active driver with no
                # vehicle also raises an ``unassigned_vehicle`` alert on the
                # same driver, which these counts are not about.
                col(Alert.category).startswith(DOC_CATEGORY_PREFIX),
            )
        )
        driver_alerts = list(driver_alerts_result.all())
        assert {a.title for a in driver_alerts} == {"Missing CDL Front"}

        carrier_alerts_result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.status == AlertStatus.active,
                Alert.entity_type == "carrier",
            )
        )
        carrier_alerts = list(carrier_alerts_result.all())
        assert len(carrier_alerts) == 1
        assert carrier_alerts[0].title == "Missing Fleet Handbook"

    async def test_truck_and_trailer_use_separate_required_lists(
        self, sqlmodel_db: AsyncSession
    ):
        """Tractors and trailers each get their own required-doc compliance checks."""
        from fleetmule_core.models.driver import VehicleType
        from sqlalchemy.orm.attributes import flag_modified

        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880051")
        carrier.settings = {
            "required_documents": {
                "driver": [],
                "vehicle": [],
                "carrier": [],
                "truck": ["Truck Insurance"],
                "trailer": ["Trailer Registration"],
            }
        }
        flag_modified(carrier, "settings")
        await carrier.save(db)

        tractor = await _make_vehicle(db, carrier.id, unit_number="TRK-1")
        tractor.type = VehicleType.tractor
        await tractor.save(db)

        trailer = await _make_vehicle(db, carrier.id, unit_number="TRL-1")
        trailer.type = VehicleType.trailer
        await trailer.save(db)

        await generate_client_alerts(carrier.id, db)

        tractor_alerts_result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.entity_type == "vehicle",
                Alert.entity_id == tractor.id,
                Alert.status == AlertStatus.active,
            )
        )
        tractor_titles = {a.title for a in tractor_alerts_result.all()}
        assert "Missing Truck Insurance" in tractor_titles
        assert "Missing Trailer Registration" not in tractor_titles

        trailer_alerts_result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.entity_type == "vehicle",
                Alert.entity_id == trailer.id,
                Alert.status == AlertStatus.active,
            )
        )
        trailer_titles = {a.title for a in trailer_alerts_result.all()}
        assert "Missing Trailer Registration" in trailer_titles
        assert "Missing Truck Insurance" not in trailer_titles

    async def test_legacy_global_vehicle_key_no_longer_merged(
        self, sqlmodel_db: AsyncSession
    ):
        """PR #126's additive ``global_vehicle`` settings key is neutralized
        by ENG-310 — it's no longer merged into the per-vehicle required list
        or scanned for compliance."""
        from fleetmule_core.models.driver import VehicleType
        from sqlalchemy.orm.attributes import flag_modified

        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880052")
        carrier.settings = {
            "required_documents": {
                "driver": [],
                "vehicle": [],
                "carrier": [],
                "truck": ["Truck Insurance"],
                "global_vehicle": ["Fleet-wide Permit"],
            }
        }
        flag_modified(carrier, "settings")
        await carrier.save(db)

        tractor = await _make_vehicle(db, carrier.id, unit_number="TRK-2")
        tractor.type = VehicleType.tractor
        await tractor.save(db)

        await generate_client_alerts(carrier.id, db)

        required_docs = _get_required_doc_types(
            carrier, "vehicle", vehicle_type=VehicleType.tractor
        )
        assert required_docs == ["Truck Insurance"]

        alerts_result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.entity_type == "vehicle",
                Alert.entity_id == tractor.id,
                Alert.status == AlertStatus.active,
            )
        )
        titles = {a.title for a in alerts_result.all()}
        assert titles == {"Missing Truck Insurance"}

    async def test_global_fleet_prefixed_type_generates_single_carrier_alert(
        self, sqlmodel_db: AsyncSession
    ):
        """ENG-310: a ``Global Fleet Document::`` prefixed entry in the
        carrier's required-documents list produces exactly one carrier-level
        missing-doc alert covering the whole fleet — not one per vehicle."""
        from fleetmule_core.constants.required_documents import (
            GLOBAL_FLEET_DOC_PREFIX,
        )
        from fleetmule_core.models.driver import VehicleType
        from sqlalchemy.orm.attributes import flag_modified

        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880054")
        global_type = f"{GLOBAL_FLEET_DOC_PREFIX}Safety Policy"
        carrier.settings = {
            "required_documents": {
                "driver": [],
                "vehicle": [],
                "truck": ["Truck Insurance"],
                "trailer": [],
                "carrier": [global_type],
            }
        }
        flag_modified(carrier, "settings")
        await carrier.save(db)

        tractor = await _make_vehicle(db, carrier.id, unit_number="TRK-3")
        tractor.type = VehicleType.tractor
        await tractor.save(db)
        trailer = await _make_vehicle(db, carrier.id, unit_number="TRL-1")
        trailer.type = VehicleType.trailer
        await trailer.save(db)

        display_required_docs = resolve_effective_required_types(
            carrier.settings, "vehicle", vehicle_type="tractor"
        )
        assert display_required_docs == ["Truck Insurance", global_type]

        await generate_client_alerts(carrier.id, db)

        vehicle_alerts_result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.entity_type == "vehicle",
                Alert.status == AlertStatus.active,
            )
        )
        vehicle_titles = {a.title for a in vehicle_alerts_result.all()}
        assert vehicle_titles == {"Missing Truck Insurance"}

        carrier_alerts_result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.entity_type == "carrier",
                Alert.status == AlertStatus.active,
            )
        )
        carrier_alerts = list(carrier_alerts_result.all())
        assert len(carrier_alerts) == 1
        assert carrier_alerts[0].title == "Missing Safety Policy"


# ---------------------------------------------------------------------------
# Tests for phantom/duplicate compliance alert fixes (API #33)
# ---------------------------------------------------------------------------


class TestComplianceAlertDeduplication:
    """Running generate_client_alerts twice must produce no new duplicate rows."""

    async def test_two_runs_produce_no_duplicates(self, sqlmodel_db: AsyncSession):
        """Running compliance scan twice yields zero net new alert rows."""
        db = sqlmodel_db
        carrier = await _make_carrier(db, "3300001")
        _driver = await _make_driver(
            db,
            carrier.id,
            status=DriverStatus.active,
            lifecycle_stage=LifecycleStage.active,
            license_expiry=datetime.now(UTC) + timedelta(days=10),
        )

        await generate_client_alerts(carrier.id, db)
        first_count_result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.status == AlertStatus.active,
            )
        )
        first_count = len(list(first_count_result.all()))

        await generate_client_alerts(carrier.id, db)
        second_count_result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.status == AlertStatus.active,
            )
        )
        second_count = len(list(second_count_result.all()))

        assert second_count == first_count, (
            f"Second run produced {second_count - first_count} extra alerts"
        )


class TestInactiveDriverSkipped:
    """Alerts must NOT be generated for inactive or terminated drivers."""

    async def test_inactive_driver_produces_no_cdl_alert(
        self, sqlmodel_db: AsyncSession
    ):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "3300002")
        _driver = await _make_driver(
            db,
            carrier.id,
            status=DriverStatus.inactive,
            lifecycle_stage=LifecycleStage.active,  # explicitly active lifecycle to test status guard
            license_expiry=datetime.now(UTC) + timedelta(days=5),
        )

        await generate_client_alerts(carrier.id, db)

        cdl_alerts = list(
            (
                await db.exec(
                    select(Alert).where(
                        Alert.client_id == carrier.id,
                        Alert.category == CDL_CATEGORY,
                    )
                )
            ).all()
        )
        assert cdl_alerts == []

    async def test_terminated_driver_produces_no_cdl_alert(
        self, sqlmodel_db: AsyncSession
    ):
        db = sqlmodel_db
        carrier = await _make_carrier(db, "3300003")
        _driver = await _make_driver(
            db,
            carrier.id,
            status=DriverStatus.terminated,
            lifecycle_stage=LifecycleStage.active,  # explicitly active lifecycle to test status guard
            license_expiry=datetime.now(UTC) - timedelta(days=30),  # already expired
        )

        await generate_client_alerts(carrier.id, db)

        cdl_alerts = list(
            (
                await db.exec(
                    select(Alert).where(
                        Alert.client_id == carrier.id,
                        Alert.category == CDL_CATEGORY,
                    )
                )
            ).all()
        )
        assert cdl_alerts == []


class TestExpiredDocumentAsMissing:
    """A document past its expiry_date must trigger a critical expiry alert."""

    async def test_expired_doc_triggers_missing_alert(self, sqlmodel_db: AsyncSession):
        """An expired document triggers a critical expiry alert (not a missing alert).

        The service marks the document as expired and fires an expiry alert with
        severity=critical and a title containing 'Expired'.
        """
        db = sqlmodel_db
        carrier = await _make_carrier(db, "3300004")
        driver = await _make_driver(db, carrier.id, status=DriverStatus.active)

        doc_type = "Medical Card"

        # Create a document that expired yesterday
        await _make_document(
            db,
            carrier.id,
            "driver",
            driver.id,
            doc_type,
            expiry_date=datetime.now(UTC) - timedelta(days=1),
            status=DocumentStatus.valid,
        )

        n, u = await _check_document_expiry(
            db, carrier.id, "driver", driver.id, "Test Driver", doc_type
        )

        # An expired doc gets a critical expiry alert
        category = doc_category(doc_type)
        alert_result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.category == category,
                Alert.entity_id == driver.id,
            )
        )
        alert = alert_result.one_or_none()
        assert alert is not None
        assert "expired" in alert.title.lower() or "Expired" in alert.title
