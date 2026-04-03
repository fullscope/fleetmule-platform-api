"""
Integration tests for the compliance alert generation system.
"""

from datetime import UTC, datetime, timedelta

import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.db.models.client import (
    Alert,
    AlertCategory,
    AlertSeverity,
    AlertStatus,
    Client,
)
from src.db.models.document import DocumentStatus, EntityDocument, EntityType
from src.db.models.driver import Driver, DriverStatus
from src.services.compliance_service import (
    _check_cdl_expiry,
    _check_medical_cert,
    _upsert_alert,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def sqlmodel_db(engine: AsyncEngine):
    """
    Provides a transactional SQLModel AsyncSession (which exposes .exec())
    for tests that call service functions directly.
    Uses rollback-on-teardown for test isolation.
    """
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
    category: AlertCategory = AlertCategory.cdl,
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
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name=first_name,
        last_name=last_name,
        status=status,
        license_expiry=license_expiry,
    )
    await driver.save(db)
    return driver


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestUpsertAlert:
    """Tests for the _upsert_alert deduplication logic."""

    async def test_upsert_alert_dismissed_not_recreated(
        self, sqlmodel_db: AsyncSession
    ):
        """
        Calling _upsert_alert on a dismissed alert must leave it untouched —
        the user's dismissal must be respected.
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
        original_id = existing.id

        alert, is_new = await _upsert_alert(
            db,
            client_id=carrier.id,
            category=AlertCategory.cdl,
            entity_type="driver",
            entity_id=99,
            entity_name="Test Entity",
            severity=AlertSeverity.critical,
            title="New Title",
            message="New message",
        )
        await db.flush()

        assert is_new is False
        assert alert.id == original_id
        assert alert.status == AlertStatus.dismissed
        assert alert.title == "Original Title"
        assert alert.message == "Original message"

    async def test_upsert_alert_resolved_reactivated(self, sqlmodel_db: AsyncSession):
        """
        Calling _upsert_alert on a resolved alert must re-activate it and
        update the severity, title, and message. resolved_at and resolved_by
        must be cleared.
        """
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

        assert existing.resolved_at is not None
        assert existing.resolved_by == "user:1"

        alert, is_new = await _upsert_alert(
            db,
            client_id=carrier.id,
            category=AlertCategory.cdl,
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
        assert alert.message == "Updated message"

    async def test_upsert_alert_active_updated(self, sqlmodel_db: AsyncSession):
        """
        Calling _upsert_alert on an existing active alert must update its
        fields in place without changing its id or status.
        """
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
            category=AlertCategory.cdl,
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
        assert alert.message == "Changed message"

    async def test_upsert_alert_new_when_no_existing(self, sqlmodel_db: AsyncSession):
        """
        When no alert exists for the given dedup key, _upsert_alert must
        create a new one and return is_new=True.
        """
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880004")

        alert, is_new = await _upsert_alert(
            db,
            client_id=carrier.id,
            category=AlertCategory.cdl,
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
        assert alert.client_id == carrier.id


class TestCheckCdlExpiry:
    """Tests for the _check_cdl_expiry compliance check."""

    async def test_check_cdl_expiry_skips_inactive_driver(
        self, sqlmodel_db: AsyncSession
    ):
        """
        An inactive driver must be completely skipped — no alert is created
        even if the CDL is expiring imminently.
        """
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880005")

        soon = datetime.now(UTC) + timedelta(days=15)
        driver = await _make_driver(
            db,
            carrier.id,
            status=DriverStatus.inactive,
            license_expiry=soon,
        )

        new_count, updated_count = await _check_cdl_expiry(db, carrier.id, driver)
        await db.flush()

        assert new_count == 0
        assert updated_count == 0

        # Confirm no alert was persisted
        result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.category == AlertCategory.cdl,
            )
        )
        alerts = result.all()
        assert len(alerts) == 0


class TestCheckMedicalCert:
    """Tests for the _check_medical_cert compliance check."""

    async def test_medical_cert_expired_doc_treated_as_missing(
        self, sqlmodel_db: AsyncSession
    ):
        """
        A Medical Card document whose expiry_date is in the past must be
        transitioned to expired status, and the resulting alert must be
        "Missing Medical Certificate" (not an "Expiring in N Days" title).
        """
        db = sqlmodel_db
        carrier = await _make_carrier(db, "8880006")
        driver = await _make_driver(db, carrier.id, status=DriverStatus.active)

        past_expiry = datetime.now(UTC) - timedelta(days=5)
        doc = EntityDocument(
            client_id=carrier.id,
            entity_type=EntityType.driver,
            entity_id=driver.id,
            document_type="Medical Card",
            status=DocumentStatus.valid,
            expiry_date=past_expiry,
        )
        await doc.save(db)

        new_count, updated_count = await _check_medical_cert(db, carrier.id, driver)
        await db.flush()

        # The document must have been marked expired
        await db.refresh(doc)
        assert doc.status == DocumentStatus.expired

        # The generated alert must represent a missing cert, not "expiring soon"
        result = await db.exec(
            select(Alert).where(
                Alert.client_id == carrier.id,
                Alert.category == AlertCategory.medical,
                Alert.entity_id == driver.id,
            )
        )
        alert = result.one_or_none()
        assert alert is not None
        assert alert.title == "Missing Medical Certificate"
        assert new_count + updated_count == 1
