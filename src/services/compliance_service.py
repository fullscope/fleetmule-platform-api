"""
Compliance Alerts Engine — scans driver and client data for expiring
documents, missing compliance items, and regulatory deadlines.
"""

from datetime import UTC, datetime

import structlog
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import func, select

from src.db.models.client import (
    Alert,
    AlertCategory,
    AlertSeverity,
    AlertStatus,
    AuthorityStatus,
    Client,
)
from src.db.models.document import DocumentStatus, EntityDocument, EntityType
from src.db.models.driver import Driver, DriverStatus

logger = structlog.get_logger()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _upsert_alert(
    db: AsyncSession,
    *,
    client_id: int,
    category: AlertCategory,
    entity_type: str | None,
    entity_id: int | None,
    entity_name: str | None,
    severity: AlertSeverity,
    title: str,
    message: str,
    due_date: datetime | None = None,
    metadata_: dict | None = None,
) -> tuple[Alert, bool]:
    """
    Create or update an alert. Returns (alert, is_new).
    De-duplicates on (client_id, category, entity_type, entity_id).
    """
    stmt = select(Alert).where(
        Alert.client_id == client_id,
        Alert.category == category,
        Alert.status == AlertStatus.active,
    )
    if entity_type is not None:
        stmt = stmt.where(Alert.entity_type == entity_type)
    if entity_id is not None:
        stmt = stmt.where(Alert.entity_id == entity_id)

    result = await db.execute(stmt)
    existing = result.scalar_one_or_none()

    if existing:
        existing.severity = severity
        existing.title = title
        existing.message = message
        existing.due_date = due_date
        existing.entity_name = entity_name
        if metadata_:
            existing.metadata_ = metadata_
        db.add(existing)
        return existing, False

    alert = Alert(
        client_id=client_id,
        category=category,
        severity=severity,
        title=title,
        message=message,
        entity_type=entity_type,
        entity_id=entity_id,
        entity_name=entity_name,
        due_date=due_date,
        metadata_=metadata_,
    )
    db.add(alert)
    return alert, True


def _driver_display_name(driver: Driver) -> str:
    parts = [driver.first_name, driver.last_name]
    return " ".join(p for p in parts if p)


def _tally(is_new: bool, new: int, updated: int) -> tuple[int, int]:
    """Convenience: bump the right counter."""
    return (new + 1, updated) if is_new else (new, updated + 1)


def _ensure_utc(dt: datetime) -> datetime:
    """Attach UTC tzinfo to naive datetimes; pass-through aware ones."""
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


# ---------------------------------------------------------------------------
# Per-driver checks
# ---------------------------------------------------------------------------


async def _check_cdl_expiry(
    db: AsyncSession, client_id: int, driver: Driver
) -> tuple[int, int]:
    """Check CDL expiration. Returns (new_count, updated_count)."""
    new, updated = 0, 0
    name = _driver_display_name(driver)

    if driver.license_expiry is None:
        # Missing CDL on active driver → critical
        if driver.status == DriverStatus.active:
            _, is_new = await _upsert_alert(
                db,
                client_id=client_id,
                category=AlertCategory.cdl,
                entity_type="driver",
                entity_id=driver.id,
                entity_name=name,
                severity=AlertSeverity.critical,
                title="Missing CDL on Active Driver",
                message=f"{name} is an active driver with no CDL expiration date on file.",
                metadata_={"driver_id": driver.id, "check": "missing_cdl"},
            )
            new, updated = _tally(is_new, new, updated)
        return new, updated

    now = datetime.now(UTC)
    days_until = (_ensure_utc(driver.license_expiry) - now).days

    if days_until < 30:
        severity = AlertSeverity.critical
        title = f"CDL Expiring in {max(days_until, 0)} Days"
    elif days_until < 90:
        severity = AlertSeverity.warning
        title = f"CDL Expiring in {days_until} Days"
    else:
        return new, updated

    _, is_new = await _upsert_alert(
        db,
        client_id=client_id,
        category=AlertCategory.cdl,
        entity_type="driver",
        entity_id=driver.id,
        entity_name=name,
        severity=severity,
        title=title,
        message=(
            f"{name}'s CDL (#{driver.license_number or 'N/A'}) expires on "
            f"{driver.license_expiry.strftime('%Y-%m-%d')}."
        ),
        due_date=driver.license_expiry,
        metadata_={"driver_id": driver.id, "days_until_expiry": days_until},
    )
    new, updated = _tally(is_new, new, updated)
    return new, updated


async def _check_medical_cert(
    db: AsyncSession, client_id: int, driver: Driver
) -> tuple[int, int]:
    """
    Check medical certificate expiration via the EntityDocument table.
    warning < 90 days, critical < 30 days; missing on active = warning.
    """
    new, updated = 0, 0
    name = _driver_display_name(driver)

    if driver.status != DriverStatus.active:
        return new, updated

    # Query the newest valid/pending Medical Card document for this driver
    stmt = (
        select(EntityDocument)
        .where(
            EntityDocument.entity_type == EntityType.driver,
            EntityDocument.entity_id == driver.id,
            EntityDocument.document_type == "Medical Card",
            EntityDocument.status.in_([DocumentStatus.valid, DocumentStatus.pending_review]),
        )
        .order_by(EntityDocument.expiry_date.desc())
        .limit(1)
    )
    result = await db.execute(stmt)
    med_doc = result.scalar_one_or_none()

    if med_doc is None or med_doc.expiry_date is None:
        # Missing medical cert on active driver → warning
        _, is_new = await _upsert_alert(
            db,
            client_id=client_id,
            category=AlertCategory.medical,
            entity_type="driver",
            entity_id=driver.id,
            entity_name=name,
            severity=AlertSeverity.warning,
            title="Missing Medical Certificate",
            message=f"{name} is an active driver with no medical certificate on file.",
            metadata_={"driver_id": driver.id, "check": "missing_medical_cert"},
        )
        new, updated = _tally(is_new, new, updated)
        return new, updated

    now = datetime.now(UTC)
    days_until = (_ensure_utc(med_doc.expiry_date) - now).days

    if days_until < 30:
        severity = AlertSeverity.critical
        title = f"Medical Certificate Expiring in {max(days_until, 0)} Days"
    elif days_until < 90:
        severity = AlertSeverity.warning
        title = f"Medical Certificate Expiring in {days_until} Days"
    else:
        return new, updated

    _, is_new = await _upsert_alert(
        db,
        client_id=client_id,
        category=AlertCategory.medical,
        entity_type="driver",
        entity_id=driver.id,
        entity_name=name,
        severity=severity,
        title=title,
        message=(
            f"{name}'s medical certificate expires on "
            f"{med_doc.expiry_date.strftime('%Y-%m-%d')}."
        ),
        due_date=med_doc.expiry_date,
        metadata_={"driver_id": driver.id, "days_until_expiry": days_until},
    )
    new, updated = _tally(is_new, new, updated)
    return new, updated


async def _check_drug_test(
    db: AsyncSession, client_id: int, driver: Driver
) -> tuple[int, int]:
    """
    Check if drug test is overdue (> 2 years since last test).
    Uses the EntityDocument table for "Drug Test Result" docs.
    Falls back to driver.drug_test_status if no document exists.
    """
    new, updated = 0, 0
    name = _driver_display_name(driver)

    if driver.status != DriverStatus.active:
        return new, updated

    # Query the most recent Drug Test Result document for this driver
    stmt = (
        select(EntityDocument)
        .where(
            EntityDocument.entity_type == EntityType.driver,
            EntityDocument.entity_id == driver.id,
            EntityDocument.document_type == "Drug Test Result",
            EntityDocument.status.in_([DocumentStatus.valid, DocumentStatus.pending_review]),
        )
        .order_by(EntityDocument.issue_date.desc())
        .limit(1)
    )
    result = await db.execute(stmt)
    drug_doc = result.scalar_one_or_none()

    now = datetime.now(UTC)

    if drug_doc is not None and drug_doc.issue_date is not None:
        days_since = (now - _ensure_utc(drug_doc.issue_date)).days
        if days_since > 730:  # > 2 years
            _, is_new = await _upsert_alert(
                db,
                client_id=client_id,
                category=AlertCategory.drug_test,
                entity_type="driver",
                entity_id=driver.id,
                entity_name=name,
                severity=AlertSeverity.warning,
                title="Drug Test Overdue",
                message=(
                    f"{name}'s last drug test was {days_since} days ago "
                    f"(on {drug_doc.issue_date.strftime('%Y-%m-%d')}). "
                    f"Exceeds the 2-year threshold."
                ),
                metadata_={
                    "driver_id": driver.id,
                    "days_since_last_test": days_since,
                    "last_test_date": drug_doc.issue_date.strftime("%Y-%m-%d"),
                },
            )
            new, updated = _tally(is_new, new, updated)
        return new, updated

    # No drug test document found — fall back to status field
    if driver.drug_test_status is None or driver.drug_test_status.value != "passed":
        _, is_new = await _upsert_alert(
            db,
            client_id=client_id,
            category=AlertCategory.drug_test,
            entity_type="driver",
            entity_id=driver.id,
            entity_name=name,
            severity=AlertSeverity.warning,
            title="Drug Test Overdue",
            message=f"{name} does not have a completed drug test on record.",
            metadata_={"driver_id": driver.id, "check": "no_drug_test_record"},
        )
        new, updated = _tally(is_new, new, updated)

    return new, updated


# ---------------------------------------------------------------------------
# Client-level checks
# ---------------------------------------------------------------------------


async def _check_client_insurance(
    db: AsyncSession, client: Client
) -> tuple[int, int]:
    """
    Check insurance expiry via EntityDocument (document_type = "Insurance Certificate")
    scoped to the client (entity_type = carrier or vehicle-level insurance).
    < 60 days = critical.
    """
    new, updated = 0, 0

    # Look for the latest insurance document for this client's vehicles
    stmt = (
        select(EntityDocument)
        .where(
            EntityDocument.client_id == client.id,
            EntityDocument.document_type == "Insurance Certificate",
            EntityDocument.status.in_([DocumentStatus.valid, DocumentStatus.pending_review]),
        )
        .order_by(EntityDocument.expiry_date.asc())
        .limit(1)
    )
    result = await db.execute(stmt)
    ins_doc = result.scalar_one_or_none()

    if ins_doc is None or ins_doc.expiry_date is None:
        return new, updated

    now = datetime.now(UTC)
    days_until = (_ensure_utc(ins_doc.expiry_date) - now).days

    if days_until < 60:
        _, is_new = await _upsert_alert(
            db,
            client_id=client.id,
            category=AlertCategory.insurance,
            entity_type="client",
            entity_id=client.id,
            entity_name=client.name,
            severity=AlertSeverity.critical,
            title=f"Insurance Expiring in {max(days_until, 0)} Days",
            message=(
                f"{client.name}'s insurance certificate expires on "
                f"{ins_doc.expiry_date.strftime('%Y-%m-%d')}."
            ),
            due_date=ins_doc.expiry_date,
            metadata_={"client_id": client.id, "days_until_expiry": days_until},
        )
        new, updated = _tally(is_new, new, updated)

    return new, updated


async def _check_mcs150(
    db: AsyncSession, client: Client
) -> tuple[int, int]:
    """
    Check MCS-150 biennial update deadline.
    Uses EntityDocument with document_type "MCS-150" if available.
    < 60 days = warning.
    """
    new, updated = 0, 0

    stmt = (
        select(EntityDocument)
        .where(
            EntityDocument.client_id == client.id,
            EntityDocument.document_type.in_(["MCS-150", "MCS150"]),
            EntityDocument.status.in_([DocumentStatus.valid, DocumentStatus.pending_review]),
        )
        .order_by(EntityDocument.expiry_date.desc())
        .limit(1)
    )
    result = await db.execute(stmt)
    mcs_doc = result.scalar_one_or_none()

    if mcs_doc is None or mcs_doc.expiry_date is None:
        return new, updated

    now = datetime.now(UTC)
    days_until = (_ensure_utc(mcs_doc.expiry_date) - now).days

    if days_until < 60:
        _, is_new = await _upsert_alert(
            db,
            client_id=client.id,
            category=AlertCategory.mcs150,
            entity_type="client",
            entity_id=client.id,
            entity_name=client.name,
            severity=AlertSeverity.warning,
            title=f"MCS-150 Biennial Update Due in {max(days_until, 0)} Days",
            message=(
                f"{client.name}'s MCS-150 biennial update is due on "
                f"{mcs_doc.expiry_date.strftime('%Y-%m-%d')}."
            ),
            due_date=mcs_doc.expiry_date,
            metadata_={"client_id": client.id, "days_until_expiry": days_until},
        )
        new, updated = _tally(is_new, new, updated)

    return new, updated


async def _check_ucr(
    db: AsyncSession, client: Client
) -> tuple[int, int]:
    """
    Check UCR (Unified Carrier Registration) annual registration expiry.
    < 60 days = warning.
    """
    new, updated = 0, 0

    stmt = (
        select(EntityDocument)
        .where(
            EntityDocument.client_id == client.id,
            EntityDocument.document_type.in_(["UCR", "UCR Registration"]),
            EntityDocument.status.in_([DocumentStatus.valid, DocumentStatus.pending_review]),
        )
        .order_by(EntityDocument.expiry_date.desc())
        .limit(1)
    )
    result = await db.execute(stmt)
    ucr_doc = result.scalar_one_or_none()

    if ucr_doc is None or ucr_doc.expiry_date is None:
        return new, updated

    now = datetime.now(UTC)
    days_until = (_ensure_utc(ucr_doc.expiry_date) - now).days

    if days_until < 60:
        _, is_new = await _upsert_alert(
            db,
            client_id=client.id,
            category=AlertCategory.ucr,
            entity_type="client",
            entity_id=client.id,
            entity_name=client.name,
            severity=AlertSeverity.warning,
            title=f"UCR Registration Expiring in {max(days_until, 0)} Days",
            message=(
                f"{client.name}'s UCR registration expires on "
                f"{ucr_doc.expiry_date.strftime('%Y-%m-%d')}."
            ),
            due_date=ucr_doc.expiry_date,
            metadata_={"client_id": client.id, "days_until_expiry": days_until},
        )
        new, updated = _tally(is_new, new, updated)

    return new, updated


async def _check_boc3(
    db: AsyncSession, client: Client
) -> tuple[int, int]:
    """
    Check BOC-3 (Designation of Process Agent) filing expiry.
    < 60 days = warning.
    """
    new, updated = 0, 0

    stmt = (
        select(EntityDocument)
        .where(
            EntityDocument.client_id == client.id,
            EntityDocument.document_type.in_(["BOC-3", "BOC3", "Process Agent"]),
            EntityDocument.status.in_([DocumentStatus.valid, DocumentStatus.pending_review]),
        )
        .order_by(EntityDocument.expiry_date.desc())
        .limit(1)
    )
    result = await db.execute(stmt)
    boc_doc = result.scalar_one_or_none()

    if boc_doc is None or boc_doc.expiry_date is None:
        return new, updated

    now = datetime.now(UTC)
    days_until = (_ensure_utc(boc_doc.expiry_date) - now).days

    if days_until < 60:
        _, is_new = await _upsert_alert(
            db,
            client_id=client.id,
            category=AlertCategory.boc3,
            entity_type="client",
            entity_id=client.id,
            entity_name=client.name,
            severity=AlertSeverity.warning,
            title=f"BOC-3 Filing Expiring in {max(days_until, 0)} Days",
            message=(
                f"{client.name}'s BOC-3 process agent designation expires on "
                f"{boc_doc.expiry_date.strftime('%Y-%m-%d')}."
            ),
            due_date=boc_doc.expiry_date,
            metadata_={"client_id": client.id, "days_until_expiry": days_until},
        )
        new, updated = _tally(is_new, new, updated)

    return new, updated


async def _check_authority_status(
    db: AsyncSession, client: Client
) -> tuple[int, int]:
    """
    General category: flag clients whose authority_status is not active.
    """
    new, updated = 0, 0

    if client.authority_status != AuthorityStatus.active:
        _, is_new = await _upsert_alert(
            db,
            client_id=client.id,
            category=AlertCategory.general,
            entity_type="client",
            entity_id=client.id,
            entity_name=client.name,
            severity=AlertSeverity.warning,
            title="Operating Authority Not Active",
            message=(
                f"{client.name}'s operating authority status is "
                f"'{client.authority_status.value}'. Verify with FMCSA."
            ),
            metadata_={
                "client_id": client.id,
                "authority_status": client.authority_status.value,
            },
        )
        new, updated = _tally(is_new, new, updated)

    return new, updated


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


async def generate_client_alerts(
    client_id: int, db: AsyncSession
) -> dict[str, int]:
    """
    Scans driver and client data for a given client and auto-generates
    compliance alerts. Returns counts: {generated, updated, total_active}.
    """
    client = await Client.find(db, client_id)
    if client is None:
        logger.warning("compliance_scan_client_not_found", client_id=client_id)
        return {"generated": 0, "updated": 0, "total_active": 0}

    total_new = 0
    total_updated = 0

    # Fetch all non-archived drivers for this client
    stmt = (
        select(Driver)
        .where(Driver.client_id == client_id)
        .where(Driver.archived_at.is_(None))
    )
    result = await db.execute(stmt)
    drivers = result.scalars().all()

    for driver in drivers:
        # CDL expiry / missing CDL
        n, u = await _check_cdl_expiry(db, client_id, driver)
        total_new += n
        total_updated += u

        # Medical certificate expiry / missing
        n, u = await _check_medical_cert(db, client_id, driver)
        total_new += n
        total_updated += u

        # Drug test overdue (> 2 years since last test)
        n, u = await _check_drug_test(db, client_id, driver)
        total_new += n
        total_updated += u

    # Client-level checks
    n, u = await _check_client_insurance(db, client)
    total_new += n
    total_updated += u

    n, u = await _check_mcs150(db, client)
    total_new += n
    total_updated += u

    n, u = await _check_ucr(db, client)
    total_new += n
    total_updated += u

    n, u = await _check_boc3(db, client)
    total_new += n
    total_updated += u

    n, u = await _check_authority_status(db, client)
    total_new += n
    total_updated += u

    await db.commit()

    # Count active alerts
    count_result = await db.execute(
        select(func.count())
        .select_from(Alert)
        .where(Alert.client_id == client_id, Alert.status == AlertStatus.active)
    )
    total_active = count_result.scalar_one()

    logger.info(
        "compliance_scan_complete",
        client_id=client_id,
        generated=total_new,
        updated=total_updated,
        total_active=total_active,
    )

    return {
        "generated": total_new,
        "updated": total_updated,
        "total_active": total_active,
    }


async def generate_all_client_alerts(db: AsyncSession) -> None:
    """
    Scans all clients and generates compliance alerts.
    Called on application startup as a background task.
    """
    result = await db.execute(select(Client.id))
    client_ids = [row[0] for row in result.all()]

    logger.info("compliance_startup_scan_begin", client_count=len(client_ids))

    for client_id in client_ids:
        try:
            await generate_client_alerts(client_id, db)
        except Exception:
            logger.error(
                "compliance_startup_scan_client_failed",
                client_id=client_id,
                exc_info=True,
            )

    logger.info("compliance_startup_scan_complete", client_count=len(client_ids))
