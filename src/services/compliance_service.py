"""
Compliance Alerts Engine — scans driver and client data for expiring
documents, missing compliance items, and regulatory deadlines.
"""

import asyncio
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

_scan_locks: dict[int, asyncio.Lock] = {}


def _get_scan_lock(client_id: int) -> asyncio.Lock:
    """Return a per-client asyncio lock for compliance scans."""
    if client_id not in _scan_locks:
        _scan_locks[client_id] = asyncio.Lock()
    return _scan_locks[client_id]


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
    )
    if entity_type is not None:
        stmt = stmt.where(Alert.entity_type == entity_type)
    if entity_id is not None:
        stmt = stmt.where(Alert.entity_id == entity_id)

    stmt = stmt.order_by(Alert.created_at.desc()).limit(1)

    result = await db.exec(stmt)
    existing = result.one_or_none()

    if existing:
        # Respect user's dismissal — do not re-create
        if existing.status == AlertStatus.dismissed:
            return existing, False

        # Re-activate resolved alerts if condition recurred
        if existing.status == AlertStatus.resolved:
            existing.status = AlertStatus.active
            existing.resolved_at = None
            existing.resolved_by = None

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


async def _expire_document_if_due(db: AsyncSession, doc: EntityDocument) -> None:
    """Mark document as expired if its expiry_date has passed."""
    if doc.expiry_date is None:
        return
    now = datetime.now(UTC)
    if _ensure_utc(doc.expiry_date) < now and doc.status != DocumentStatus.expired:
        doc.status = DocumentStatus.expired
        db.add(doc)


# ---------------------------------------------------------------------------
# Per-driver checks
# ---------------------------------------------------------------------------


async def _check_cdl_expiry(
    db: AsyncSession, client_id: int, driver: Driver
) -> tuple[int, int]:
    """Check CDL expiration. Returns (new_count, updated_count)."""
    new, updated = 0, 0
    name = _driver_display_name(driver)

    if driver.status != DriverStatus.active:
        return new, updated

    if driver.license_expiry is None:
        # Missing CDL on active driver → critical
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
            EntityDocument.status.in_(
                [DocumentStatus.valid, DocumentStatus.pending_review]
            ),
        )
        .order_by(EntityDocument.expiry_date.desc())
        .limit(1)
    )
    result = await db.exec(stmt)
    med_doc = result.one_or_none()

    if med_doc is not None:
        await _expire_document_if_due(db, med_doc)
        if med_doc.status == DocumentStatus.expired:
            med_doc = None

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
            EntityDocument.status.in_(
                [DocumentStatus.valid, DocumentStatus.pending_review]
            ),
        )
        .order_by(EntityDocument.issue_date.desc())
        .limit(1)
    )
    result = await db.exec(stmt)
    drug_doc = result.one_or_none()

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


async def _check_client_insurance(db: AsyncSession, client: Client) -> tuple[int, int]:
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
            EntityDocument.status.in_(
                [DocumentStatus.valid, DocumentStatus.pending_review]
            ),
        )
        .order_by(EntityDocument.expiry_date.asc())
        .limit(1)
    )
    result = await db.exec(stmt)
    ins_doc = result.one_or_none()

    if ins_doc is not None:
        await _expire_document_if_due(db, ins_doc)
        if ins_doc.status == DocumentStatus.expired:
            ins_doc = None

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


async def _check_mcs150(db: AsyncSession, client: Client) -> tuple[int, int]:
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
            EntityDocument.status.in_(
                [DocumentStatus.valid, DocumentStatus.pending_review]
            ),
        )
        .order_by(EntityDocument.expiry_date.desc())
        .limit(1)
    )
    result = await db.exec(stmt)
    mcs_doc = result.one_or_none()

    if mcs_doc is not None:
        await _expire_document_if_due(db, mcs_doc)
        if mcs_doc.status == DocumentStatus.expired:
            mcs_doc = None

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


async def _check_ucr(db: AsyncSession, client: Client) -> tuple[int, int]:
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
            EntityDocument.status.in_(
                [DocumentStatus.valid, DocumentStatus.pending_review]
            ),
        )
        .order_by(EntityDocument.expiry_date.desc())
        .limit(1)
    )
    result = await db.exec(stmt)
    ucr_doc = result.one_or_none()

    if ucr_doc is not None:
        await _expire_document_if_due(db, ucr_doc)
        if ucr_doc.status == DocumentStatus.expired:
            ucr_doc = None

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


async def _check_boc3(db: AsyncSession, client: Client) -> tuple[int, int]:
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
            EntityDocument.status.in_(
                [DocumentStatus.valid, DocumentStatus.pending_review]
            ),
        )
        .order_by(EntityDocument.expiry_date.desc())
        .limit(1)
    )
    result = await db.exec(stmt)
    boc_doc = result.one_or_none()

    if boc_doc is not None:
        await _expire_document_if_due(db, boc_doc)
        if boc_doc.status == DocumentStatus.expired:
            boc_doc = None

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


async def _check_authority_status(db: AsyncSession, client: Client) -> tuple[int, int]:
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
# Auto-resolution helpers
# ---------------------------------------------------------------------------


async def _should_auto_resolve(
    db: AsyncSession,
    alert: Alert,
    client: Client,
    driver_map: dict[int, Driver],
) -> bool:
    """
    Returns True if the alert's underlying condition is no longer true and
    the alert should be auto-resolved.
    """
    now = datetime.now(UTC)

    # ------------------------------------------------------------------ #
    # Driver-scoped categories                                            #
    # ------------------------------------------------------------------ #
    if alert.category in (
        AlertCategory.cdl,
        AlertCategory.medical,
        AlertCategory.drug_test,
    ):
        if alert.entity_id is None:
            return False

        driver = driver_map.get(alert.entity_id)
        # Driver archived, deleted, or no longer in the active query → resolve
        if driver is None:
            return True
        # Driver is no longer active → resolve (checks are only for active drivers)
        if driver.status != DriverStatus.active:
            return True

        if alert.category == AlertCategory.cdl:
            # "Missing CDL" alert: driver now has license_expiry → resolve
            if driver.license_expiry is None:
                return False
            days_until = (_ensure_utc(driver.license_expiry) - now).days
            return days_until > 90

        if alert.category == AlertCategory.medical:
            stmt = (
                select(EntityDocument)
                .where(
                    EntityDocument.entity_type == EntityType.driver,
                    EntityDocument.entity_id == driver.id,
                    EntityDocument.document_type == "Medical Card",
                    EntityDocument.status.in_(
                        [DocumentStatus.valid, DocumentStatus.pending_review]
                    ),
                )
                .order_by(EntityDocument.expiry_date.desc())
                .limit(1)
            )
            result = await db.exec(stmt)
            med_doc = result.one_or_none()
            if med_doc is None or med_doc.expiry_date is None:
                return False
            days_until = (_ensure_utc(med_doc.expiry_date) - now).days
            return days_until > 90

        if alert.category == AlertCategory.drug_test:
            stmt = (
                select(EntityDocument)
                .where(
                    EntityDocument.entity_type == EntityType.driver,
                    EntityDocument.entity_id == driver.id,
                    EntityDocument.document_type == "Drug Test Result",
                    EntityDocument.status.in_(
                        [DocumentStatus.valid, DocumentStatus.pending_review]
                    ),
                )
                .order_by(EntityDocument.issue_date.desc())
                .limit(1)
            )
            result = await db.exec(stmt)
            drug_doc = result.one_or_none()
            if drug_doc is not None and drug_doc.issue_date is not None:
                days_since = (now - _ensure_utc(drug_doc.issue_date)).days
                return days_since <= 730
            # No document — fall back to status field
            if (
                driver.drug_test_status is not None
                and driver.drug_test_status.value == "passed"
            ):
                return True
            return False

    # ------------------------------------------------------------------ #
    # Client-level doc categories                                         #
    # ------------------------------------------------------------------ #
    if alert.category == AlertCategory.insurance:
        stmt = (
            select(EntityDocument)
            .where(
                EntityDocument.client_id == client.id,
                EntityDocument.document_type == "Insurance Certificate",
                EntityDocument.status.in_(
                    [DocumentStatus.valid, DocumentStatus.pending_review]
                ),
            )
            .order_by(EntityDocument.expiry_date.asc())
            .limit(1)
        )
        result = await db.exec(stmt)
        ins_doc = result.one_or_none()
        if ins_doc is None or ins_doc.expiry_date is None:
            return False
        days_until = (_ensure_utc(ins_doc.expiry_date) - now).days
        return days_until > 60

    if alert.category == AlertCategory.mcs150:
        stmt = (
            select(EntityDocument)
            .where(
                EntityDocument.client_id == client.id,
                EntityDocument.document_type.in_(["MCS-150", "MCS150"]),
                EntityDocument.status.in_(
                    [DocumentStatus.valid, DocumentStatus.pending_review]
                ),
            )
            .order_by(EntityDocument.expiry_date.desc())
            .limit(1)
        )
        result = await db.exec(stmt)
        mcs_doc = result.one_or_none()
        if mcs_doc is None or mcs_doc.expiry_date is None:
            return False
        days_until = (_ensure_utc(mcs_doc.expiry_date) - now).days
        return days_until > 60

    if alert.category == AlertCategory.ucr:
        stmt = (
            select(EntityDocument)
            .where(
                EntityDocument.client_id == client.id,
                EntityDocument.document_type.in_(["UCR", "UCR Registration"]),
                EntityDocument.status.in_(
                    [DocumentStatus.valid, DocumentStatus.pending_review]
                ),
            )
            .order_by(EntityDocument.expiry_date.desc())
            .limit(1)
        )
        result = await db.exec(stmt)
        ucr_doc = result.one_or_none()
        if ucr_doc is None or ucr_doc.expiry_date is None:
            return False
        days_until = (_ensure_utc(ucr_doc.expiry_date) - now).days
        return days_until > 60

    if alert.category == AlertCategory.boc3:
        stmt = (
            select(EntityDocument)
            .where(
                EntityDocument.client_id == client.id,
                EntityDocument.document_type.in_(["BOC-3", "BOC3", "Process Agent"]),
                EntityDocument.status.in_(
                    [DocumentStatus.valid, DocumentStatus.pending_review]
                ),
            )
            .order_by(EntityDocument.expiry_date.desc())
            .limit(1)
        )
        result = await db.exec(stmt)
        boc_doc = result.one_or_none()
        if boc_doc is None or boc_doc.expiry_date is None:
            return False
        days_until = (_ensure_utc(boc_doc.expiry_date) - now).days
        return days_until > 60

    if alert.category == AlertCategory.general:
        return client.authority_status == AuthorityStatus.active

    return False


async def _auto_resolve_stale_alerts(
    db: AsyncSession,
    client_id: int,
    client: Client,
    drivers: list[Driver],
) -> int:
    """
    Queries all active alerts for the client, calls _should_auto_resolve()
    for each, and resolves any whose underlying condition is no longer true.
    Returns the count of alerts resolved.
    """
    driver_map: dict[int, Driver] = {d.id: d for d in drivers if d.id is not None}

    stmt = select(Alert).where(
        Alert.client_id == client_id,
        Alert.status == AlertStatus.active,
    )
    result = await db.exec(stmt)
    active_alerts = result.all()

    resolved_count = 0
    for alert in active_alerts:
        if await _should_auto_resolve(db, alert, client, driver_map):
            alert.status = AlertStatus.resolved
            alert.resolved_at = datetime.now(UTC)
            alert.resolved_by = "system:compliance_scan"
            db.add(alert)
            resolved_count += 1

    return resolved_count


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


async def generate_client_alerts(client_id: int, db: AsyncSession) -> dict[str, int]:
    """
    Scans driver and client data for a given client and auto-generates
    compliance alerts. Returns counts: {generated, updated, total_active, auto_resolved}.
    """
    lock = _get_scan_lock(client_id)
    if lock.locked():
        logger.info("compliance_scan_skipped_concurrent", client_id=client_id)
        return {"generated": 0, "updated": 0, "total_active": 0, "auto_resolved": 0}

    async with lock:
        return await _generate_client_alerts_impl(client_id, db)


async def _generate_client_alerts_impl(
    client_id: int, db: AsyncSession
) -> dict[str, int]:
    client = await Client.find(db, client_id)
    if client is None:
        logger.warning("compliance_scan_client_not_found", client_id=client_id)
        return {"generated": 0, "updated": 0, "total_active": 0, "auto_resolved": 0}

    total_new = 0
    total_updated = 0

    # Fetch all non-archived drivers for this client
    stmt = (
        select(Driver)
        .where(Driver.client_id == client_id)
        .where(Driver.archived_at.is_(None))
    )
    result = await db.exec(stmt)
    drivers = result.all()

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

    # Auto-resolve stale alerts whose underlying conditions are no longer true
    resolved_count = await _auto_resolve_stale_alerts(
        db, client_id, client, list(drivers)
    )

    await db.commit()

    # Count active alerts
    count_result = await db.exec(
        select(func.count())
        .select_from(Alert)
        .where(Alert.client_id == client_id, Alert.status == AlertStatus.active)
    )
    total_active = count_result.one()

    logger.info(
        "compliance_scan_complete",
        client_id=client_id,
        generated=total_new,
        updated=total_updated,
        total_active=total_active,
        auto_resolved=resolved_count,
    )

    return {
        "generated": total_new,
        "updated": total_updated,
        "total_active": total_active,
        "auto_resolved": resolved_count,
    }


async def generate_all_client_alerts(db: AsyncSession) -> None:
    """
    Scans all clients and generates compliance alerts.
    Called on application startup as a background task.
    """
    result = await db.exec(select(Client.id))
    client_ids = list(result.all())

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
