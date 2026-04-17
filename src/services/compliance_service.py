"""
Compliance Alerts Engine — scans drivers, vehicles, and carrier documents
for upcoming/past expirations, plus driver CDL expiry from the model field.
"""

import asyncio
from datetime import UTC, datetime

import structlog
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import func, select

from src.constants.required_documents import DEFAULT_REQUIRED_DOCUMENTS
from src.db.models.client import (
    CDL_CATEGORY,
    DOC_CATEGORY_PREFIX,
    Alert,
    AlertSeverity,
    AlertStatus,
    Client,
    doc_category,
)
from src.db.models.document import DocumentStatus, EntityDocument
from src.db.models.driver import Driver, DriverStatus, Vehicle, VehicleStatus

logger = structlog.get_logger()

_scan_locks: dict[int, asyncio.Lock] = {}


def _get_scan_lock(client_id: int) -> asyncio.Lock:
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
    category: str,
    entity_type: str | None,
    entity_id: int | None,
    entity_name: str | None,
    severity: AlertSeverity,
    title: str,
    message: str,
    due_date: datetime | None = None,
    metadata_: dict | None = None,
) -> tuple[Alert, bool]:
    """Create or update an alert. Returns (alert, is_new).
    De-duplicates on (client_id, category, entity_type, entity_id).
    """
    stmt = select(Alert).where(
        Alert.client_id == client_id,
        Alert.category == category,
    )
    if entity_type is not None:
        stmt = stmt.where(Alert.entity_type == entity_type)
    # Always scope by entity_id — this avoids accidentally matching orphan
    # rows (entity_id IS NULL) when looking up alerts for a real entity.
    if entity_id is not None:
        stmt = stmt.where(Alert.entity_id == entity_id)
    else:
        stmt = stmt.where(Alert.entity_id.is_(None))
    stmt = stmt.order_by(Alert.created_at.desc()).limit(1)

    result = await db.exec(stmt)
    existing = result.one_or_none()

    if existing:
        # Reactivate dismissed/resolved alerts when the condition recurs so
        # we always upsert into the same row instead of creating duplicates.
        if existing.status in (AlertStatus.dismissed, AlertStatus.resolved):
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
    return (new + 1, updated) if is_new else (new, updated + 1)


def _ensure_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


async def _expire_document_if_due(db: AsyncSession, doc: EntityDocument) -> None:
    """Mark document as expired if its expiry_date has passed."""
    if doc.expiry_date is None:
        return
    now = datetime.now(UTC)
    if _ensure_utc(doc.expiry_date) < now and doc.status != DocumentStatus.expired:
        doc.status = DocumentStatus.expired
        db.add(doc)


def _get_required_doc_types(client: Client, entity_type: str) -> list[str]:
    """Return required document types, respecting client-level overrides."""
    if client.settings and "required_documents" in client.settings:
        custom = client.settings["required_documents"]
        if entity_type in custom and custom[entity_type] is not None:
            return list(custom[entity_type])
    return list(DEFAULT_REQUIRED_DOCUMENTS.get(entity_type, []))


def _normalize_doc_type(s: str) -> str:
    """Canonical form for document type comparison.
    Lowercase, strip leading/trailing whitespace, collapse runs of whitespace.
    """
    return " ".join(s.lower().split())


# ---------------------------------------------------------------------------
# CDL check (driver model field)
# ---------------------------------------------------------------------------


async def _check_cdl_expiry(
    db: AsyncSession, client_id: int, driver: Driver
) -> tuple[int, int]:
    """Check CDL expiration from driver.license_expiry. Returns (new, updated)."""
    new, updated = 0, 0

    if driver.status != DriverStatus.active:
        return new, updated

    if driver.license_expiry is None:
        return new, updated

    now = datetime.now(UTC)
    days = (_ensure_utc(driver.license_expiry) - now).days
    name = _driver_display_name(driver)

    if days >= 90:
        return new, updated

    if days < 0:
        severity = AlertSeverity.critical
        title = f"CDL Expired {abs(days)} Days Ago"
    elif days < 30:
        severity = AlertSeverity.critical
        title = f"CDL Expiring in {days} Days"
    else:
        severity = AlertSeverity.warning
        title = f"CDL Expiring in {days} Days"

    _, is_new = await _upsert_alert(
        db,
        client_id=client_id,
        category=CDL_CATEGORY,
        entity_type="driver",
        entity_id=driver.id,
        entity_name=name,
        severity=severity,
        title=title,
        message=(
            f"{name}'s CDL (#{driver.license_number or 'N/A'}) "
            f"{'expired' if days < 0 else 'expires'} on "
            f"{driver.license_expiry.strftime('%Y-%m-%d')}."
        ),
        due_date=driver.license_expiry,
        metadata_={"driver_id": driver.id, "days_until_expiry": days},
    )
    return _tally(is_new, new, updated)


# ---------------------------------------------------------------------------
# Generic document expiry check
# ---------------------------------------------------------------------------


async def _check_document_expiry(
    db: AsyncSession,
    client_id: int,
    entity_type: str,
    entity_id: int,
    entity_name: str,
    document_type: str,
) -> tuple[int, int]:
    """Check a single required document for presence and expiry.
    - If no non-rejected document exists -> fires a 'Missing {doc_type}' warning.
    - If a document exists but has no expiry_date -> no alert.
    - If a document exists with expiry_date within 90 days -> fires an expiry alert.
    Returns (new_count, updated_count).
    """
    new, updated = 0, 0
    category = doc_category(document_type)

    now_for_query = datetime.now(UTC)
    stmt = (
        select(EntityDocument)
        .where(
            EntityDocument.client_id == client_id,
            EntityDocument.entity_type == entity_type,
            EntityDocument.entity_id == entity_id,
            func.lower(func.trim(EntityDocument.document_type))
            == _normalize_doc_type(document_type),
            EntityDocument.status != DocumentStatus.rejected,
            # Expired documents are treated as absent — they must be renewed.
            # A document with no expiry_date is always considered present.
            (EntityDocument.expiry_date.is_(None))
            | (EntityDocument.expiry_date >= now_for_query),
        )
        .order_by(EntityDocument.expiry_date.desc())
        .limit(1)
    )
    result = await db.exec(stmt)
    doc = result.one_or_none()

    if doc is None:
        # Diagnostic: log near-misses for operators debugging the required-type list
        diag_stmt = (
            select(EntityDocument.document_type)
            .where(
                EntityDocument.client_id == client_id,
                EntityDocument.entity_type == entity_type,
                EntityDocument.entity_id == entity_id,
                EntityDocument.status != DocumentStatus.rejected,
            )
            .distinct()
        )
        diag_result = await db.exec(diag_stmt)
        existing_types = list(diag_result.all())
        if existing_types:
            logger.info(
                "missing_doc_type_mismatch",
                required_type=document_type,
                entity_type=entity_type,
                entity_id=entity_id,
                entity_name=entity_name,
                existing_doc_types=existing_types,
            )

        _, is_new = await _upsert_alert(
            db,
            client_id=client_id,
            category=category,
            entity_type=entity_type,
            entity_id=entity_id,
            entity_name=entity_name,
            severity=AlertSeverity.warning,
            title=f"Missing {document_type}",
            message=f"{entity_name} is missing required document: {document_type}.",
            due_date=None,
            metadata_={
                "check": "missing_document",
                "document_type": document_type,
            },
        )
        return _tally(is_new, new, updated)

    # Mark as expired if past due
    await _expire_document_if_due(db, doc)
    if doc.status == DocumentStatus.expired:
        # Document just transitioned to expired — still alert on it
        pass

    if doc.expiry_date is None:
        return new, updated

    now = datetime.now(UTC)
    days = (_ensure_utc(doc.expiry_date) - now).days

    if days >= 90:
        return new, updated

    if days < 0:
        severity = AlertSeverity.critical
        title = f"{document_type} Expired {abs(days)} Days Ago"
    elif days < 30:
        severity = AlertSeverity.critical
        title = f"{document_type} Expiring in {days} Days"
    else:
        severity = AlertSeverity.warning
        title = f"{document_type} Expiring in {days} Days"

    _, is_new = await _upsert_alert(
        db,
        client_id=client_id,
        category=category,
        entity_type=entity_type,
        entity_id=entity_id,
        entity_name=entity_name,
        severity=severity,
        title=title,
        message=(
            f"{entity_name}'s {document_type} "
            f"{'expired' if days < 0 else 'expires'} on "
            f"{doc.expiry_date.strftime('%Y-%m-%d')}."
        ),
        due_date=doc.expiry_date,
        metadata_={
            "document_id": doc.id,
            "document_type": document_type,
            "days_until_expiry": days,
        },
    )
    return _tally(is_new, new, updated)


# ---------------------------------------------------------------------------
# Auto-resolution
# ---------------------------------------------------------------------------


async def _auto_resolve_stale_alerts(
    db: AsyncSession,
    client_id: int,
    client: Client,
    drivers: list[Driver],
    vehicles: list[Vehicle],
) -> int:
    """Resolve alerts whose underlying condition is no longer true."""
    driver_map = {d.id: d for d in drivers if d.id is not None}
    active_driver_ids = {
        d.id for d in drivers if d.id is not None and d.status == DriverStatus.active
    }
    active_vehicle_ids = {
        v.id for v in vehicles if v.id is not None and v.status == VehicleStatus.active
    }

    stmt = select(Alert).where(
        Alert.client_id == client_id,
        Alert.status == AlertStatus.active,
    )
    active_alerts = (await db.exec(stmt)).all()

    now = datetime.now(UTC)
    resolved_count = 0

    for alert in active_alerts:
        should_resolve = await _should_auto_resolve(
            db,
            alert,
            client,
            driver_map,
            active_driver_ids,
            active_vehicle_ids,
            now,
        )
        if should_resolve:
            alert.status = AlertStatus.resolved
            alert.resolved_at = now
            alert.resolved_by = "system:compliance_scan"
            db.add(alert)
            resolved_count += 1

    return resolved_count


async def _should_auto_resolve(
    db: AsyncSession,
    alert: Alert,
    client: Client,
    driver_map: dict[int, Driver],
    active_driver_ids: set[int],
    active_vehicle_ids: set[int],
    now: datetime,
) -> bool:
    """Return True if the alert's underlying condition is no longer true."""

    # -- CDL alert --
    if alert.category == CDL_CATEGORY:
        if alert.entity_id is None or alert.entity_id not in active_driver_ids:
            return True
        driver = driver_map.get(alert.entity_id)
        if driver is None or driver.license_expiry is None:
            return True
        days = (_ensure_utc(driver.license_expiry) - now).days
        return days >= 90

    # -- Document alert (category starts with "doc:") --
    if alert.category and alert.category.startswith(DOC_CATEGORY_PREFIX):
        doc_type = alert.category[len(DOC_CATEGORY_PREFIX) :]

        # Check entity is still active
        if alert.entity_type == "driver":
            if alert.entity_id is None or alert.entity_id not in active_driver_ids:
                return True
        elif alert.entity_type == "vehicle":
            if alert.entity_id is None or alert.entity_id not in active_vehicle_ids:
                return True
        # carrier alerts: always active (entity_id == client_id)

        # Step 1: check if ANY non-rejected doc exists
        any_doc_stmt = (
            select(EntityDocument)
            .where(
                EntityDocument.client_id == client.id,
                EntityDocument.entity_type == alert.entity_type,
                EntityDocument.entity_id == alert.entity_id,
                func.lower(func.trim(EntityDocument.document_type))
                == _normalize_doc_type(doc_type),
                EntityDocument.status != DocumentStatus.rejected,
            )
            .limit(1)
        )
        any_doc_result = await db.exec(any_doc_stmt)
        if any_doc_result.one_or_none() is None:
            return False  # still missing — keep the missing-doc alert alive

        # Step 2: check latest non-rejected doc with an expiry date
        stmt = (
            select(EntityDocument)
            .where(
                EntityDocument.client_id == client.id,
                EntityDocument.entity_type == alert.entity_type,
                EntityDocument.entity_id == alert.entity_id,
                func.lower(func.trim(EntityDocument.document_type))
                == _normalize_doc_type(doc_type),
                EntityDocument.status != DocumentStatus.rejected,
                EntityDocument.expiry_date.isnot(None),
            )
            .order_by(EntityDocument.expiry_date.desc())
            .limit(1)
        )
        result = await db.exec(stmt)
        doc = result.one_or_none()
        if doc is None:
            return True  # doc exists but no expiry — no concern, resolve
        days = (_ensure_utc(doc.expiry_date) - now).days
        return days >= 90

    # -- Unknown/legacy category: resolve it (cleanup) --
    return True


# ---------------------------------------------------------------------------
# System automation seeding
# ---------------------------------------------------------------------------


async def ensure_compliance_scan_task(db: AsyncSession, client_id: int) -> None:
    """Ensure a system compliance_scan ScheduledTask exists for the client.
    Idempotent — skips if one already exists.
    """
    from src.db.models.scheduled_task import (
        ScheduledTask,
        ScheduledTaskStatus,
        ScheduledTaskType,
    )

    stmt = (
        select(ScheduledTask)
        .where(
            ScheduledTask.client_id == client_id,
            ScheduledTask.task_type == ScheduledTaskType.compliance_scan,
            ScheduledTask.is_system.is_(True),
        )
        .limit(1)
    )
    result = await db.execute(stmt)
    if result.scalars().one_or_none() is not None:
        return

    task = ScheduledTask(
        client_id=client_id,
        name="Daily Compliance Scan",
        description="System: scans CDL and document expirations daily.",
        task_type=ScheduledTaskType.compliance_scan,
        interval_minutes=1440,
        status=ScheduledTaskStatus.active,
        delivery_channels=[],
        next_run_at=datetime.now(UTC),
        created_by=None,
        is_system=True,
    )
    db.add(task)
    await db.commit()


async def ensure_fmcsa_auto_sync_task(db: AsyncSession, client_id: int) -> None:
    """Ensure a system fmcsa_auto_sync ScheduledTask exists for the client.
    Idempotent -- skips if one already exists.
    """
    from src.db.models.scheduled_task import (
        ScheduledTask,
        ScheduledTaskStatus,
        ScheduledTaskType,
    )

    stmt = (
        select(ScheduledTask)
        .where(
            ScheduledTask.client_id == client_id,
            ScheduledTask.task_type == ScheduledTaskType.fmcsa_auto_sync,
            ScheduledTask.is_system.is_(True),
        )
        .limit(1)
    )
    result = await db.execute(stmt)
    if result.scalars().one_or_none() is not None:
        return

    task = ScheduledTask(
        client_id=client_id,
        name="FMCSA Auto-Sync",
        description="System: syncs inspections, violations, crashes, and carrier data from FMCSA daily.",
        task_type=ScheduledTaskType.fmcsa_auto_sync,
        interval_minutes=1440,  # 24 hours
        status=ScheduledTaskStatus.active,
        delivery_channels=[],
        next_run_at=datetime.now(UTC),
        created_by=None,
        is_system=True,
    )
    db.add(task)
    await db.commit()


# ---------------------------------------------------------------------------
# Main entry points
# ---------------------------------------------------------------------------


async def generate_client_alerts(client_id: int, db: AsyncSession) -> dict[str, int]:
    """Scan driver CDLs, and all required documents for expiry alerts.
    Returns counts: {generated, updated, total_active, auto_resolved}.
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

    # ---- Drivers (non-archived; all statuses fetched for auto-resolve) ----
    # We fetch all non-archived drivers (not just active) because the
    # auto-resolve logic needs the driver_map to look up license_expiry
    # for CDL alerts. The loop below skips non-active drivers for alert
    # generation, but they're still passed to _auto_resolve_stale_alerts.
    driver_stmt = select(Driver).where(
        Driver.client_id == client_id,
        Driver.archived_at.is_(None),
    )
    drivers = list((await db.exec(driver_stmt)).all())
    driver_required_docs = _get_required_doc_types(client, "driver")

    for driver in drivers:
        if driver.status != DriverStatus.active:
            continue

        name = _driver_display_name(driver)

        # CDL field-based check
        n, u = await _check_cdl_expiry(db, client_id, driver)
        total_new += n
        total_updated += u

        # Document-based checks
        for doc_type in driver_required_docs:
            n, u = await _check_document_expiry(
                db, client_id, "driver", driver.id, name, doc_type
            )
            total_new += n
            total_updated += u

    # ---- Vehicles (active, non-archived) ----
    vehicle_stmt = select(Vehicle).where(
        Vehicle.client_id == client_id,
        Vehicle.archived_at.is_(None),
        Vehicle.status == VehicleStatus.active,
    )
    vehicles = list((await db.exec(vehicle_stmt)).all())
    vehicle_required_docs = _get_required_doc_types(client, "vehicle")

    for vehicle in vehicles:
        label = vehicle.unit_number or vehicle.vin or f"Vehicle #{vehicle.id}"
        for doc_type in vehicle_required_docs:
            n, u = await _check_document_expiry(
                db, client_id, "vehicle", vehicle.id, label, doc_type
            )
            total_new += n
            total_updated += u

    # ---- Carrier (client-level) ----
    carrier_required_docs = _get_required_doc_types(client, "carrier")
    for doc_type in carrier_required_docs:
        n, u = await _check_document_expiry(
            db, client_id, "carrier", client_id, client.name, doc_type
        )
        total_new += n
        total_updated += u

    # ---- Auto-resolve stale alerts ----
    resolved_count = await _auto_resolve_stale_alerts(
        db, client_id, client, drivers, vehicles
    )

    await db.commit()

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
    """Scan all clients — called on application startup as a background task."""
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
