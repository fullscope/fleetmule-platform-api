"""
FMCSA Socrata Sync Service

Fetches inspection, violation, and crash data from FMCSA's Socrata OpenData
APIs (data.transportation.gov) and stores it in the database.
"""

import asyncio
from datetime import UTC, date, datetime

import httpx
import structlog
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.db.models.fmcsa import (
    FmcsaCrash,
    FmcsaDataType,
    FmcsaInspection,
    FmcsaSyncLog,
    FmcsaSyncStatus,
    FmcsaViolation,
    ViolationType,
)
from src.settings import get_settings

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SOCRATA_BASE_URL = "https://data.transportation.gov/resource"
INSPECTIONS_DATASET = "rbkj-cgst.json"  # SMS Input - has VIN, make, license (preferred)
INSPECTIONS_VIF_DATASET = (
    "fx4q-ay7w.json"  # Vehicle Inspection File (fallback, has inspection_id)
)
VIOLATIONS_DATASET = "876r-jsdb.json"  # Individual violation codes per inspection
CRASHES_DATASET = "aayw-vxb3.json"  # Crash records
PAGE_SIZE = 1000
MAX_PAGES = 10  # Safety limit: max 10,000 records

BASIC_CATEGORY_MAP: dict[str, str] = {
    "1": "Unsafe Driving",
    "2": "Hours-of-Service Compliance",
    "3": "Driver Fitness",
    "4": "Controlled Substances/Alcohol",
    "5": "Vehicle Maintenance",
    "6": "Hazardous Materials Compliance",
    "7": "Crash Indicator",
    # Extended vehicle maintenance categories
    "16": "Vehicle Maintenance",
    "17": "Vehicle Maintenance",
    "18": "Vehicle Maintenance",
    "19": "Vehicle Maintenance",
    "20": "Vehicle Maintenance",
    "21": "Vehicle Maintenance",
    "22": "Vehicle Maintenance",
    "23": "Vehicle Maintenance",
    "24": "Vehicle Maintenance",
    "25": "Vehicle Maintenance",
    "26": "Vehicle Maintenance",
    "27": "Vehicle Maintenance",
    "28": "Vehicle Maintenance",
    "29": "Vehicle Maintenance",
    "30": "Vehicle Maintenance",
}

VIOLATION_CODE_DESCRIPTIONS: dict[str, str] = {
    # Part 391 - Driver Qualifications
    "391.11B2-Q": "Driver cannot read and speak English sufficiently",
    "391.11B3": "Driver not physically qualified",
    "391.11B7": "Driver lacking valid CDL",
    "391.41A": "Driver not in possession of medical certificate",
    # Part 392 - Driving
    "392.2": "Operating CMV not in accordance with laws",
    "392.2-SLSD": "State/Local Laws - Speeding",
    "392.3": "Operating CMV while ill or fatigued",
    "392.4": "Driver under influence of drugs",
    "392.5": "Driver under influence of alcohol",
    "392.16": "Failing to use seat belt",
    "392.71A": "Using hand-held mobile phone while operating CMV",
    # Part 393 - Parts and Accessories
    "393.9A": "Inoperative required lamps",
    "393.45B2-B-AIR": "Brake hose/tubing - air leak",
    "393.47D": "Brake hose/tubing chafing/kinking",
    "393.55A": "Windshield cracked/discolored/obstructed",
    "393.75A3-TAOL": "Tire - tread depth less than 2/32 inch",
    "393.75A4": "Tire - flat/audible air leak",
    "393.95A": "No or defective emergency equipment",
    "393.100": "Brake system failure or defects",
    "393.207A-STBW": "Suspension - broken/weakened leaf spring",
    "393.209A": "Steering mechanism defective",
    # Part 395 - Hours of Service
    "395.3A2": "Operating without required minimum off-duty period",
    "395.8": "No record of duty status",
    "395.8A": "Not keeping proper record of duty status",
    "395.8E": "False report of duty status",
    "395.22H2": "ELD not synchronized with UTC",
    # Part 396 - Vehicle Maintenance
    "396.3A1": "Parts/accessories not in safe operating condition",
    "396.5B-L": "Oil/grease leak",
    "396.5B-W": "Water leak",
    "396.11A": "DVIR - no report or missing information",
    "396.17D": "Annual inspection not performed",
    # Part 382 - Controlled Substances
    "382.115": "Failing to implement drug/alcohol testing program",
    "382.301C": "Operating without pre-employment testing",
    "382.305": "Failing to implement random testing program",
    # Part 390 - General
    "390.19A": "Motor carrier failed to file MCS-150",
    "390.35A": "Making fraudulent/false entry on record",
}

# CFR parts that classify as DRIVER violations
_DRIVER_PARTS = {"391", "392", "395", "382"}


# ---------------------------------------------------------------------------
# Date parsing helper
# ---------------------------------------------------------------------------


def _parse_date(value: str | None) -> date | None:
    """Parse FMCSA date strings in multiple formats to a date object.

    Handled formats:
    - YYYYMMDD        e.g. "20250115"
    - DD-MMM-YY       e.g. "31-OCT-25"
    - DD-MMM-YYYY     e.g. "31-OCT-2025"
    - ISO             e.g. "2025-01-15T00:00:00.000"
    """
    if not value:
        return None
    value = value.strip()
    # YYYYMMDD
    if len(value) == 8 and value.isdigit():
        try:
            return datetime.strptime(value, "%Y%m%d").date()
        except ValueError:
            pass
    # DD-MMM-YYYY
    if len(value) == 11 and value[2] == "-" and value[6] == "-":
        try:
            return datetime.strptime(value, "%d-%b-%Y").date()
        except ValueError:
            pass
    # DD-MMM-YY
    if len(value) == 9 and value[2] == "-" and value[6] == "-":
        try:
            return datetime.strptime(value, "%d-%b-%y").date()
        except ValueError:
            pass
    # ISO / other formats — try common patterns
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(value[: len(fmt) + 4], fmt).date()
        except ValueError:
            continue
    # Last resort
    try:
        return datetime.fromisoformat(value.split("T")[0]).date()
    except Exception:
        return None


def _safe_int(value: str | int | None, default: int = 0) -> int:
    """Parse an integer from a string/int/None, returning default on failure."""
    if value is None:
        return default
    try:
        return int(value)
    except (ValueError, TypeError):
        return default


def _violation_type_from_code(violation_code: str) -> ViolationType:
    """Infer violation type from the CFR part prefix of the violation code."""
    part = violation_code.split(".")[0]
    if part in _DRIVER_PARTS:
        return ViolationType.driver
    return ViolationType.vehicle


# ---------------------------------------------------------------------------
# FmcsaSyncLog upsert helper
# ---------------------------------------------------------------------------


async def _upsert_sync_log(
    db: AsyncSession,
    client_id: int,
    data_type: FmcsaDataType,
    status: FmcsaSyncStatus,
    record_count: int,
    error_message: str | None = None,
) -> None:
    """Create or update a FmcsaSyncLog entry for this (client, data_type) pair."""
    result = await db.execute(
        select(FmcsaSyncLog).where(
            FmcsaSyncLog.client_id == client_id,
            FmcsaSyncLog.data_type == data_type,
        )
    )
    log = result.scalar_one_or_none()

    now = datetime.now(UTC)
    if log is None:
        log = FmcsaSyncLog(
            client_id=client_id,
            data_type=data_type,
            last_synced_at=now,
            record_count=record_count,
            status=status,
            error_message=error_message,
        )
    else:
        log.last_synced_at = now
        log.record_count = record_count
        log.status = status
        log.error_message = error_message

    db.add(log)
    await db.commit()


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class FMCSASocrataService:
    """Fetches and stores FMCSA inspection, violation, and crash data
    from the Socrata OpenData APIs on data.transportation.gov."""

    def __init__(self) -> None:
        self._settings = get_settings()

    # ------------------------------------------------------------------
    # Internal fetch helpers
    # ------------------------------------------------------------------

    async def _fetch_socrata(self, dataset: str, params: dict) -> list[dict]:
        """Fetch all pages from a Socrata dataset endpoint.

        Paginates with $offset/$limit until fewer than PAGE_SIZE records
        are returned or MAX_PAGES is reached. Returns combined list.
        """
        url = f"{SOCRATA_BASE_URL}/{dataset}"
        headers: dict[str, str] = {}
        token = self._settings.SOCRATA_APP_TOKEN
        if token:
            headers["X-App-Token"] = token

        all_records: list[dict] = []

        async with httpx.AsyncClient(timeout=30.0) as http:
            for page in range(MAX_PAGES):
                page_params = {
                    **params,
                    "$limit": PAGE_SIZE,
                    "$offset": page * PAGE_SIZE,
                }
                try:
                    response = await http.get(url, params=page_params, headers=headers)
                    response.raise_for_status()
                    records: list[dict] = response.json()
                except httpx.HTTPStatusError as exc:
                    logger.error(
                        "socrata_http_error",
                        dataset=dataset,
                        status=exc.response.status_code,
                        page=page,
                        error=str(exc),
                    )
                    break
                except Exception as exc:
                    logger.error(
                        "socrata_fetch_error",
                        dataset=dataset,
                        page=page,
                        error=str(exc),
                    )
                    break

                all_records.extend(records)
                logger.debug(
                    "socrata_page_fetched",
                    dataset=dataset,
                    page=page,
                    count=len(records),
                )
                if len(records) < PAGE_SIZE:
                    break  # last page

        return all_records

    # ------------------------------------------------------------------
    # sync_inspections
    # ------------------------------------------------------------------

    async def sync_inspections(
        self, client_id: int, usdot: str, db: AsyncSession
    ) -> dict:
        """Fetch inspection records from both SMS and VIF Socrata datasets,
        merge by report_number, and upsert into fmcsa_inspections.

        Returns {"records_found": N, "records_upserted": M}.
        """
        logger.info("socrata_sync_inspections_start", client_id=client_id, usdot=usdot)

        # Fetch SMS data (has VIN/make/license plate)
        sms_params = {"dot_number": usdot, "$order": "insp_date DESC"}
        sms_records = await self._fetch_socrata(INSPECTIONS_DATASET, sms_params)

        # Fetch VIF data (has inspection_id for violation lookups)
        vif_params = {"dot_number": usdot, "$order": "insp_date DESC"}
        vif_records = await self._fetch_socrata(INSPECTIONS_VIF_DATASET, vif_params)

        # Build lookup maps keyed by report_number
        sms_by_report: dict[str, dict] = {}
        for r in sms_records:
            rn = r.get("report_number") or r.get("rpt_number")
            if rn:
                sms_by_report[str(rn)] = r

        vif_by_report: dict[str, dict] = {}
        for r in vif_records:
            rn = r.get("report_number") or r.get("rpt_number")
            if rn:
                vif_by_report[str(rn)] = r

        # Merge: all report numbers from either dataset
        all_report_numbers = set(sms_by_report) | set(vif_by_report)
        records_found = len(all_report_numbers)

        upserted = 0
        for report_number in all_report_numbers:
            sms = sms_by_report.get(report_number, {})
            vif = vif_by_report.get(report_number, {})
            # Prefer SMS fields; pull inspection_id from VIF
            merged = {**vif, **sms}
            if not merged.get("inspection_id") and vif.get("inspection_id"):
                merged["inspection_id"] = vif["inspection_id"]

            try:
                persisted = await self._upsert_inspection(
                    db=db,
                    client_id=client_id,
                    usdot=usdot,
                    report_number=report_number,
                    record=merged,
                )
                if persisted:
                    upserted += 1
            except Exception as exc:
                logger.warning(
                    "socrata_inspection_upsert_failed",
                    report_number=report_number,
                    error=str(exc),
                )

        await _upsert_sync_log(
            db,
            client_id=client_id,
            data_type=FmcsaDataType.inspections,
            status=FmcsaSyncStatus.success,
            record_count=upserted,
        )

        logger.info(
            "socrata_sync_inspections_done",
            client_id=client_id,
            records_found=records_found,
            records_upserted=upserted,
        )
        return {"records_found": records_found, "records_upserted": upserted}

    async def _upsert_inspection(
        self,
        db: AsyncSession,
        client_id: int,
        usdot: str,
        report_number: str,
        record: dict,
    ) -> bool:
        """Insert or update a single FmcsaInspection row.

        Returns True if a row was written, False if the record was skipped.
        """
        insp_date = _parse_date(record.get("insp_date"))
        if insp_date is None:
            # Cannot persist a record without an inspection date
            logger.warning(
                "socrata_inspection_no_date",
                report_number=report_number,
            )
            return False

        result = await db.execute(
            select(FmcsaInspection).where(
                FmcsaInspection.report_number == report_number
            )
        )
        existing = result.scalar_one_or_none()

        vin_raw = record.get("vin") or record.get("vehicle_id_number")
        vin2_raw = record.get("vin2")
        make_raw = record.get("unit_make") or record.get("vehicle_make")
        type_raw = record.get("unit_type_desc") or record.get("vehicle_type")

        if existing is None:
            inspection = FmcsaInspection(
                client_id=client_id,
                carrier_usdot=usdot,
                report_number=report_number,
                inspection_date=insp_date,
                state=record.get("report_state"),
                level=_safe_int(record.get("insp_level_id")) or None,
                level_description=record.get("insp_level_description"),
                vin=vin_raw.upper() if vin_raw else None,
                vin2=vin2_raw.upper() if vin2_raw else None,
                vehicle_make=make_raw,
                vehicle_type=type_raw,
                oos_vehicle=_safe_int(record.get("vehicle_oos_total")) > 0,
                oos_driver=_safe_int(record.get("driver_oos_total")) > 0,
                hazmat=record.get("hazmat_placard_req") == "Y",
                total_violations_count=_safe_int(record.get("viol_total")),
                vehicle_violations_count=_safe_int(record.get("vehicle_viol_total")),
                driver_violations_count=_safe_int(record.get("driver_viol_total")),
                oos_total=_safe_int(record.get("oos_total")),
                fmcsa_inspection_id=record.get("inspection_id"),
                raw_payload=record,
            )
            db.add(inspection)
        else:
            # Update non-null fields from the freshly fetched record
            existing.inspection_date = insp_date
            if record.get("report_state"):
                existing.state = record["report_state"]
            level_val = _safe_int(record.get("insp_level_id"))
            if level_val:
                existing.level = level_val
            if record.get("insp_level_description"):
                existing.level_description = record["insp_level_description"]
            if vin_raw:
                existing.vin = vin_raw.upper()
            if vin2_raw:
                existing.vin2 = vin2_raw.upper()
            if make_raw:
                existing.vehicle_make = make_raw
            if type_raw:
                existing.vehicle_type = type_raw
            existing.oos_vehicle = _safe_int(record.get("vehicle_oos_total")) > 0
            existing.oos_driver = _safe_int(record.get("driver_oos_total")) > 0
            existing.hazmat = record.get("hazmat_placard_req") == "Y"
            existing.total_violations_count = _safe_int(record.get("viol_total"))
            existing.vehicle_violations_count = _safe_int(
                record.get("vehicle_viol_total")
            )
            existing.driver_violations_count = _safe_int(
                record.get("driver_viol_total")
            )
            existing.oos_total = _safe_int(record.get("oos_total"))
            if record.get("inspection_id"):
                existing.fmcsa_inspection_id = record["inspection_id"]
            existing.raw_payload = record
            db.add(existing)

        await db.commit()
        return True

    # ------------------------------------------------------------------
    # sync_violations
    # ------------------------------------------------------------------

    async def sync_violations(self, client_id: int, db: AsyncSession) -> dict:
        """For each inspection that has a fmcsa_inspection_id, fetch the
        corresponding violation records from Socrata and store them.

        Returns {"inspections_processed": N, "violations_found": M}.
        """
        logger.info("socrata_sync_violations_start", client_id=client_id)

        result = await db.execute(
            select(FmcsaInspection).where(
                FmcsaInspection.client_id == client_id,
                FmcsaInspection.fmcsa_inspection_id.isnot(None),
            )
        )
        inspections = result.scalars().all()

        inspections_processed = 0
        total_violations = 0

        for inspection in inspections:
            try:
                count = await self._sync_violations_for_inspection(db, inspection)
                total_violations += count
                inspections_processed += 1
            except Exception as exc:
                logger.warning(
                    "socrata_violations_inspection_failed",
                    inspection_id=inspection.id,
                    fmcsa_inspection_id=inspection.fmcsa_inspection_id,
                    error=str(exc),
                )
            # Rate-limit: small delay between Socrata calls
            await asyncio.sleep(0.1)

        await _upsert_sync_log(
            db,
            client_id=client_id,
            data_type=FmcsaDataType.violations,
            status=FmcsaSyncStatus.success,
            record_count=total_violations,
        )

        logger.info(
            "socrata_sync_violations_done",
            client_id=client_id,
            inspections_processed=inspections_processed,
            violations_found=total_violations,
        )
        return {
            "inspections_processed": inspections_processed,
            "violations_found": total_violations,
        }

    async def _sync_violations_for_inspection(
        self, db: AsyncSession, inspection: FmcsaInspection
    ) -> int:
        """Fetch and replace violation records for a single inspection.
        Returns count of violations inserted.
        """
        viol_params = {"inspection_id": inspection.fmcsa_inspection_id}
        records = await self._fetch_socrata(VIOLATIONS_DATASET, viol_params)

        # Delete existing violations for this inspection (fresh sync)
        existing_result = await db.execute(
            select(FmcsaViolation).where(FmcsaViolation.inspection_id == inspection.id)
        )
        existing_violations = existing_result.scalars().all()
        for v in existing_violations:
            await db.delete(v)
        if existing_violations:
            await db.commit()

        inserted = 0
        for rec in records:
            try:
                # Prefer the full violation_code from the Socrata record if present
                full_code = rec.get("violation_code")
                if full_code:
                    code = str(full_code)
                else:
                    part_no = rec.get("part_no", "")
                    section = rec.get("part_no_section", "")
                    if part_no and section:
                        code = f"{part_no}.{section}"
                    elif part_no:
                        code = str(part_no)
                    else:
                        logger.warning(
                            "socrata_violation_no_code",
                            inspection_id=inspection.id,
                            record=rec,
                        )
                        continue

                # Truncate code to model max_length=20
                code = code[:20]

                # Get description from Socrata fields first, fall back to hardcoded dict
                description = (
                    rec.get("violation_description_text")
                    or rec.get("descr")
                    or rec.get("description")
                    or VIOLATION_CODE_DESCRIPTIONS.get(code)
                )

                vtype = _violation_type_from_code(code)
                oos = rec.get("out_of_service_indicator") == "Y"
                category_id = str(rec.get("insp_violation_category_id", ""))
                basic_cat = BASIC_CATEGORY_MAP.get(category_id)
                severity = _safe_int(rec.get("severity_weight")) or None

                violation = FmcsaViolation(
                    inspection_id=inspection.id,
                    fmcsa_inspection_id=inspection.fmcsa_inspection_id,
                    violation_code=code,
                    violation_description=description,
                    violation_type=vtype,
                    oos_status=oos,
                    basic_category=basic_cat,
                    severity=severity,
                )
                db.add(violation)
                inserted += 1
            except Exception as exc:
                logger.warning(
                    "socrata_violation_parse_failed",
                    inspection_id=inspection.id,
                    error=str(exc),
                    record=rec,
                )

        if inserted:
            await db.commit()

        return inserted

    # ------------------------------------------------------------------
    # sync_crashes
    # ------------------------------------------------------------------

    async def sync_crashes(self, client_id: int, usdot: str, db: AsyncSession) -> dict:
        """Fetch crash records from Socrata and upsert into fmcsa_crashes.

        Returns {"records_found": N, "records_upserted": M}.
        """
        logger.info("socrata_sync_crashes_start", client_id=client_id, usdot=usdot)

        params = {"dot_number": usdot, "$order": "report_date DESC"}
        records = await self._fetch_socrata(CRASHES_DATASET, params)

        records_found = len(records)
        upserted = 0

        for rec in records:
            report_number = rec.get("report_number") or rec.get("rpt_number")
            if not report_number:
                logger.warning(
                    "socrata_crash_no_report_number",
                    client_id=client_id,
                    record=rec,
                )
                continue
            report_number = str(report_number)

            try:
                persisted = await self._upsert_crash(
                    db=db,
                    client_id=client_id,
                    usdot=usdot,
                    report_number=report_number,
                    record=rec,
                )
                if persisted:
                    upserted += 1
            except Exception as exc:
                logger.warning(
                    "socrata_crash_upsert_failed",
                    report_number=report_number,
                    error=str(exc),
                )

        await _upsert_sync_log(
            db,
            client_id=client_id,
            data_type=FmcsaDataType.crashes,
            status=FmcsaSyncStatus.success,
            record_count=upserted,
        )

        logger.info(
            "socrata_sync_crashes_done",
            client_id=client_id,
            records_found=records_found,
            records_upserted=upserted,
        )
        return {"records_found": records_found, "records_upserted": upserted}

    async def _upsert_crash(
        self,
        db: AsyncSession,
        client_id: int,
        usdot: str,
        report_number: str,
        record: dict,
    ) -> bool:
        """Insert or update a single FmcsaCrash row.

        Returns True if a row was written, False if the record was skipped.
        """
        crash_date = _parse_date(record.get("report_date"))
        if crash_date is None:
            logger.warning(
                "socrata_crash_no_date",
                report_number=report_number,
            )
            return False

        result = await db.execute(
            select(FmcsaCrash).where(FmcsaCrash.report_number == report_number)
        )
        existing = result.scalar_one_or_none()

        vin_raw = record.get("vehicle_id_number")
        make_raw = record.get("vehicle_make")

        if existing is None:
            crash = FmcsaCrash(
                client_id=client_id,
                carrier_usdot=usdot,
                report_number=report_number,
                crash_date=crash_date,
                state=record.get("report_state"),
                fatalities=_safe_int(record.get("fatalities")),
                injuries=_safe_int(record.get("injuries")),
                tow_away=record.get("tow_away") == "Y",
                hazmat_released=record.get("hazmat_released") == "Y",
                vehicle_vin=vin_raw.upper() if vin_raw else None,
                vehicle_make=make_raw,
                raw_payload=record,
            )
            db.add(crash)
        else:
            existing.crash_date = crash_date
            if record.get("report_state"):
                existing.state = record["report_state"]
            existing.fatalities = _safe_int(record.get("fatalities"))
            existing.injuries = _safe_int(record.get("injuries"))
            existing.tow_away = record.get("tow_away") == "Y"
            existing.hazmat_released = record.get("hazmat_released") == "Y"
            if vin_raw:
                existing.vehicle_vin = vin_raw.upper()
            if make_raw:
                existing.vehicle_make = make_raw
            existing.raw_payload = record
            db.add(existing)

        await db.commit()
        return True

    # ------------------------------------------------------------------
    # sync_all
    # ------------------------------------------------------------------

    async def sync_all(self, client_id: int, usdot: str, db: AsyncSession) -> dict:
        """Orchestrate sync_inspections -> sync_violations -> sync_crashes.

        Each step runs sequentially (violations depend on inspections having
        fmcsa_inspection_id values). Errors in one step are caught so partial
        success is possible. Returns a combined result dict.
        """
        logger.info("socrata_sync_all_start", client_id=client_id, usdot=usdot)
        result: dict = {}

        # Step 1: Inspections
        try:
            result["inspections"] = await self.sync_inspections(
                client_id=client_id, usdot=usdot, db=db
            )
        except Exception as exc:
            logger.error(
                "socrata_sync_all_inspections_error",
                client_id=client_id,
                error=str(exc),
            )
            result["inspections"] = {"error": str(exc)}
            await _upsert_sync_log(
                db,
                client_id=client_id,
                data_type=FmcsaDataType.inspections,
                status=FmcsaSyncStatus.failed,
                record_count=0,
                error_message=str(exc)[:1000],
            )

        # Step 2: Violations (depends on inspections having fmcsa_inspection_id)
        try:
            result["violations"] = await self.sync_violations(
                client_id=client_id, db=db
            )
        except Exception as exc:
            logger.error(
                "socrata_sync_all_violations_error",
                client_id=client_id,
                error=str(exc),
            )
            result["violations"] = {"error": str(exc)}
            await _upsert_sync_log(
                db,
                client_id=client_id,
                data_type=FmcsaDataType.violations,
                status=FmcsaSyncStatus.failed,
                record_count=0,
                error_message=str(exc)[:1000],
            )

        # Step 3: Crashes
        try:
            result["crashes"] = await self.sync_crashes(
                client_id=client_id, usdot=usdot, db=db
            )
        except Exception as exc:
            logger.error(
                "socrata_sync_all_crashes_error",
                client_id=client_id,
                error=str(exc),
            )
            result["crashes"] = {"error": str(exc)}
            await _upsert_sync_log(
                db,
                client_id=client_id,
                data_type=FmcsaDataType.crashes,
                status=FmcsaSyncStatus.failed,
                record_count=0,
                error_message=str(exc)[:1000],
            )

        logger.info("socrata_sync_all_done", client_id=client_id, result=result)
        return result

    # ------------------------------------------------------------------
    # get_sync_status
    # ------------------------------------------------------------------

    async def get_sync_status(self, client_id: int, db: AsyncSession) -> list[dict]:
        """Return the sync log entries for this client.

        Returns a list of dicts with keys:
            data_type, last_synced_at, record_count, status, error_message
        """
        result = await db.execute(
            select(FmcsaSyncLog).where(FmcsaSyncLog.client_id == client_id)
        )
        logs = result.scalars().all()
        return [
            {
                "data_type": log.data_type.value,
                "last_synced_at": log.last_synced_at.isoformat()
                + ("Z" if log.last_synced_at.tzinfo is None else ""),
                "record_count": log.record_count,
                "status": log.status.value,
                "error_message": log.error_message,
            }
            for log in logs
        ]


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_socrata_service: FMCSASocrataService | None = None


def get_socrata_service() -> FMCSASocrataService:
    global _socrata_service
    if _socrata_service is None:
        _socrata_service = FMCSASocrataService()
    return _socrata_service
