"""
FMCSA Socrata Sync Service

Fetches inspection, violation, and crash data from FMCSA's Socrata OpenData
APIs (data.transportation.gov) and stores it in the database.
"""

import asyncio
from datetime import UTC, date, datetime

import httpx
import structlog
from fleetmule_core.models.fmcsa import (
    FmcsaCarrierProfile,
    FmcsaCrash,
    FmcsaDataType,
    FmcsaInspection,
    FmcsaInsurance,
    FmcsaSyncLog,
    FmcsaSyncStatus,
    FmcsaViolation,
    ViolationType,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.services.fmcsa_constants import (
    BASIC_CATEGORY_MAP,
    DRIVER_CFR_PARTS,
    VIOLATION_UNIT_MAP,
    get_violation_description,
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
CARRIER_BASICS_DATASET = "az4n-8mr2.json"  # Carrier Basics (carrier profile)
INSURANCE_DATASET = "qh9u-swkp.json"  # Insurance records
PAGE_SIZE = 1000
MAX_PAGES = 10  # Safety limit: max 10,000 records

# BASIC_CATEGORY_MAP, VIOLATION_CODE_DESCRIPTIONS, DRIVER_CFR_PARTS and helpers
# are imported from src.services.fmcsa_constants above.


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
    if part in DRIVER_CFR_PARTS:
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
        """Fetch violations for all inspections in batches using Socrata
        $where IN() queries instead of one API call per inspection.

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

        if not inspections:
            logger.info(
                "socrata_sync_violations_done",
                client_id=client_id,
                inspections_processed=0,
                violations_found=0,
            )
            return {"inspections_processed": 0, "violations_found": 0}

        # Build lookup: fmcsa_inspection_id -> FmcsaInspection
        insp_by_fmcsa_id: dict[str, FmcsaInspection] = {}
        for insp in inspections:
            if insp.fmcsa_inspection_id:
                insp_by_fmcsa_id[str(insp.fmcsa_inspection_id)] = insp

        # Delete all existing violations for this client's inspections (fresh sync)
        insp_ids = [insp.id for insp in inspections]
        for chunk_start in range(0, len(insp_ids), 500):
            chunk = insp_ids[chunk_start : chunk_start + 500]
            existing_result = await db.execute(
                select(FmcsaViolation).where(FmcsaViolation.inspection_id.in_(chunk))
            )
            for v in existing_result.scalars().all():
                await db.delete(v)
        await db.commit()

        # Batch-fetch violations using $where inspection_id IN (...)
        # Socrata supports up to ~8KB URL length, so batch 50 IDs at a time
        BATCH_SIZE = 50
        fmcsa_ids = list(insp_by_fmcsa_id.keys())
        total_violations = 0
        inspections_with_violations: set[str] = set()

        for batch_start in range(0, len(fmcsa_ids), BATCH_SIZE):
            batch = fmcsa_ids[batch_start : batch_start + BATCH_SIZE]
            quoted_ids = ", ".join(f"'{fid}'" for fid in batch)
            where_clause = f"inspection_id in ({quoted_ids})"

            try:
                records = await self._fetch_socrata(
                    VIOLATIONS_DATASET, {"$where": where_clause}
                )
            except Exception as exc:
                logger.warning(
                    "socrata_violations_batch_failed",
                    batch_start=batch_start,
                    batch_size=len(batch),
                    error=str(exc),
                )
                continue

            logger.info(
                "socrata_violations_batch_fetched",
                batch_start=batch_start,
                batch_size=len(batch),
                violations_returned=len(records),
            )

            for rec in records:
                try:
                    rec_insp_id = str(rec.get("inspection_id", ""))
                    inspection = insp_by_fmcsa_id.get(rec_insp_id)
                    if not inspection:
                        continue

                    inspections_with_violations.add(rec_insp_id)

                    # Build violation code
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
                            continue

                    code = code[:20]

                    description = (
                        rec.get("violation_description_text")
                        or rec.get("descr")
                        or rec.get("description")
                        or get_violation_description(code)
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
                        citation_number=rec.get("citation_number"),
                        unit_number=VIOLATION_UNIT_MAP.get(
                            str(rec.get("insp_viol_unit", "")), None
                        ),
                    )
                    db.add(violation)
                    total_violations += 1
                except Exception as exc:
                    logger.warning(
                        "socrata_violation_parse_failed",
                        error=str(exc),
                        record=rec,
                    )

            # Commit after each batch
            if total_violations > 0:
                await db.commit()

            # Small delay between batches for rate-limiting
            await asyncio.sleep(0.2)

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
            inspections_processed=len(inspections),
            inspections_with_violations=len(inspections_with_violations),
            violations_found=total_violations,
        )
        return {
            "inspections_processed": len(inspections),
            "violations_found": total_violations,
        }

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
    # sync_carrier_profile
    # ------------------------------------------------------------------

    async def sync_carrier_profile(
        self, client_id: int, usdot: str, db: AsyncSession
    ) -> dict:
        """Fetch carrier profile from the Carrier Basics Socrata dataset and upsert.

        Expects 0-1 records per DOT number. Upserts by client_id (one profile per
        client). Returns {"records_found": N, "records_upserted": M}.
        """
        logger.info(
            "socrata_sync_carrier_profile_start", client_id=client_id, usdot=usdot
        )

        params = {"dot_number": usdot}
        records = await self._fetch_socrata(CARRIER_BASICS_DATASET, params)
        records_found = len(records)

        if not records:
            await _upsert_sync_log(
                db,
                client_id=client_id,
                data_type=FmcsaDataType.carrier_profile,
                status=FmcsaSyncStatus.success,
                record_count=0,
            )
            logger.info(
                "socrata_sync_carrier_profile_done",
                client_id=client_id,
                records_found=0,
                records_upserted=0,
            )
            return {"records_found": 0, "records_upserted": 0}

        rec = records[0]

        result = await db.execute(
            select(FmcsaCarrierProfile).where(
                FmcsaCarrierProfile.client_id == client_id
            )
        )
        existing = result.scalar_one_or_none()

        def _safe_int_or_none(value: str | int | None) -> int | None:
            if value is None:
                return None
            try:
                return int(value)
            except (ValueError, TypeError):
                return None

        if existing is None:
            profile = FmcsaCarrierProfile(
                client_id=client_id,
                carrier_usdot=usdot,
                legal_name=rec.get("legal_name"),
                dba_name=rec.get("dba_name"),
                email_address=rec.get("email_address"),
                phone=rec.get("telephone"),
                fax=rec.get("fax"),
                cell_phone=rec.get("cell_phone"),
                company_officer_1=rec.get("company_officer_1"),
                company_officer_2=rec.get("company_officer_2"),
                mailing_street=rec.get("mailing_address"),
                mailing_city=rec.get("mailing_city"),
                mailing_state=rec.get("mailing_state"),
                mailing_zip=rec.get("mailing_zip"),
                mailing_country=rec.get("mailing_country"),
                phy_street=rec.get("phy_street"),
                phy_city=rec.get("phy_city"),
                phy_state=rec.get("phy_state"),
                phy_zip=rec.get("phy_zip"),
                phy_country=rec.get("phy_country"),
                total_drivers=_safe_int_or_none(rec.get("total_drivers")),
                total_power_units=_safe_int_or_none(rec.get("total_power_units")),
                hmflag=rec.get("hmflag"),
                mcs150_mileage=_safe_int_or_none(rec.get("mcs150_mileage")),
                raw_payload=rec,
            )
            db.add(profile)
        else:
            existing.carrier_usdot = usdot
            existing.legal_name = rec.get("legal_name")
            existing.dba_name = rec.get("dba_name")
            existing.email_address = rec.get("email_address")
            existing.phone = rec.get("telephone")
            existing.fax = rec.get("fax")
            existing.cell_phone = rec.get("cell_phone")
            existing.company_officer_1 = rec.get("company_officer_1")
            existing.company_officer_2 = rec.get("company_officer_2")
            existing.mailing_street = rec.get("mailing_address")
            existing.mailing_city = rec.get("mailing_city")
            existing.mailing_state = rec.get("mailing_state")
            existing.mailing_zip = rec.get("mailing_zip")
            existing.mailing_country = rec.get("mailing_country")
            existing.phy_street = rec.get("phy_street")
            existing.phy_city = rec.get("phy_city")
            existing.phy_state = rec.get("phy_state")
            existing.phy_zip = rec.get("phy_zip")
            existing.phy_country = rec.get("phy_country")
            existing.total_drivers = _safe_int_or_none(rec.get("total_drivers"))
            existing.total_power_units = _safe_int_or_none(rec.get("total_power_units"))
            existing.hmflag = rec.get("hmflag")
            existing.mcs150_mileage = _safe_int_or_none(rec.get("mcs150_mileage"))
            existing.raw_payload = rec
            db.add(existing)

        await db.commit()

        await _upsert_sync_log(
            db,
            client_id=client_id,
            data_type=FmcsaDataType.carrier_profile,
            status=FmcsaSyncStatus.success,
            record_count=1,
        )

        logger.info(
            "socrata_sync_carrier_profile_done",
            client_id=client_id,
            records_found=records_found,
            records_upserted=1,
        )
        return {"records_found": records_found, "records_upserted": 1}

    # ------------------------------------------------------------------
    # sync_insurance
    # ------------------------------------------------------------------

    async def sync_insurance(
        self, client_id: int, usdot: str, db: AsyncSession
    ) -> dict:
        """Fetch insurance records from the FMCSA Insurance Socrata dataset and upsert.

        Zero-pads the DOT number to 8 digits as required by this dataset.
        Upserts by (client_id, coverage_type, policy_surety_number).
        Returns {"records_found": N, "records_upserted": M}.
        """
        logger.info("socrata_sync_insurance_start", client_id=client_id, usdot=usdot)

        padded_dot = usdot.zfill(8)
        params = {"dot_number": padded_dot}
        records = await self._fetch_socrata(INSURANCE_DATASET, params)
        records_found = len(records)
        upserted = 0

        for rec in records:
            coverage_type = rec.get("coverage_type") or ""
            if not coverage_type:
                logger.warning(
                    "socrata_insurance_no_coverage_type",
                    client_id=client_id,
                    record=rec,
                )
                continue

            policy_surety_number = rec.get("policy_surety_number") or ""

            try:
                existing_result = await db.execute(
                    select(FmcsaInsurance).where(
                        FmcsaInsurance.client_id == client_id,
                        FmcsaInsurance.coverage_type == coverage_type,
                        FmcsaInsurance.policy_surety_number == policy_surety_number,
                    )
                )
                existing = existing_result.scalar_one_or_none()

                coverage_amount_raw = rec.get("coverage_amount")
                coverage_amount: int | None = None
                coverage_amount_str: str | None = None
                if coverage_amount_raw is not None:
                    coverage_amount_str = str(coverage_amount_raw)
                    try:
                        coverage_amount = int(coverage_amount_raw)
                    except (ValueError, TypeError):
                        pass

                if existing is None:
                    insurance = FmcsaInsurance(
                        client_id=client_id,
                        carrier_usdot=usdot,
                        coverage_type=coverage_type,
                        insurance_carrier_name=rec.get("insurance_carrier_name"),
                        policy_surety_number=policy_surety_number,
                        coverage_from=_parse_date(rec.get("coverage_from")),
                        coverage_to=_parse_date(rec.get("coverage_to")),
                        effective_date=_parse_date(rec.get("effective_date")),
                        cancellation_date=_parse_date(rec.get("cancellation_date")),
                        coverage_amount=coverage_amount,
                        coverage_amount_str=coverage_amount_str,
                        status=rec.get("status"),
                        raw_payload=rec,
                    )
                    db.add(insurance)
                else:
                    existing.carrier_usdot = usdot
                    existing.insurance_carrier_name = rec.get("insurance_carrier_name")
                    existing.coverage_from = _parse_date(rec.get("coverage_from"))
                    existing.coverage_to = _parse_date(rec.get("coverage_to"))
                    existing.effective_date = _parse_date(rec.get("effective_date"))
                    existing.cancellation_date = _parse_date(
                        rec.get("cancellation_date")
                    )
                    existing.coverage_amount = coverage_amount
                    existing.coverage_amount_str = coverage_amount_str
                    existing.status = rec.get("status")
                    existing.raw_payload = rec
                    db.add(existing)

                await db.commit()
                upserted += 1
            except Exception as exc:
                logger.warning(
                    "socrata_insurance_upsert_failed",
                    client_id=client_id,
                    coverage_type=coverage_type,
                    error=str(exc),
                )

        await _upsert_sync_log(
            db,
            client_id=client_id,
            data_type=FmcsaDataType.insurance,
            status=FmcsaSyncStatus.success,
            record_count=upserted,
        )

        logger.info(
            "socrata_sync_insurance_done",
            client_id=client_id,
            records_found=records_found,
            records_upserted=upserted,
        )
        return {"records_found": records_found, "records_upserted": upserted}

    # ------------------------------------------------------------------
    # sync_all
    # ------------------------------------------------------------------

    async def sync_all(self, client_id: int, usdot: str, db: AsyncSession) -> dict:
        """Orchestrate sync_inspections -> sync_violations -> sync_crashes
        -> sync_carrier_profile -> sync_insurance.

        Each step runs sequentially. Errors in one step are caught so partial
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

        # Step 4: Carrier Profile
        try:
            result["carrier_profile"] = await self.sync_carrier_profile(
                client_id=client_id, usdot=usdot, db=db
            )
        except Exception as exc:
            logger.error(
                "socrata_sync_all_carrier_profile_error",
                client_id=client_id,
                error=str(exc),
            )
            result["carrier_profile"] = {"error": str(exc)}
            await _upsert_sync_log(
                db,
                client_id=client_id,
                data_type=FmcsaDataType.carrier_profile,
                status=FmcsaSyncStatus.failed,
                record_count=0,
                error_message=str(exc)[:1000],
            )

        # Step 5: Insurance
        try:
            result["insurance"] = await self.sync_insurance(
                client_id=client_id, usdot=usdot, db=db
            )
        except Exception as exc:
            logger.error(
                "socrata_sync_all_insurance_error",
                client_id=client_id,
                error=str(exc),
            )
            result["insurance"] = {"error": str(exc)}
            await _upsert_sync_log(
                db,
                client_id=client_id,
                data_type=FmcsaDataType.insurance,
                status=FmcsaSyncStatus.failed,
                record_count=0,
                error_message=str(exc)[:1000],
            )

        # Step 6: Link drivers and vehicles to inspections
        try:
            from src.services.inspection_linking_service import (
                link_inspections_for_client,
            )

            linking_result = await link_inspections_for_client(
                client_id=client_id, db=db
            )
            result["linking"] = linking_result
            logger.info(
                "inspection_linking_complete", client_id=client_id, **linking_result
            )
        except Exception as exc:
            logger.error(
                "inspection_linking_error", client_id=client_id, error=str(exc)
            )
            result["linking"] = {"error": str(exc)}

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
