"""FMCSA PSP (Pre-Employment Screening Program) provider.

Auth:   ``api-key: <token>`` header — obtain from https://psp.fmcsa.dot.gov
Flow:   POST /Records  (JSON array of driver request objects)
        → returns inspection/crash history immediately (synchronous)

API status codes:
    0 = Success   — full record returned
    1 = Failure   — no match found (driver not in FMCSA system)
    2 = Error     — validation/processing error; body contains RecordValidation
    4 = Partial   — partial record returned (treat same as success)

Config (env vars, all with APP_ prefix + __ nested delimiter):
    APP_FMCSA_PSP__API_KEY      — PSP API key from psp.fmcsa.dot.gov
    APP_FMCSA_PSP__API_BASE_URL — base URL (default: https://www.psp.fmcsa.dot.gov/PspRestService)
"""

from __future__ import annotations

import uuid

import httpx
import structlog

from src.db.models.driver import Driver
from src.services.psp_service.base import BasePSPService, PspOrderResult
from src.settings.settings import get_settings

logger = structlog.get_logger()

# OOS rate threshold (%) above which the result is flagged for review
OOS_RATE_REVIEW_THRESHOLD = 20.0

# FMCSA API response status codes
_STATUS_SUCCESS = 0
_STATUS_FAILURE = 1  # no match found
_STATUS_ERROR = 2
_STATUS_PARTIAL = 4


def _safe_int(value: object) -> int | None:
    """Coerce a value to int, returning None on failure."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: object) -> float | None:
    """Coerce a value to float, returning None on failure."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class FmcsaPSPService(BasePSPService):
    def __init__(self) -> None:
        settings = get_settings()
        self._api_key: str = settings.fmcsa_psp.api_key
        self._base_url: str = settings.fmcsa_psp.api_base_url.rstrip("/")

    def is_configured(self) -> bool:
        return bool(self._api_key)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def order_psp(self, driver: Driver, *, dot_number: str) -> PspOrderResult:
        """Query FMCSA PSP for a driver's inspection/crash history.

        Validates that first_name, last_name, date_of_birth, license_number,
        license_state, and dot_number are all present, then POSTs to the
        FMCSA PSP ``/Records`` endpoint. Returns a normalized
        ``PspOrderResult`` with aggregate stats populated immediately.

        Args:
            driver:     Driver model instance.
            dot_number: Carrier's USDOT number — required by the FMCSA API
                        to associate the query with the requesting motor carrier.
        """
        missing: list[str] = []
        if not driver.first_name:
            missing.append("first_name")
        if not driver.last_name:
            missing.append("last_name")
        if not driver.date_of_birth:
            missing.append("date_of_birth")
        if not driver.license_number:
            missing.append("license_number")
        if not driver.license_state:
            missing.append("license_state")
        if not dot_number:
            missing.append("dot_number")

        if missing:
            raise ValueError(
                f"The following fields are required for a PSP check: "
                f"{', '.join(missing)}"
            )

        if not self.is_configured():
            raise RuntimeError(
                "FMCSA PSP is not configured — APP_FMCSA_PSP__API_KEY is required."
            )

        data = await self._post_records(driver, dot_number=dot_number)
        return self._normalize_result(data)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _post_records(self, driver: Driver, *, dot_number: str) -> dict:
        """POST to ``/Records`` and return the first element of the response array.

        The FMCSA PSP API accepts a JSON array of driver request objects and
        returns a parallel JSON array of results. We always send exactly one
        driver, so we extract ``response[0]``.

        On HTTP error (non-200): raises ``ValueError`` with status + body.
        """
        dob_str = driver.date_of_birth.strftime("%m/%d/%Y")  # type: ignore[union-attr]
        license_state = (driver.license_state or "").upper()[:2]

        record: dict = {
            "authCode": "",
            "userIPAddress": "",
            "driverFirstName": driver.first_name,
            "driverLastName": driver.last_name,
            "driverDOB": dob_str,
            "motorCarrierId": "",
            "internalRefId": str(uuid.uuid4()),
            "driverConsent": True,
            "dotNumber": dot_number,
            "licenseQueries": [
                {
                    "dlNum": driver.license_number,
                    "dlFirstName": driver.first_name,
                    "dlLastName": driver.last_name,
                    "dlState": license_state,
                }
            ],
        }
        if driver.middle_name:
            record["driverMiddleName"] = driver.middle_name

        payload = [record]

        url = f"{self._base_url}/Records"
        headers = {
            "api-key": self._api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        logger.warning(
            "fmcsa_psp_request",
            driver_id=driver.id,
            license_state=license_state,
            dot_number=dot_number,
        )

        async with httpx.AsyncClient(timeout=30.0) as http_client:
            response = await http_client.post(url, headers=headers, json=payload)

            if response.status_code >= 400:
                logger.error(
                    "fmcsa_psp_http_error",
                    status_code=response.status_code,
                    response_body=response.text,
                )
                raise ValueError(
                    f"PSP provider returned an error (HTTP {response.status_code}). "
                    "Please verify driver information and try again."
                )

            raw_list = response.json()
            logger.warning(
                "fmcsa_psp_response_received",
                record_count=len(raw_list) if isinstance(raw_list, list) else None,
            )

            if not isinstance(raw_list, list) or not raw_list:
                raise ValueError(
                    "FMCSA PSP returned an unexpected response format "
                    f"(expected non-empty array, got: {type(raw_list).__name__})"
                )

            return raw_list[0]

    def _normalize_result(self, record: dict) -> PspOrderResult:
        """Map a single FMCSA PSP record to a provider-agnostic ``PspOrderResult``.

        Handles the three response variants:
          - status 0/4 (success/partial): full driver record with stats
          - status 1 (failure/not-found): empty record, all counts zero
          - status 2 (error): RecordValidation objects with validationIssues

        Determines "clear" vs "review" using crash count and OOS rate thresholds.
        """
        # ----------------------------------------------------------------
        # RecordValidation format — validation error (entire request cancelled)
        # This is a distinct response shape from the success/failure format.
        # ----------------------------------------------------------------
        record_validation: dict | None = record.get("RecordValidation")
        if record_validation is not None:
            issues: list[str] = []
            for issue in record_validation.get("validationIssues", []):
                msg = issue.get("statusDescription") or str(issue)
                issues.append(msg)
            detail = "; ".join(issues) if issues else "Unknown PSP validation error"
            logger.error("fmcsa_psp_validation_error", detail=detail)
            raise ValueError(
                "PSP request failed validation. "
                "Please verify driver license information and try again."
            )

        # The official API response wraps everything under driverInformationResponse
        driver_info: dict = record.get("driverInformationResponse") or {}
        api_status: int = driver_info.get("status", -1)

        # ----------------------------------------------------------------
        # Status 2 — API-level processing error
        # ----------------------------------------------------------------
        if api_status == _STATUS_ERROR:
            status_desc = driver_info.get("statusDescription") or "Unknown PSP error"
            status_detail = driver_info.get("statusDetail", "")
            logger.error(
                "fmcsa_psp_api_error",
                api_status=api_status,
                status_detail=status_detail,
                status_description=status_desc,
            )
            raise ValueError(
                "PSP provider returned a processing error. "
                "Please verify driver information and try again."
            )

        # ----------------------------------------------------------------
        # Status 1 — driver not found in FMCSA system
        # ----------------------------------------------------------------
        if api_status == _STATUS_FAILURE:
            logger.warning("fmcsa_psp_not_found", trans_key=driver_info.get("transKey"))
            return PspOrderResult(
                order_id=driver_info.get("transKey") or "not-found",
                status="not-found",
                raw=record,
            )

        # ----------------------------------------------------------------
        # Status 0 or 4 — success or partial record
        # ----------------------------------------------------------------
        if api_status not in (_STATUS_SUCCESS, _STATUS_PARTIAL):
            logger.error(
                "fmcsa_psp_unexpected_status",
                api_status=api_status,
                trans_key=driver_info.get("transKey"),
            )
            return PspOrderResult(
                order_id=driver_info.get("transKey") or "unknown",
                status="error",
                raw=record,
            )

        summary: dict = record.get("driverReportSummaryResponse") or {}
        violation_summary: list[dict] = record.get("inspectionViolationSummary") or []

        inspection_count = _safe_int(summary.get("numInspections"))
        crash_count = _safe_int(summary.get("numCrashes"))
        oos_rate = _safe_float(summary.get("driverOutOfServiceRate"))

        # Sum violation counts from the violation summary array
        violation_count: int | None = None
        if violation_summary:
            violation_count = sum(
                _safe_int(v.get("violationCount")) or 0 for v in violation_summary
            )

        report_url: str | None = record.get("authCodeURL")
        order_id: str = driver_info.get("transKey") or "fmcsa"
        auth_code: str | None = driver_info.get("authCode")

        # Determine status: "review" if crashes or high OOS rate, else "clear"
        has_crashes = crash_count is not None and crash_count > 0
        high_oos = oos_rate is not None and oos_rate > OOS_RATE_REVIEW_THRESHOLD
        result_status = "review" if (has_crashes or high_oos) else "clear"

        logger.warning(
            "fmcsa_psp_normalized",
            order_id=order_id,
            api_status=api_status,
            result_status=result_status,
            inspection_count=inspection_count,
            violation_count=violation_count,
            crash_count=crash_count,
            oos_rate=oos_rate,
        )

        raw = dict(record)
        if auth_code:
            raw["_authCode"] = auth_code

        return PspOrderResult(
            order_id=order_id,
            status=result_status,
            report_url=report_url,
            inspection_count=inspection_count,
            violation_count=violation_count,
            crash_count=crash_count,
            oos_rate=oos_rate,
            raw=raw,
        )
