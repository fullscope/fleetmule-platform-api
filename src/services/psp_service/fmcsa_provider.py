"""FMCSA PSP (Pre-Employment Screening Program) provider.

Auth:   Bearer API key — obtain from https://psp.fmcsa.dot.gov
Flow:   GET /api/v1/driver/psp?licenseNumber=...&licenseState=...&dateOfBirth=...
        → returns inspection/violation/crash history immediately (synchronous)

Note: The exact FMCSA PSP API endpoint paths will be refined once official API
documentation is confirmed. The placeholder endpoint path used here follows the
expected REST convention for the PSP portal API.

Config (env vars, all with APP_ prefix + __ nested delimiter):
    APP_FMCSA_PSP__API_KEY      — PSP API key from psp.fmcsa.dot.gov
    APP_FMCSA_PSP__API_BASE_URL — base URL (default: https://psp.fmcsa.dot.gov)
"""

from __future__ import annotations

import httpx
import structlog

from src.db.models.driver import Driver
from src.services.psp_service.base import BasePSPService, PspOrderResult
from src.settings.settings import get_settings

logger = structlog.get_logger()

# OOS rate threshold (%) above which the result is flagged for review
OOS_RATE_REVIEW_THRESHOLD = 20.0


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

    async def order_psp(self, driver: Driver) -> PspOrderResult:
        """Query FMCSA PSP for a driver's inspection/crash history.

        Validates that license_number and license_state are present, then
        queries the FMCSA PSP API synchronously. Returns a normalized
        ``PspOrderResult`` with aggregate stats populated immediately.
        """
        if not driver.license_number or not driver.license_state:
            raise ValueError(
                "Driver license number and state are required for PSP check"
            )

        if not self.is_configured():
            raise RuntimeError(
                "FMCSA PSP is not configured — "
                "APP_FMCSA_PSP__API_KEY is required."
            )

        data = await self._query_driver(driver)
        return self._normalize_result(data)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _query_driver(self, driver: Driver) -> dict:
        """Make an authenticated GET request to the FMCSA PSP API.

        Endpoint: GET /api/v1/driver/psp
        Params:   licenseNumber, licenseState, dateOfBirth (YYYY-MM-DD)

        Note: placeholder endpoint path — to be confirmed with FMCSA PSP API docs.
        """
        params: dict = {
            "licenseNumber": driver.license_number,
            "licenseState": (driver.license_state or "").upper()[:2],
        }
        if driver.date_of_birth:
            params["dateOfBirth"] = driver.date_of_birth.date().isoformat()

        url = f"{self._base_url}/api/v1/driver/psp"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
        }

        logger.info(
            "fmcsa_psp_request",
            license_state=params.get("licenseState"),
        )

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(url, headers=headers, params=params)

            if response.status_code == 404:
                logger.info("fmcsa_psp_not_found")
                return {"_status": "not-found"}

            if response.status_code >= 400:
                logger.error(
                    "fmcsa_psp_api_error",
                    status_code=response.status_code,
                    response_body=response.text,
                )
                try:
                    err = response.json()
                    detail = err.get("message") or err.get("detail") or "UNKNOWN"
                except Exception:
                    detail = "UNKNOWN"

                raise ValueError(
                    f"FMCSA PSP provider returned an error ({response.status_code}): "
                    f"{detail}. Please verify driver license information and try again."
                )

            data = response.json()
            logger.info(
                "fmcsa_psp_response",
                has_data=bool(data),
            )
            return data

    def _normalize_result(self, data: dict) -> PspOrderResult:
        """Map FMCSA PSP API response to a provider-agnostic ``PspOrderResult``.

        Handles both camelCase and snake_case field names for flexibility.
        Determines result status based on crash count and OOS rate thresholds.
        """
        if data.get("_status") == "not-found":
            return PspOrderResult(
                order_id="not-found",
                status="not-found",
                raw=data,
            )

        # Extract aggregate stats — support both camelCase and snake_case
        inspection_count: int | None = data.get("inspectionCount") or data.get(
            "inspection_count"
        )
        violation_count: int | None = data.get("violationCount") or data.get(
            "violation_count"
        )
        crash_count: int | None = data.get("crashCount") or data.get("crash_count")
        oos_rate: float | None = data.get("oosRate") or data.get("oos_rate")
        report_url: str | None = data.get("reportUrl") or data.get("report_url")
        order_id: str = data.get("orderId") or data.get("order_id") or "fmcsa"

        # Determine status: "review" if any red flags, otherwise "clear"
        has_crashes = crash_count is not None and crash_count > 0
        high_oos = oos_rate is not None and oos_rate > OOS_RATE_REVIEW_THRESHOLD
        status = "review" if (has_crashes or high_oos) else "clear"

        logger.info(
            "fmcsa_psp_normalized",
            status=status,
            inspection_count=inspection_count,
            violation_count=violation_count,
            crash_count=crash_count,
            oos_rate=oos_rate,
        )

        return PspOrderResult(
            order_id=order_id,
            status=status,
            report_url=report_url,
            inspection_count=inspection_count,
            violation_count=violation_count,
            crash_count=crash_count,
            oos_rate=oos_rate,
            raw=data,
        )
