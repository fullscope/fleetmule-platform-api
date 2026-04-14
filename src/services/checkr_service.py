"""
Checkr API Integration Service
Handles MVR (Motor Vehicle Reports) and background screening.
Ported from old-fleetmule-platform server/checkr.ts
"""

from __future__ import annotations

import base64

import httpx
import structlog
from fleetmule_core.models.driver import Driver

from src.settings.settings import get_settings

logger = structlog.get_logger()

CHECKR_API_BASE = "https://api.checkr.com/v1"


class CheckrService:
    def __init__(self) -> None:
        settings = get_settings()
        self._api_key: str = settings.CHECKR_API_KEY

    def is_configured(self) -> bool:
        return bool(self._api_key)

    async def _request(
        self,
        method: str,
        endpoint: str,
        body: dict | None = None,
    ) -> dict:
        """Make an authenticated request to the Checkr API."""
        if not self.is_configured():
            raise RuntimeError("Checkr API key not configured")

        url = f"{CHECKR_API_BASE}{endpoint}"
        token = base64.b64encode(f"{self._api_key}:".encode()).decode()
        headers = {
            "Authorization": f"Basic {token}",
            "Content-Type": "application/json",
        }

        logger.info("checkr_request", method=method, endpoint=endpoint)

        async with httpx.AsyncClient() as client:
            response = await client.request(
                method,
                url,
                headers=headers,
                json=body if body and method != "GET" else None,
            )
            response.raise_for_status()
            return response.json()

    async def create_candidate(self, driver: Driver) -> str:
        """Create a candidate in Checkr. Returns the candidate ID."""
        data: dict = {
            "first_name": driver.first_name,
            "last_name": driver.last_name,
            "email": driver.email,
        }
        if driver.date_of_birth:
            data["dob"] = driver.date_of_birth.isoformat()
        if driver.license_number:
            data["driver_license_number"] = driver.license_number
        if driver.license_state:
            data["driver_license_state"] = driver.license_state

        candidate = await self._request("POST", "/candidates", data)
        return candidate["id"]

    async def _ensure_candidate_id(self, driver: Driver) -> str:
        """
        Reuse existing checkr_candidate_id or create a new candidate.
        Ensures driver license is attached to the Checkr candidate.
        """
        if driver.checkr_candidate_id:
            logger.info(
                "checkr_reusing_candidate", candidate_id=driver.checkr_candidate_id
            )
            return driver.checkr_candidate_id

        # Step 1: Create candidate
        candidate_id = await self.create_candidate(driver)
        logger.info("checkr_created_candidate", candidate_id=candidate_id)

        # Step 2: Create driver license if it wasn't included
        if driver.license_number and driver.license_state:
            candidate = await self._request("GET", f"/candidates/{candidate_id}")
            if not candidate.get("driver_license_number"):
                await self._request(
                    "POST",
                    "/driver_licenses",
                    {
                        "candidate_id": candidate_id,
                        "number": driver.license_number,
                        "state": driver.license_state,
                    },
                )

        return candidate_id

    async def _create_report(self, candidate_id: str, package: str) -> dict:
        """Create a Checkr report with the given package slug."""
        report = await self._request(
            "POST",
            "/reports",
            {
                "candidate_id": candidate_id,
                "package": package,
            },
        )
        logger.info("checkr_created_report", report_id=report["id"], package=package)
        return {
            "candidate_id": candidate_id,
            "report_id": report["id"],
        }

    async def initiate_mvr_check(self, driver: Driver) -> dict:
        """
        Initiate an MVR check for a driver.
        Uses the 'driver_standard' package (MVR + criminal).
        Returns {"candidate_id": ..., "report_id": ...}
        """
        candidate_id = await self._ensure_candidate_id(driver)
        return await self._create_report(candidate_id, "driver_standard")

    async def initiate_background_check(self, driver: Driver) -> dict:
        """
        Initiate a background check for a driver.
        Uses the 'tasker_standard' package (background screening).
        Returns {"candidate_id": ..., "report_id": ...}
        """
        candidate_id = await self._ensure_candidate_id(driver)
        return await self._create_report(candidate_id, "tasker_standard")

    async def get_report(self, report_id: str) -> dict:
        """Get a report by ID."""
        return await self._request("GET", f"/reports/{report_id}")


# Module-level lazy singleton
_instance: CheckrService | None = None


def get_checkr_service() -> CheckrService:
    global _instance
    if _instance is None:
        _instance = CheckrService()
    return _instance
