"""
FMCSA Drug & Alcohol Clearinghouse API Integration Service
Handles queries for CDL driver drug/alcohol violation status.
Ported from old-fleetmule-platform server/clearinghouse.ts
"""

from __future__ import annotations

import time
from urllib.parse import quote

import httpx
import structlog

from src.settings.settings import get_settings

logger = structlog.get_logger()

CLEARINGHOUSE_API_BASE = "https://clearinghouse.fmcsa.dot.gov"


class ClearinghouseService:
    def __init__(self) -> None:
        settings = get_settings()
        self._api_key: str = settings.fmcsa_clearinghouse.api_key
        self._auth_token: str | None = None
        self._token_expiry: float = 0

    def is_configured(self) -> bool:
        return bool(self._api_key)

    async def authenticate(self) -> str:
        """Authenticate with the Clearinghouse API and cache the token."""
        if self._auth_token and time.time() < self._token_expiry:
            return self._auth_token

        if not self.is_configured():
            raise RuntimeError("FMCSA Clearinghouse API key not configured")

        logger.info("clearinghouse_authenticating")

        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{CLEARINGHOUSE_API_BASE}/api/Auth",
                json={"webKey": self._api_key},
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
            data = response.json()

        self._auth_token = data["token"]
        # Cache token with 60-second buffer before expiry
        self._token_expiry = time.time() + data["expiresIn"] - 60

        logger.info("clearinghouse_authenticated")
        return self._auth_token

    async def query_driver_status(
        self, license_number: str, license_state: str
    ) -> dict:
        """
        Query driver status by license number and state.
        Returns {"status": "not-prohibited" | "prohibited" | "not-found"}
        """
        if not self.is_configured():
            raise RuntimeError("FMCSA Clearinghouse API key not configured")

        token = await self.authenticate()
        state_upper = license_state.upper()[:2]
        encoded_license = quote(license_number)

        url = (
            f"{CLEARINGHOUSE_API_BASE}"
            f"/api/Driver/Status/ByNumber/{state_upper}/{encoded_license}"
        )

        logger.info(
            "clearinghouse_query",
            license_state=state_upper,
        )

        async with httpx.AsyncClient() as client:
            response = await client.get(
                url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
            )

            if response.status_code == 404:
                return {"status": "not-found"}

            response.raise_for_status()
            result = response.json()

        if result.get("prohibited"):
            status_val = "prohibited"
        else:
            status_val = "not-prohibited"

        return {"status": status_val}

    async def poll_pending_consents(self, db) -> int:
        """Poll drivers awaiting full-query consent and resolve results.

        Queries the REST API for each driver whose
        ``clearinghouse_submission_status`` is ``consent_requested``.
        A ``not-found`` response means the driver hasn't accepted yet — skip.
        Any other result means consent was accepted; update fields, upload
        a result document, log activity, and fire SMS + in-app notifications.

        Returns the number of drivers resolved.
        """
        from datetime import UTC, datetime

        from sqlmodel import select

        from src.db.models.candidate import CandidateActivity
        from src.db.models.driver import (
            ClearinghouseResult,
            ClearinghouseStatus,
            ClearinghouseSubmissionStatus,
            Driver,
        )
        from src.services.notification_service import notify_screening_complete
        from src.services.sms_service import get_sms_service

        if not self.is_configured():
            logger.info("clearinghouse_consent_poll_skipped_not_configured")
            return 0

        stmt = select(Driver).where(
            Driver.clearinghouse_submission_status
            == ClearinghouseSubmissionStatus.consent_requested,
            Driver.license_number.is_not(None),
            Driver.license_state.is_not(None),
        )
        result = await db.exec(stmt)
        pending = list(result.all())

        if not pending:
            return 0

        logger.info("clearinghouse_consent_poll_started", count=len(pending))
        sms_service = get_sms_service()
        updated = 0

        for driver in pending:
            try:
                api_result = await self.query_driver_status(
                    driver.license_number, driver.license_state
                )
                status = api_result["status"]

                if status == "not-found":
                    # Driver hasn't accepted consent yet — check again next poll
                    continue

                now = datetime.now(UTC)
                ch_result = (
                    ClearinghouseResult.not_prohibited
                    if status == "not-prohibited"
                    else ClearinghouseResult.prohibited
                )

                driver.clearinghouse_result = ch_result
                driver.clearinghouse_submission_status = (
                    ClearinghouseSubmissionStatus.completed
                )
                driver.clearinghouse_completed_at = now
                driver.clearinghouse_status = (
                    ClearinghouseStatus.not_prohibited
                    if ch_result == ClearinghouseResult.not_prohibited
                    else ClearinghouseStatus.prohibited
                )
                driver.clearinghouse_queried_at = now
                await driver.save(db)

                updated += 1
                logger.info(
                    "clearinghouse_consent_resolved",
                    driver_id=driver.id,
                    result=ch_result,
                )

                # Enqueue screenshot task to capture the completed query card.
                try:
                    from src.workers.tasks.clearinghouse_screenshot import (
                        take_clearinghouse_result_screenshot,
                    )

                    take_clearinghouse_result_screenshot.delay(driver.id)
                except Exception:
                    logger.warning(
                        "clearinghouse_screenshot_task_enqueue_failed",
                        driver_id=driver.id,
                        exc_info=True,
                    )

                activity = CandidateActivity(
                    driver_id=driver.id,
                    type="clearinghouse_consent_resolved",
                    description=f"Clearinghouse consent accepted — result: {status}",
                    metadata_={"result": ch_result, "method": "consent_poll"},
                )
                await activity.save(db)

                await notify_screening_complete(
                    client_id=driver.client_id,
                    candidate_id=driver.id,
                    candidate_name=f"{driver.first_name} {driver.last_name}",
                    screening_type="Clearinghouse",
                    passed=(status == "not-prohibited"),
                    db=db,
                )

                if sms_service.is_configured() and driver.phone:
                    sms_type = (
                        "clearinghouse_passed"
                        if status == "not-prohibited"
                        else "clearinghouse_failed"
                    )
                    await sms_service.send_hiring_sms(
                        driver,
                        sms_type,
                        {"candidateName": f"{driver.first_name} {driver.last_name}"},
                    )

            except Exception:
                logger.error(
                    "clearinghouse_consent_poll_error",
                    driver_id=driver.id,
                    exc_info=True,
                )

        return updated


# Module-level lazy singleton
_instance: ClearinghouseService | None = None


def get_clearinghouse_service() -> ClearinghouseService:
    global _instance
    if _instance is None:
        _instance = ClearinghouseService()
    return _instance
