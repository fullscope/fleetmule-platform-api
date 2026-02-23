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
        self._api_key: str = settings.FMCSA_CLEARINGHOUSE_API_KEY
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


# Module-level lazy singleton
_instance: ClearinghouseService | None = None


def get_clearinghouse_service() -> ClearinghouseService:
    global _instance
    if _instance is None:
        _instance = ClearinghouseService()
    return _instance
