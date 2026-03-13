"""TazWorks MVR provider — TazAPI Advanced (v1).

Auth:   JWT Bearer token — obtain from https://developer.tazworks.com/
Flow:   POST /v1/clients/{client-guid}/applicants
        → POST /v1/clients/{client-guid}/applicants/{applicant-guid}/licenses
        → POST /v1/clients/{client-guid}/orders
        → poll GET /v1/clients/{client-guid}/orders/{order-guid}/status
          or receive data postback (JSON) when order status changes.

IP allowlist: TazWorks restricts API access by IP — register the server's
egress IP in the TazWorks Developer Portal before using in production.

Config (env vars, all with APP_ prefix + __ nested delimiter):
    APP_TAZWORKS__API_TOKEN               — JWT bearer token
    APP_TAZWORKS__API_BASE_URL            — base URL (default: sandbox)
    APP_TAZWORKS__CLIENT_GUID             — CRA client GUID (in URL path for all endpoints)
    APP_TAZWORKS__CLIENT_PRODUCT_GUID     — MVR product GUID sent in order body
    APP_TAZWORKS__OPTIONAL_SEARCHES       — JSON list of search type strings to include
                                            (default: ["INSTANT_DRIVING"] for MVR).
                                            Required when product has no default searches.
    APP_TAZWORKS__MOTOR_VEHICLE_HISTORY   — MVR history window (default: THREE_YEARS).
                                            Valid: THREE_YEARS, FIVE_YEARS, SEVEN_YEARS, etc.

All three GUIDs are in the TazWorks Developer Portal.
"""

from __future__ import annotations

import httpx
import structlog

from src.db.models.driver import Driver
from src.services.mvr_service.base import BaseMVRService, MvrOrderResult
from src.settings.settings import get_settings

logger = structlog.get_logger()


class TazWorksMVRService(BaseMVRService):
    def __init__(self) -> None:
        settings = get_settings()
        self._api_token: str = settings.tazworks.api_token
        self._base_url: str = settings.tazworks.api_base_url.rstrip("/")
        self._client_guid: str = settings.tazworks.client_guid
        self._client_product_guid: str = settings.tazworks.client_product_guid
        self._optional_searches: list[str] = settings.tazworks.optional_searches
        self._motor_vehicle_history: str = settings.tazworks.motor_vehicle_history

    def is_configured(self) -> bool:
        return bool(self._api_token and self._client_guid and self._client_product_guid)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def order_mvr(
        self, driver: Driver, *, ssn: str | None = None
    ) -> MvrOrderResult:
        """Create an applicant, register their license, then submit the MVR order."""
        applicant_guid = await self._create_applicant(driver, ssn=ssn)
        await self._add_driver_license(applicant_guid, driver)
        order_guid = await self._submit_order(applicant_guid)
        return MvrOrderResult(order_id=order_guid, applicant_id=applicant_guid)

    async def get_order_status(self, order_id: str) -> dict:
        """Fetch current order status from TazWorks.

        Calls GET /v1/clients/{client-guid}/orders/{order-guid}/status.
        Returns the full status object including orderDetail.status and reportUrl.
        """
        return await self._request(
            "GET",
            f"/v1/clients/{self._client_guid}/orders/{order_id}/status",
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _request(
        self,
        method: str,
        path: str,
        body: dict | None = None,
    ) -> dict:
        """Make an authenticated JSON request to the TazWorks API."""
        if not self.is_configured():
            raise RuntimeError(
                "TazWorks is not configured — "
                "APP_TAZWORKS__API_TOKEN, APP_TAZWORKS__CLIENT_GUID, and "
                "APP_TAZWORKS__CLIENT_PRODUCT_GUID are all required."
            )

        url = f"{self._base_url}{path}"
        headers = {
            "Authorization": f"Bearer {self._api_token}",
            "Content-Type": "application/json",
        }

        logger.info("tazworks_request", method=method, path=path, body=body)

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.request(
                method,
                url,
                headers=headers,
                json=body if body and method.upper() != "GET" else None,
            )
            if response.status_code >= 400:
                logger.error(
                    "tazworks_api_error",
                    method=method,
                    path=path,
                    status_code=response.status_code,
                    response_body=response.text,
                    request_body=body,
                )
                # Parse TazWorks error for logging; raise a generic
                # message so internal details are never leaked to the client
                try:
                    err = response.json()
                    code = err.get("code", "UNKNOWN")
                except Exception:
                    code = "UNKNOWN"

                if code == "VALIDATION_EXCEPTION":
                    raise ValueError(
                        "MVR request rejected — please verify the driver's "
                        "license number and state are correct."
                    )
                raise ValueError(
                    "MVR provider returned an error. Please try again later."
                )
            data = response.json()
            logger.info("tazworks_response", method=method, path=path, response=data)
            return data

    async def _create_applicant(self, driver: Driver, *, ssn: str | None = None) -> str:
        """Create an applicant in TazWorks. Returns the applicantGuid.

        Endpoint: POST /v1/clients/{client-guid}/applicants
        Required fields: firstName, lastName
        """
        data: dict = {
            "firstName": driver.first_name,
            "lastName": driver.last_name,
        }
        if driver.middle_name:
            data["middleName"] = driver.middle_name
        if driver.date_of_birth:
            data["dateOfBirth"] = driver.date_of_birth.date().isoformat()
        if driver.email:
            data["email"] = driver.email
        if ssn:
            # TazWorks requires NNN-NN-NNNN format — only send valid 9-digit SSNs
            digits = ssn.replace("-", "").replace(" ", "")
            if len(digits) == 9 and digits.isdigit():
                data["ssn"] = f"{digits[:3]}-{digits[3:5]}-{digits[5:]}"
            else:
                logger.warning(
                    "tazworks_skipping_invalid_ssn",
                    ssn_length=len(digits),
                    reason="SSN is not 9 digits — omitting from applicant payload",
                )
        if driver.license_number:
            # TazWorks field name is "driverLicense" (not "licenseNumber")
            data["driverLicense"] = driver.license_number
        if driver.license_state:
            # TazWorks field name is "driverLicenseState" (not "licenseState")
            data["driverLicenseState"] = driver.license_state

        response = await self._request(
            "POST",
            f"/v1/clients/{self._client_guid}/applicants",
            data,
        )
        applicant_guid: str = response["applicantGuid"]
        logger.info("tazworks_created_applicant", applicant_guid=applicant_guid)
        return applicant_guid

    async def _add_driver_license(self, applicant_guid: str, driver: Driver) -> None:
        """Register a driver license on the applicant for INSTANT_DRIVER searches.

        Endpoint: POST /v1/clients/{client-guid}/applicants/{applicant-guid}/licenses
        The flat driverLicense/driverLicenseState fields on the applicant are
        profile metadata only — TazWorks requires licenses to be added via this
        endpoint for Instant Driving Record searches.
        """
        license_data: dict = {
            "licenseType": "INSTANT_DRIVER",
            "licenseNumber": driver.license_number,
            "stateOfIssue": driver.license_state,
        }
        if self._motor_vehicle_history:
            license_data["motorVehicleHistory"] = self._motor_vehicle_history

        response = await self._request(
            "POST",
            f"/v1/clients/{self._client_guid}/applicants/{applicant_guid}/licenses",
            license_data,
        )
        license_guid = response.get("licenseGuid", "unknown")
        logger.info(
            "tazworks_added_driver_license",
            applicant_guid=applicant_guid,
            license_guid=license_guid,
        )

    async def _submit_order(self, applicant_guid: str) -> str:
        """Submit an MVR order for an applicant. Returns the orderGuid.

        Endpoint: POST /v1/clients/{client-guid}/orders
        Response:  { "orderGuid": "...", "orderStatus": "New", ... }
        """
        order_body: dict = {
            "applicantGuid": applicant_guid,
            "clientProductGuid": self._client_product_guid,
            "certifyPermissiblePurpose": True,
        }
        if self._optional_searches:
            order_body["optionalSearches"] = self._optional_searches
        response = await self._request(
            "POST",
            f"/v1/clients/{self._client_guid}/orders",
            order_body,
        )
        order_guid: str = response["orderGuid"]
        logger.info("tazworks_submitted_order", order_guid=order_guid)
        return order_guid
