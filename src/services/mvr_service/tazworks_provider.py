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

    async def get_order_report_pdf(self, order_id: str) -> bytes | None:
        """Fetch the completed MVR report as a PDF binary via a two-step flow.

        Step 1 — authenticated JSON request:
            GET {base_url}/v1/clients/{client_guid}/orders/{order_id}/resultsAsPdf
            Headers: Authorization: Bearer <token>, Accept: application/json
            Response: {"resultsUrl": "<signed-url>", "externalIdentifier": "..."}

        Step 2 — anonymous signed-URL fetch:
            GET <resultsUrl>  (URL carries auth via ``a=<token>`` query param)
            Headers: Accept: application/pdf
            Response: raw PDF bytes

        Returns ``None`` and logs a warning for any of:
        - Step-1 HTTP status >= 400
        - Step-1 response missing / empty ``resultsUrl``
        - Step-2 HTTP status >= 400
        - Step-2 body is not a PDF (Content-Type != application/pdf AND body
          does not start with the ``%PDF`` magic bytes)
        - Any network / JSON decode exception

        Never raises to the caller.
        """
        step1_path = f"/v1/clients/{self._client_guid}/orders/{order_id}/resultsAsPdf"
        step1_url = f"{self._base_url}{step1_path}"

        try:
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
                # ----------------------------------------------------------
                # Step 1: get the signed resultsUrl
                # ----------------------------------------------------------
                step1_headers = {
                    "Authorization": f"Bearer {self._api_token}",
                    "Accept": "application/json",
                }
                logger.info(
                    "tazworks_pdf_step1_request",
                    order_id=order_id,
                    path=step1_path,
                )
                step1_resp = await client.get(step1_url, headers=step1_headers)

                if step1_resp.status_code >= 400:
                    logger.error(
                        "tazworks_pdf_step1_error",
                        order_id=order_id,
                        status_code=step1_resp.status_code,
                    )
                    return None

                try:
                    step1_data = step1_resp.json()
                except ValueError:
                    logger.error(
                        "tazworks_pdf_step1_invalid_json",
                        order_id=order_id,
                    )
                    return None

                results_url: str = step1_data.get("resultsUrl", "") or ""
                if not results_url:
                    logger.warning(
                        "tazworks_pdf_step1_missing_results_url",
                        order_id=order_id,
                    )
                    return None

                # Log at debug level only — the URL contains a signed token
                logger.debug(
                    "tazworks_pdf_step1_ok",
                    order_id=order_id,
                    results_url_present=True,
                )

                # ----------------------------------------------------------
                # Step 2: fetch the signed PDF URL (no Authorization header)
                # ----------------------------------------------------------
                step2_headers = {"Accept": "application/pdf"}
                step2_resp = await client.get(results_url, headers=step2_headers)

                if step2_resp.status_code >= 400:
                    logger.error(
                        "tazworks_pdf_step2_error",
                        order_id=order_id,
                        status_code=step2_resp.status_code,
                    )
                    return None

                content_type: str = step2_resp.headers.get("content-type", "")
                body: bytes = step2_resp.content

                if "application/pdf" not in content_type and not body.startswith(
                    b"%PDF"
                ):
                    logger.warning(
                        "tazworks_pdf_step2_not_pdf",
                        order_id=order_id,
                        content_type=content_type,
                        body_prefix=body[:16],
                    )
                    return None

                logger.info(
                    "tazworks_pdf_fetched",
                    order_id=order_id,
                    size_bytes=len(body),
                )
                return body

        except (httpx.HTTPError, ValueError) as exc:
            logger.error(
                "tazworks_pdf_fetch_exception",
                order_id=order_id,
                error=str(exc),
            )
            return None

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
            data["dateOfBirth"] = driver.date_of_birth.isoformat()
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
