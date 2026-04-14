"""
FMCSA Clearinghouse check via Playwright.

Mirrors the 13-step workflow from the TypeScript reference project,
converted to async Python Playwright. The Clearinghouse has no public
API for conducting queries, so this browser-based Login.gov OAuth +
TOTP 2FA flow is the only path.

Steps:
  1. Open Clearinghouse and click "Log In" → redirect to Login.gov
  2. Fill email + password on Login.gov
  3. Submit the login form
  4. Handle 2FA method selection (pick "Authentication app" if multiple)
  5. Generate TOTP code, fill, and submit
  6. Handle Login.gov authorization confirmation page
  7. Wait for /CTPA redirect, then navigate to /Query/Add
  8. Employer Information — select employer, click Next
  9. Driver Information — fill driver details
 10. Click "Verify Driver Information"
 11. Confirmed driver page — click Next
 12. Query Type — select Full/Limited Query path, click Next
 13. Final submission page — click the real FMCSA submit action and capture
      submission/result state
"""

from __future__ import annotations

from dataclasses import dataclass

import pyotp
import structlog
from fleetmule_core.models.driver import (
    ClearinghouseQueryType,
    ClearinghouseResult,
    ClearinghouseSubmissionStatus,
)
from playwright.async_api import Page, async_playwright

from src.settings.settings import get_settings

logger = structlog.get_logger()

FMCSA_CLEARINGHOUSE_URL = "https://clearinghouse.fmcsa.dot.gov"
QUERY_ADD_URL = f"{FMCSA_CLEARINGHOUSE_URL}/Query/Add"
LOGIN_GOV_HOST = "secure.login.gov"
US_STATE_LABELS = {
    "AL": "Alabama",
    "AK": "Alaska",
    "AZ": "Arizona",
    "AR": "Arkansas",
    "CA": "California",
    "CO": "Colorado",
    "CT": "Connecticut",
    "DE": "Delaware",
    "FL": "Florida",
    "GA": "Georgia",
    "HI": "Hawaii",
    "ID": "Idaho",
    "IL": "Illinois",
    "IN": "Indiana",
    "IA": "Iowa",
    "KS": "Kansas",
    "KY": "Kentucky",
    "LA": "Louisiana",
    "ME": "Maine",
    "MD": "Maryland",
    "MA": "Massachusetts",
    "MI": "Michigan",
    "MN": "Minnesota",
    "MS": "Mississippi",
    "MO": "Missouri",
    "MT": "Montana",
    "NE": "Nebraska",
    "NV": "Nevada",
    "NH": "New Hampshire",
    "NJ": "New Jersey",
    "NM": "New Mexico",
    "NY": "New York",
    "NC": "North Carolina",
    "ND": "North Dakota",
    "OH": "Ohio",
    "OK": "Oklahoma",
    "OR": "Oregon",
    "PA": "Pennsylvania",
    "RI": "Rhode Island",
    "SC": "South Carolina",
    "SD": "South Dakota",
    "TN": "Tennessee",
    "TX": "Texas",
    "UT": "Utah",
    "VT": "Vermont",
    "VA": "Virginia",
    "WA": "Washington",
    "WV": "West Virginia",
    "WI": "Wisconsin",
    "WY": "Wyoming",
    "DC": "District of Columbia",
}


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------
@dataclass
class DriverInfo:
    """Driver data used by the Clearinghouse check wizard."""

    first_name: str
    last_name: str
    dob_month: str
    dob_day: str
    dob_year: str
    cdl_number: str
    state: str
    country: str = "United States"


@dataclass
class ClearinghouseCheckResult:
    success: bool
    message: str
    submission_status: str | None = None
    result: str | None = None
    screenshot_path: str | None = None
    error: str | None = None
    query_id: str | None = None  # UUID from /Query/Result/{uuid} link
    screenshot_bytes: bytes | None = None  # PNG of the query card element


@dataclass
class PendingQueryResult:
    """Result of checking a previously submitted full-query consent via browser."""

    query_id: str
    resolved: bool  # True if consent accepted and result available
    result: str | None  # ClearinghouseResult value or None
    screenshot_bytes: bytes | None


# ---------------------------------------------------------------------------
# Main service
# ---------------------------------------------------------------------------
class ClearinghouseCheckService:
    """Headless-browser check flow for FMCSA Clearinghouse queries."""

    def __init__(self) -> None:
        settings = get_settings()
        ch_creds = settings.fmcsa_clearinghouse
        self._email: str = ch_creds.email
        self._password: str = ch_creds.password
        self._totp_secret: str = ch_creds.totp_secret
        ch = settings.fmcsa_clearinghouse_service_settings
        self._headless: bool = ch.headless
        self._slow_mo: int = ch.slow_mo

    def is_configured(self) -> bool:
        return bool(self._email and self._password and self._totp_secret)

    async def run_check(
        self,
        driver: DriverInfo,
        *,
        query_type: ClearinghouseQueryType = ClearinghouseQueryType.full,
    ) -> ClearinghouseCheckResult:
        """Execute the Clearinghouse check workflow.

        Args:
            driver: Driver data for the query wizard.
            query_type: Which Clearinghouse query path to prepare.

        Returns a result dataclass; never raises — errors are captured in the
        result so callers can handle them gracefully.
        """
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(
                headless=self._headless,
                slow_mo=self._slow_mo,
            )
            context = await browser.new_context()
            page = await context.new_page()

            try:
                final_result = await self._execute_workflow(page, driver, query_type)

                return ClearinghouseCheckResult(
                    success=True,
                    message=final_result.message,
                    submission_status=final_result.submission_status,
                    result=final_result.result,
                    query_id=final_result.query_id,
                    screenshot_bytes=final_result.screenshot_bytes,
                )
            except Exception as exc:
                screenshot_path = await self._save_error_screenshot(page)
                logger.error(
                    "clearinghouse_check_failed",
                    error=str(exc),
                    url=page.url,
                )

                return ClearinghouseCheckResult(
                    success=False,
                    message="Clearinghouse check failed.",
                    error=str(exc),
                    screenshot_path=screenshot_path,
                )
            finally:
                await context.close()
                await browser.close()

    # -----------------------------------------------------------------------
    # Core workflow
    # -----------------------------------------------------------------------
    async def _execute_workflow(
        self,
        page: Page,
        driver: DriverInfo,
        query_type: ClearinghouseQueryType,
    ) -> ClearinghouseCheckResult:
        logger.info(
            "clearinghouse_check_starting",
            query_type=query_type,
        )

        # Step 1: Open Clearinghouse → click "Log In" → Login.gov redirect
        await self._initiate_login(page)

        # Step 2-3: Fill credentials and submit
        await self._fill_credentials_and_submit(page)

        # Step 4-5: Handle 2FA (method picker + TOTP code)
        await self._handle_two_factor_auth(page)

        # Step 6: Handle Login.gov authorization confirmation
        await self._handle_continue_page(page)

        # Step 7: Wait for /CTPA redirect, then navigate to /Query/Add
        await self._navigate_to_query_add(page)

        # Step 8: Employer Information — select employer, click Next
        await self._select_employer(page)

        # Step 9: Driver Information — fill form fields
        await self._fill_driver_information(page, driver)

        # Step 10: Click "Verify Driver Information"
        await self._verify_driver(page)

        # Step 11: Confirmed driver page — click Next
        await self._advance_past_verified_driver(page)

        # Step 12: Query Type — branch on full vs. limited query path
        await self._select_query_type(page, query_type)

        # Step 13: Click the real FMCSA submit button and capture the outcome.
        final_result = await self._submit_final_query(page, query_type)

        logger.info("clearinghouse_check_completed")
        return final_result

    # -----------------------------------------------------------------------
    # Step 1: Initiate login
    # -----------------------------------------------------------------------
    async def _initiate_login(self, page: Page) -> None:
        logger.info("clearinghouse_step_1", action="initiate_login")
        await page.goto(FMCSA_CLEARINGHOUSE_URL, wait_until="domcontentloaded")

        login_link = page.locator(
            'a:has-text("Log In"), a:has-text("Sign In"), button:has-text("Log In")'
        )
        try:
            await login_link.first.wait_for(state="visible", timeout=15_000)
            await login_link.first.click()
        except Exception:
            await page.goto("https://secure.login.gov/", wait_until="domcontentloaded")

        await page.wait_for_url(lambda url: LOGIN_GOV_HOST in url, timeout=30_000)
        await page.wait_for_load_state("networkidle")

    # -----------------------------------------------------------------------
    # Step 2-3: Fill credentials and submit
    # -----------------------------------------------------------------------
    async def _fill_credentials_and_submit(self, page: Page) -> None:
        logger.info("clearinghouse_step_2_3", action="fill_credentials")

        # Login.gov uses custom web components — type char-by-char to trigger
        # their internal event listeners properly.
        email_input = page.locator("#user_email")
        await email_input.wait_for(state="visible", timeout=30_000)
        await email_input.click()
        await email_input.fill("")
        await email_input.type(self._email, delay=50)

        password_input = page.locator('input[name="user\\[password\\]"]')
        await password_input.wait_for(state="visible", timeout=10_000)
        await password_input.click()
        await password_input.fill("")
        await password_input.type(self._password, delay=50)

        # Verify values landed in the inputs
        if not await email_input.input_value():
            raise RuntimeError("Email field is empty after fill")
        if not await password_input.input_value():
            raise RuntimeError("Password field is empty after fill")

        # Submit
        submit_btn = page.locator('#new_user button[type="submit"]')
        await submit_btn.wait_for(state="visible", timeout=10_000)
        await submit_btn.click()

        await page.wait_for_load_state("domcontentloaded")

    # -----------------------------------------------------------------------
    # Step 4-5: Two-factor authentication
    # -----------------------------------------------------------------------
    async def _handle_two_factor_auth(self, page: Page) -> None:
        logger.info("clearinghouse_step_4_5", action="two_factor_auth")

        otp_input = page.locator('input.one-time-code-input__input[type="text"]')
        auth_app_radio = page.locator("#two_factor_options_form_selection_auth_app")

        # Wait for either the OTP input (single method) or the method picker
        await otp_input.or_(auth_app_radio).first.wait_for(
            state="visible", timeout=30_000
        )

        # If we landed on the method picker, select Authentication app first
        if not await otp_input.is_visible():
            options_form = page.locator("#new_two_factor_login_options_form")
            if await options_form.is_visible():
                if not await auth_app_radio.is_checked():
                    await page.locator(
                        'label[for="two_factor_options_form_selection_auth_app"]'
                    ).click()

                continue_btn = options_form.locator(
                    'lg-submit-button button[type="submit"]'
                )
                await continue_btn.wait_for(state="visible", timeout=10_000)
                await continue_btn.click()
                await page.wait_for_load_state("domcontentloaded")

        # Now fill the TOTP code
        await page.wait_for_load_state("networkidle")
        await otp_input.wait_for(state="visible", timeout=20_000)

        totp = pyotp.TOTP(self._totp_secret)
        token = totp.now()

        await otp_input.click()
        await otp_input.fill("")
        await otp_input.type(token, delay=50)

        if not await otp_input.input_value():
            raise RuntimeError("2FA code field is empty after fill")

        otp_submit = page.locator('lg-submit-button button[type="submit"]')
        await otp_submit.wait_for(state="visible", timeout=10_000)
        await otp_submit.click()
        await page.wait_for_load_state("domcontentloaded")
        # Login.gov may redirect through several pages after 2FA — give it time
        await page.wait_for_timeout(2000)
        try:
            await page.wait_for_load_state("networkidle")
        except Exception:
            pass
        logger.info("clearinghouse_post_2fa_url", url=page.url)

    # -----------------------------------------------------------------------
    # Step 6: Login.gov authorization confirmation
    # -----------------------------------------------------------------------
    async def _handle_continue_page(self, page: Page, timeout_ms: int = 15_000) -> None:
        logger.info(
            "clearinghouse_step_6",
            action="authorization_confirmation",
            url=page.url,
        )

        # After 2FA, Login.gov may show an authorization/consent page before
        # redirecting to the Clearinghouse.  The URL varies — it may contain
        # "user_authorization_confirmation", "sign_up/completed", "openid_connect/authorize",
        # or something else entirely.  Instead of relying on URL matching,
        # wait for a recognizable action button to appear on the page.
        action_btn = page.locator(
            'button:has-text("Agree and continue"), '
            'button:has-text("Continue"), '
            'input[type="submit"][value*="Agree"], '
            'input[type="submit"][value*="Continue"], '
            'input[type="submit"][value*="Accept"], '
            'a:has-text("Agree and continue"), '
            'a:has-text("Continue"), '
            'a:has-text("Accept"), '
            "button.usa-button--big"
        )
        try:
            await action_btn.first.wait_for(state="visible", timeout=timeout_ms)
            btn_text = await action_btn.first.inner_text()
            logger.info(
                "clearinghouse_authorization_button_found",
                button_text=btn_text.strip(),
                url=page.url,
            )
            await action_btn.first.click()
            await page.wait_for_load_state("domcontentloaded")
            await page.wait_for_timeout(1000)
        except Exception:
            # No authorization page — we may have gone straight through
            logger.info("clearinghouse_no_authorization_page", url=page.url)
            pass

    # -----------------------------------------------------------------------
    # Step 7: Wait for /CTPA redirect, navigate to /Query/Add
    # -----------------------------------------------------------------------
    async def _navigate_to_query_add(self, page: Page) -> None:
        logger.info("clearinghouse_step_7", action="navigate_to_query_add")

        # After Login.gov auth, the site redirects through several URLs.
        # Wait for any clearinghouse.fmcsa.dot.gov URL (could be /CTPA, /Home, /Dashboard, etc.)
        try:
            await page.wait_for_url(
                lambda url: "clearinghouse.fmcsa.dot.gov" in url, timeout=30_000
            )
        except Exception:
            logger.warning("clearinghouse_redirect_missed", url=page.url)

        await page.wait_for_load_state("domcontentloaded")
        logger.info("clearinghouse_post_login_url", url=page.url)

        # Handle possible intermediate pages before navigating to /Query/Add:
        # - Role selection ("Select your role")
        # - Terms of Service / User Agreement
        # - Dashboard/landing page
        await self._handle_intermediate_pages(page)

        # Navigate to the query form
        await page.goto(QUERY_ADD_URL, wait_until="domcontentloaded")
        await page.wait_for_timeout(2000)  # Let JS frameworks render
        try:
            await page.wait_for_load_state("networkidle")
        except Exception:
            pass

        logger.info("clearinghouse_query_add_url", url=page.url)

        # If redirected back to Login.gov, handle and retry
        if LOGIN_GOV_HOST in page.url:
            await self._handle_continue_page(page)
            await page.goto(QUERY_ADD_URL, wait_until="domcontentloaded")
            await page.wait_for_timeout(2000)
            try:
                await page.wait_for_load_state("networkidle")
            except Exception:
                pass

        # If we were redirected away from /Query/Add (e.g. to /Home or /CTPA),
        # handle whatever page we landed on and retry
        if "/Query/Add" not in page.url:
            logger.warning(
                "clearinghouse_redirected_from_query_add",
                actual_url=page.url,
            )
            await self._handle_intermediate_pages(page)
            await page.goto(QUERY_ADD_URL, wait_until="domcontentloaded")
            await page.wait_for_timeout(2000)
            try:
                await page.wait_for_load_state("networkidle")
            except Exception:
                pass

    async def _handle_intermediate_pages(self, page: Page) -> None:
        """Handle pages that may appear between login and the query form.

        The Clearinghouse site may show:
        - Role selection page (Employer / C-TPA / Medical Review Officer)
        - Terms of Service / User Agreement acceptance
        - Dashboard / landing page with navigation required
        """
        await page.wait_for_load_state("domcontentloaded")
        url = page.url
        logger.info("clearinghouse_checking_intermediate", url=url)

        # Capture page content for debugging
        try:
            title = await page.title()
            logger.info("clearinghouse_page_title", title=title)
        except Exception:
            pass

        # Handle Terms of Service / User Agreement pages
        try:
            accept_btn = page.locator(
                'button:has-text("Accept"), '
                'button:has-text("I Accept"), '
                'button:has-text("I Agree"), '
                'a:has-text("Accept"), '
                'input[type="submit"][value*="Accept"]'
            )
            if await accept_btn.first.is_visible():
                logger.info("clearinghouse_accepting_terms")

                # Check the terms checkbox first if present
                terms_checkbox = page.locator(
                    'input[type="checkbox"][id*="agree"], '
                    'input[type="checkbox"][id*="terms"], '
                    'input[type="checkbox"][id*="Accept"]'
                )
                if await terms_checkbox.first.is_visible():
                    await terms_checkbox.first.check()

                await accept_btn.first.click()
                await page.wait_for_load_state("domcontentloaded")
                await page.wait_for_timeout(1000)
        except Exception:
            pass

        # Handle role selection page — pick "Employer" if available
        try:
            employer_role = page.locator(
                'a:has-text("Employer"), '
                'button:has-text("Employer"), '
                'label:has-text("Employer"), '
                "#employer-role, "
                '[data-role="employer"]'
            )
            if await employer_role.first.is_visible():
                logger.info("clearinghouse_selecting_employer_role")
                await employer_role.first.click()
                await page.wait_for_load_state("domcontentloaded")
                await page.wait_for_timeout(1000)
        except Exception:
            pass

        # Handle any "Continue" buttons on intermediate pages
        try:
            continue_btn = page.locator(
                'button:has-text("Continue"), '
                'a:has-text("Continue"), '
                'button:has-text("Proceed")'
            )
            if await continue_btn.first.is_visible():
                logger.info("clearinghouse_clicking_continue")
                await continue_btn.first.click()
                await page.wait_for_load_state("domcontentloaded")
                await page.wait_for_timeout(1000)
        except Exception:
            pass

    # -----------------------------------------------------------------------
    # Step 8: Employer Information
    # -----------------------------------------------------------------------
    async def _select_employer(self, page: Page) -> None:
        logger.info("clearinghouse_step_8", action="select_employer", url=page.url)

        # Take a diagnostic screenshot to see what page we're actually on
        try:
            title = await page.title()
            body_text = await page.locator("body").inner_text()
            # Log first 500 chars of page body for debugging
            logger.info(
                "clearinghouse_employer_page_state",
                title=title,
                url=page.url,
                body_preview=body_text[:500] if body_text else "(empty)",
            )
        except Exception as diag_err:
            logger.warning(
                "clearinghouse_employer_page_diag_failed", error=str(diag_err)
            )

        employer_select = page.locator("#EmployerId")
        try:
            await employer_select.wait_for(state="visible", timeout=30_000)
        except Exception as exc:
            # If EmployerId isn't found, try to diagnose what's on the page
            logger.error(
                "clearinghouse_employer_select_not_found",
                url=page.url,
                error=str(exc),
            )
            # Save a debug screenshot
            await self._save_error_screenshot(page)
            raise RuntimeError(
                f"Employer dropdown (#EmployerId) not found on page. "
                f"Current URL: {page.url}. "
                f"The page may have redirected or an intermediate page was not handled."
            ) from exc

        # Pick the first non-placeholder option
        first_option = page.locator('#EmployerId option[value]:not([value=""])').first
        await first_option.wait_for(state="attached", timeout=15_000)
        value = await first_option.get_attribute("value")
        if not value:
            raise RuntimeError("No selectable employer in dropdown")
        await employer_select.select_option(value)
        logger.info("clearinghouse_employer_selected", value=value)

        next_btn = page.locator("#NextButton")
        await next_btn.wait_for(state="visible", timeout=15_000)
        await next_btn.click()
        await page.wait_for_load_state("domcontentloaded")

    # -----------------------------------------------------------------------
    # Step 9: Driver Information
    # Selectors from clearinghouse.fmcsa.dot.gov/Query/Add wizard:
    #   #FirstName, #LastName
    #   #BirthDate_Month (select), #BirthDate_Day (number), #BirthDate_Year (number)
    #   #LicenseNumber
    #   #LicenseCountryCode (select: US/CA/MX)
    #   #LicenseStateCode   (select: e.g. US-CA)
    # -----------------------------------------------------------------------
    async def _fill_driver_information(self, page: Page, d: DriverInfo) -> None:
        logger.info(
            "clearinghouse_step_9",
            action="fill_driver_info",
            driver=f"{d.first_name} {d.last_name}",
        )

        await page.locator("#FirstName").wait_for(state="visible", timeout=15_000)
        await page.fill("#FirstName", d.first_name)
        await page.fill("#LastName", d.last_name)

        # Option values are plain ints ("1"–"12"), strip any leading zeros
        await page.select_option("#BirthDate_Month", str(int(d.dob_month)))
        await page.fill("#BirthDate_Day", str(int(d.dob_day)))
        await page.fill("#BirthDate_Year", d.dob_year)

        await page.fill("#LicenseNumber", d.cdl_number)
        await page.select_option("#LicenseCountryCode", label=d.country)

        # State dropdown refreshes after country selection
        await page.wait_for_timeout(500)
        await self._select_license_state(page, d.state)

    async def _select_license_state(self, page: Page, state: str) -> None:
        state_select = page.locator("#LicenseStateCode")
        raw_state = (state or "").strip()
        state_upper = raw_state.upper()
        state_code = state_upper.removeprefix("US-")
        state_label = US_STATE_LABELS.get(state_code, raw_state)
        candidates = [raw_state, state_upper, f"US-{state_code}", state_label]

        seen: set[str] = set()
        unique_candidates = [
            candidate
            for candidate in candidates
            if candidate and not (candidate in seen or seen.add(candidate))
        ]

        for candidate_value in unique_candidates:
            try:
                if candidate_value.startswith("US-"):
                    await page.select_option("#LicenseStateCode", value=candidate_value)
                elif len(candidate_value) == 2 and candidate_value.isalpha():
                    await page.select_option(
                        "#LicenseStateCode",
                        value=f"US-{candidate_value}",
                    )
                else:
                    await page.select_option("#LicenseStateCode", label=candidate_value)
                logger.info(
                    "clearinghouse_license_state_selected",
                    requested_state=raw_state,
                    selected_state=candidate_value,
                )
                return
            except Exception:
                continue

        options = await state_select.locator("option").evaluate_all(
            """opts => opts.map(opt => ({
                value: opt.value,
                label: (opt.textContent || "").trim()
            }))"""
        )
        raise RuntimeError(
            "Unable to select Clearinghouse license state "
            f"for input '{raw_state}'. Available options: {options}"
        )

    # -----------------------------------------------------------------------
    # Step 10: Verify Driver Information
    # -----------------------------------------------------------------------
    async def _verify_driver(self, page: Page) -> None:
        logger.info("clearinghouse_step_10", action="verify_driver")

        verify_btn = page.locator("#OtherButton")
        await verify_btn.wait_for(state="visible", timeout=15_000)
        await verify_btn.click()
        await page.wait_for_load_state("domcontentloaded")
        await self._raise_for_driver_info_mismatch(page)

    async def _raise_for_driver_info_mismatch(self, page: Page) -> None:
        warning_box = page.locator("#driver-information .warning-box")
        if not await warning_box.count():
            return

        if not await warning_box.first.is_visible():
            return

        warning_text = " ".join(
            line.strip()
            for line in (await warning_box.first.inner_text()).splitlines()
            if line.strip()
        )

        logger.warning(
            "clearinghouse_driver_info_mismatch",
            warning_text=warning_text,
            url=page.url,
        )
        raise RuntimeError(
            "Driver information does not match any entries in the Clearinghouse database. "
            "Please verify the driver's name, date of birth, and CDL number/state, then try again."
        )

    # -----------------------------------------------------------------------
    # Step 11: Confirmed driver — advance
    # -----------------------------------------------------------------------
    async def _advance_past_verified_driver(self, page: Page) -> None:
        logger.info("clearinghouse_step_11", action="advance_verified_driver")

        next_btn = page.locator("#NextButton")
        await next_btn.wait_for(state="visible", timeout=15_000)
        await next_btn.click()
        await page.wait_for_load_state("domcontentloaded")

    # -----------------------------------------------------------------------
    # Step 12: Query Type selection
    # -----------------------------------------------------------------------
    async def _select_query_type(
        self,
        page: Page,
        query_type: ClearinghouseQueryType,
    ) -> None:
        logger.info(
            "clearinghouse_step_12",
            action="select_query_type",
            query_type=query_type,
        )

        # Radio buttons are CSS-hidden; click labels instead
        await page.locator(
            'label[for="QueryType-Full"], label[for="QueryType-Limited"]'
        ).first.wait_for(state="visible", timeout=15_000)
        if query_type == ClearinghouseQueryType.full:
            await page.click('label[for="QueryType-Full"]')
            await page.locator('label[for="PreEmployment-True"]').wait_for(
                state="visible", timeout=15_000
            )
            await page.click('label[for="PreEmployment-True"]')
        else:
            # "Limited" is the default-selected radio, so clicking its label may not
            # fire a change event.  Click "Full" first to guarantee a state change,
            # then click "Limited" — this reliably triggers the JS that reveals the
            # .show-on-select consent section.
            await page.click('label[for="QueryType-Full"]')
            await page.click('label[for="QueryType-Limited"]')
            # The consent checkbox is CSS-hidden inside .show-on-select; click its
            # label instead of the input, and fall back to force=True if necessary.
            consent_label = page.locator('label[for="ConsentObtained"]')
            await consent_label.wait_for(state="visible", timeout=15_000)
            consent_checkbox = page.locator("#ConsentObtained")
            if not await consent_checkbox.is_checked():
                try:
                    await consent_label.click()
                except Exception:
                    await consent_checkbox.check(force=True)

        next_btn = page.locator("#NextButton")
        await next_btn.wait_for(state="visible", timeout=15_000)
        await next_btn.click()
        await page.wait_for_load_state("domcontentloaded")

    # -----------------------------------------------------------------------
    # Step 13: Final submission page
    # -----------------------------------------------------------------------
    async def _submit_final_query(
        self,
        page: Page,
        query_type: ClearinghouseQueryType,
    ) -> ClearinghouseCheckResult:
        button_text = (
            "Send Consent Request"
            if query_type == ClearinghouseQueryType.full
            else "Conduct Query"
        )

        submit_btn = page.locator("#OtherButton")
        await submit_btn.wait_for(state="visible", timeout=15_000)
        await submit_btn.click()
        await page.wait_for_load_state("domcontentloaded")
        try:
            await page.wait_for_load_state("networkidle")
        except Exception:
            pass

        logger.info(
            "clearinghouse_step_13_submitted",
            action="submit_final_query",
            query_type=query_type,
            button_selector="#OtherButton",
            button_text=button_text,
            url=page.url,
        )

        if query_type == ClearinghouseQueryType.full:
            # Full query: navigate to /Query list to get the pending-consent card.
            # No result yet — driver must still accept consent.
            query_id = await self._extract_query_id_from_list(page)
            # Screenshot the pending card (page is already at /Query after extract).
            card_screenshot = await self._screenshot_first_card(page)
            return ClearinghouseCheckResult(
                success=True,
                message="Full query consent request sent.",
                submission_status=ClearinghouseSubmissionStatus.consent_requested.value,
                result=ClearinghouseResult.pending.value,
                query_id=query_id,
                screenshot_bytes=card_screenshot,
            )

        # Limited query: result is shown immediately on the "Query Complete" page.
        # Extract the result text before navigating away.
        scraped_result = await self._extract_limited_query_result(page)

        # Navigate to /Query list to get the query UUID, then screenshot the card
        # (consistent with the full query flow).
        query_id = await self._extract_query_id_from_list(page)
        card_screenshot = await self._screenshot_first_card(page)

        if scraped_result is None:
            return ClearinghouseCheckResult(
                success=True,
                message="Limited query submitted.",
                submission_status=ClearinghouseSubmissionStatus.limited_query_submitted.value,
                result=ClearinghouseResult.pending.value,
                query_id=query_id,
                screenshot_bytes=card_screenshot,
            )

        return ClearinghouseCheckResult(
            success=True,
            message="Limited query completed.",
            submission_status=ClearinghouseSubmissionStatus.completed.value,
            result=scraped_result,
            query_id=query_id,
            screenshot_bytes=card_screenshot,
        )

    async def _extract_limited_query_result(self, page: Page) -> str | None:
        """Scrape the 'Query Complete' page for the normalized result string.

        The FMCSA result page uses headings like:
            "Result: Driver Not Prohibited"
            "Result: Driver Prohibited"
        and body text "driver not found" for unknown drivers.
        """
        try:
            content = await page.locator("#content-body").inner_text()
        except Exception:
            return None
        normalized = " ".join(content.split()).lower()

        if "driver not prohibited" in normalized:
            return ClearinghouseResult.not_prohibited.value
        if "driver prohibited" in normalized:
            return ClearinghouseResult.prohibited.value
        if "driver not found" in normalized:
            return ClearinghouseResult.not_found.value
        return None

    # -----------------------------------------------------------------------
    # Query list — navigate to /Query and extract the UUID of the most
    # recently submitted query from the first card in the list.
    # -----------------------------------------------------------------------
    async def _extract_query_id_from_list(self, page: Page) -> str | None:
        """Navigate to /Query, return the UUID from the most recent query card.

        Returns None on any failure — callers treat it as optional.
        """
        try:
            await page.goto(
                f"{FMCSA_CLEARINGHOUSE_URL}/Query",
                wait_until="domcontentloaded",
            )
            await page.wait_for_load_state("networkidle")

            # The most recently submitted query is always first in the list.
            # Cards live inside #card-list; use the specific selector to avoid
            # matching unrelated .card elements elsewhere on the page.
            first_card = page.locator("#card-list .card").first
            await first_card.wait_for(state="visible", timeout=15_000)

            details_link = first_card.locator('a[href*="/Query/Result/"]')
            if not await details_link.count():
                return None

            href = await details_link.first.get_attribute("href") or ""
            query_id = href.split("/Query/Result/")[-1].strip() or None

            logger.info("clearinghouse_query_id_extracted", query_id=query_id)
            return query_id

        except Exception as exc:
            logger.warning("clearinghouse_query_id_extract_failed", error=str(exc))
            return None

    async def _screenshot_first_card(self, page: Page) -> bytes | None:
        """Screenshot the first query card on the /Query list page.

        The page must already be at /Query when this is called (i.e. after
        ``_extract_query_id_from_list`` returns).
        """
        try:
            first_card = page.locator("#card-list .card").first
            await first_card.wait_for(state="visible", timeout=10_000)
            return await first_card.screenshot(type="png")
        except Exception as exc:
            logger.warning("clearinghouse_card_screenshot_failed", error=str(exc))
            return None

    async def check_pending_queries(
        self, query_ids: list[str]
    ) -> list[PendingQueryResult]:
        """Check the status of previously submitted full-query consents.

        Launches a single Playwright session, logs in once, navigates to the
        /Query list page, and inspects each card.  This is far more efficient
        than visiting each /Query/Result/{id} individually.

        On the /Query list page each card is a ``<div class="card">`` (or
        ``<div class="card warning">`` for pending-consent queries).  Key
        selectors derived from the live FMCSA HTML:

        * Card has ``warning`` CSS class → consent still pending.
        * ``<h6 class="h-detail-list">Query Result: Driver Not Prohibited</h6>``
          appears only on resolved cards.
        * The query UUID appears **only** in the "View Query Details" link::

              <a class="blue-button" href="/Query/Result/{uuid}">View Query Details</a>

          so we locate cards via ``a[href$="/Query/Result/{uuid}"]``.

        * Pagination uses a ``#PageNumber`` ``<select>`` (25 cards per page).
          We only need to worry about pending cards which sort to the top.

        Args:
            query_ids: List of Clearinghouse query UUIDs to check.

        Returns:
            List of PendingQueryResult — one entry per query_id.
        """
        results: list[PendingQueryResult] = []

        if not query_ids:
            return results

        async with async_playwright() as pw:
            browser = await pw.chromium.launch(
                headless=self._headless,
                slow_mo=self._slow_mo,
            )
            context = await browser.new_context()
            page = await context.new_page()

            try:
                # Log in once for the whole batch
                await self._initiate_login(page)
                await self._fill_credentials_and_submit(page)
                await self._handle_two_factor_auth(page)
                await self._handle_continue_page(page)

                # Wait for clearinghouse redirect after Login.gov authorization
                try:
                    await page.wait_for_url(
                        lambda url: FMCSA_CLEARINGHOUSE_URL in url,
                        timeout=30_000,
                    )
                except Exception:
                    logger.warning(
                        "clearinghouse_pending_queries_redirect_missed", url=page.url
                    )
                await page.wait_for_load_state("domcontentloaded")

                # Navigate to /Query list page
                await page.goto(
                    f"{FMCSA_CLEARINGHOUSE_URL}/Query",
                    wait_until="domcontentloaded",
                )
                try:
                    await page.wait_for_load_state("networkidle")
                except Exception:
                    pass

                # Wait for the card list to render
                await page.locator("#card-list").wait_for(
                    state="visible", timeout=15_000
                )

                logger.info(
                    "clearinghouse_pending_queries_page_loaded",
                    url=page.url,
                    count=len(query_ids),
                )

                for query_id in query_ids:
                    try:
                        pending_result = await self._check_single_pending_query(
                            page, query_id
                        )
                        results.append(pending_result)
                    except Exception as exc:
                        logger.error(
                            "clearinghouse_pending_query_check_failed",
                            query_id=query_id,
                            error=str(exc),
                            exc_info=True,
                        )
                        results.append(
                            PendingQueryResult(
                                query_id=query_id,
                                resolved=False,
                                result=None,
                                screenshot_bytes=None,
                            )
                        )

            except Exception as exc:
                logger.error(
                    "clearinghouse_pending_queries_session_failed",
                    error=str(exc),
                    exc_info=True,
                )
                # Return not-resolved entries for any query_ids not yet processed
                processed_ids = {r.query_id for r in results}
                for query_id in query_ids:
                    if query_id not in processed_ids:
                        results.append(
                            PendingQueryResult(
                                query_id=query_id,
                                resolved=False,
                                result=None,
                                screenshot_bytes=None,
                            )
                        )
            finally:
                await context.close()
                await browser.close()

        resolved_count = sum(1 for r in results if r.resolved)
        logger.info(
            "clearinghouse_pending_queries_complete",
            total=len(query_ids),
            resolved=resolved_count,
            still_pending=len(results) - resolved_count,
        )
        return results

    async def _check_single_pending_query(
        self, page: Page, query_id: str
    ) -> PendingQueryResult:
        """Check a single query_id for consent resolution on the /Query list page.

        The page must already be at /Query when this is called.

        Real FMCSA card structure (pending consent)::

            <div class="card warning">
                <h4>DRIVER NAME (CDL)</h4>
                <div class="record-id">...</div>
                <h5>Employer Conducting Query: ...</h5>
                <ul class="h-detail-list">
                    <li><label>Query Status:</label> Pending driver consent (...)</li>
                </ul>
                ...
                <div class="action-buttons">
                    <a class="blue-button" href="/Query/Result/{uuid}">View Query Details</a>
                    <a class="blue-button modalLink" href="/Query/Delete?queryId={uuid}">Cancel Query</a>
                </div>
            </div>

        Completed card (no ``warning`` class, has result heading)::

            <div class="card ">
                ...
                <h6 class="h-detail-list">
                    Query Result: Driver Not Prohibited
                </h6>
                <ul class="h-detail-list">
                    <li><label>Query Status:</label> Completed (...)</li>
                </ul>
                ...
            </div>
        """
        logger.info("clearinghouse_checking_pending_query", query_id=query_id)

        # Locate the card by the UUID in the "View Query Details" href.
        # The UUID only appears in the <a> href, not as visible text.
        card = page.locator(
            f'#card-list .card:has(a[href$="/Query/Result/{query_id}"])'
        ).first

        if not await card.count():
            # Card not found on current page — might be paginated off.
            # Try navigating to the detail page as a fallback.
            logger.info(
                "clearinghouse_pending_query_card_not_found_on_list",
                query_id=query_id,
            )
            return await self._check_pending_query_via_detail_page(page, query_id)

        await card.wait_for(state="visible", timeout=10_000)

        # Check if the card has the "warning" class → still pending consent
        card_classes = await card.get_attribute("class") or ""
        is_warning = "warning" in card_classes

        if is_warning:
            # Still pending — extract query status text for logging
            try:
                status_text = await card.locator(
                    'ul.h-detail-list li:has(label:text("Query Status:"))'
                ).first.inner_text()
            except Exception:
                status_text = "unknown"

            logger.info(
                "clearinghouse_pending_query_still_pending",
                query_id=query_id,
                status=status_text.strip(),
            )
            return PendingQueryResult(
                query_id=query_id,
                resolved=False,
                result=None,
                screenshot_bytes=None,
            )

        # Card is NOT warning → consent was accepted, extract result.
        # Result appears in: <h6 class="h-detail-list">Query Result: Driver Not Prohibited</h6>
        scraped_result: str | None = None
        try:
            result_heading = card.locator("h6.h-detail-list")
            if await result_heading.count():
                result_text = await result_heading.first.inner_text()
                normalized = result_text.strip().lower()
                if "not prohibited" in normalized:
                    scraped_result = ClearinghouseResult.not_prohibited.value
                elif "prohibited" in normalized:
                    scraped_result = ClearinghouseResult.prohibited.value
                elif "not found" in normalized:
                    scraped_result = ClearinghouseResult.not_found.value
                logger.info(
                    "clearinghouse_pending_query_result_from_card",
                    query_id=query_id,
                    raw_text=result_text.strip(),
                    parsed_result=scraped_result,
                )
        except Exception as exc:
            logger.warning(
                "clearinghouse_pending_query_result_extract_failed",
                query_id=query_id,
                error=str(exc),
            )

        # If we couldn't get it from h6, try the detail-list inside the gray box:
        # <li><label>Query Result:</label> Driver Not Prohibited</li>
        if scraped_result is None:
            try:
                result_li = card.locator('li:has(label:text("Query Result:"))').first
                if await result_li.count():
                    li_text = await result_li.inner_text()
                    normalized = li_text.strip().lower()
                    if "not prohibited" in normalized:
                        scraped_result = ClearinghouseResult.not_prohibited.value
                    elif "prohibited" in normalized:
                        scraped_result = ClearinghouseResult.prohibited.value
                    elif "not found" in normalized:
                        scraped_result = ClearinghouseResult.not_found.value
            except Exception:
                pass

        # Screenshot the resolved card
        screenshot_bytes: bytes | None = None
        try:
            screenshot_bytes = await card.screenshot(type="png")
            logger.info(
                "clearinghouse_pending_query_card_screenshot_taken",
                query_id=query_id,
            )
        except Exception as exc:
            logger.warning(
                "clearinghouse_pending_query_card_screenshot_failed",
                query_id=query_id,
                error=str(exc),
            )

        logger.info(
            "clearinghouse_pending_query_resolved",
            query_id=query_id,
            result=scraped_result,
        )

        return PendingQueryResult(
            query_id=query_id,
            resolved=True,
            result=scraped_result,
            screenshot_bytes=screenshot_bytes,
        )

    async def _check_pending_query_via_detail_page(
        self, page: Page, query_id: str
    ) -> PendingQueryResult:
        """Fallback: check a query by navigating to its /Query/Result/{id} detail page.

        Used when the card is not visible on the /Query list page (e.g. paginated
        off or filtered out).  The detail page for a pending query shows
        ``Query Status: Pending driver consent`` and has no result heading.
        A completed query shows ``Query Result: Driver Not Prohibited`` etc.
        """
        result_url = f"{FMCSA_CLEARINGHOUSE_URL}/Query/Result/{query_id}"
        logger.info(
            "clearinghouse_checking_pending_query_via_detail",
            query_id=query_id,
            url=result_url,
        )

        await page.goto(result_url, wait_until="domcontentloaded")
        try:
            await page.wait_for_load_state("networkidle")
        except Exception:
            pass

        # On the detail page, the structure is inside #content-body:
        #   <label>Query Status:</label> Pending driver consent (...)
        #   OR for completed:
        #   <h6 class="h-detail-list">Query Result: Driver Not Prohibited</h6>
        #   <label>Query Status:</label> Completed (...)
        scraped_result: str | None = None
        try:
            content = await page.locator("#content-body").inner_text()
            normalized = " ".join(content.split()).lower()

            if "driver not prohibited" in normalized:
                scraped_result = ClearinghouseResult.not_prohibited.value
            elif "driver prohibited" in normalized:
                scraped_result = ClearinghouseResult.prohibited.value
            elif "driver not found" in normalized:
                scraped_result = ClearinghouseResult.not_found.value
        except Exception:
            pass

        if scraped_result is not None:
            logger.info(
                "clearinghouse_pending_query_resolved_via_detail",
                query_id=query_id,
                result=scraped_result,
            )

            # Navigate back to /Query to screenshot the card
            screenshot_bytes: bytes | None = None
            try:
                await page.goto(
                    f"{FMCSA_CLEARINGHOUSE_URL}/Query",
                    wait_until="domcontentloaded",
                )
                await page.wait_for_load_state("networkidle")
                card = page.locator(
                    f'#card-list .card:has(a[href$="/Query/Result/{query_id}"])'
                ).first
                if await card.count():
                    await card.wait_for(state="visible", timeout=10_000)
                    screenshot_bytes = await card.screenshot(type="png")
            except Exception as exc:
                logger.warning(
                    "clearinghouse_pending_query_card_screenshot_failed",
                    query_id=query_id,
                    error=str(exc),
                )

            return PendingQueryResult(
                query_id=query_id,
                resolved=True,
                result=scraped_result,
                screenshot_bytes=screenshot_bytes,
            )

        # Not resolved — log the status we found
        try:
            status_text = await page.locator(
                'li:has(label:text("Query Status:"))'
            ).first.inner_text()
            logger.info(
                "clearinghouse_pending_query_still_pending_via_detail",
                query_id=query_id,
                status=status_text.strip(),
            )
        except Exception:
            logger.info(
                "clearinghouse_pending_query_status_unknown",
                query_id=query_id,
                page_url=page.url,
            )

        # Navigate back to /Query for next iteration
        try:
            await page.goto(
                f"{FMCSA_CLEARINGHOUSE_URL}/Query",
                wait_until="domcontentloaded",
            )
            await page.wait_for_load_state("networkidle")
        except Exception:
            pass

        return PendingQueryResult(
            query_id=query_id,
            resolved=False,
            result=None,
            screenshot_bytes=None,
        )

    async def screenshot_query_card(self, query_id: str) -> bytes | None:
        """Login to Clearinghouse and screenshot the card matching ``query_id``.

        Used by the Celery task to capture the updated card after the driver
        accepts consent (at which point it shows the result instead of pending).
        Returns PNG bytes, or None on any failure.
        """
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(
                headless=self._headless,
                slow_mo=self._slow_mo,
            )
            context = await browser.new_context()
            page = await context.new_page()
            try:
                await self._initiate_login(page)
                await self._fill_credentials_and_submit(page)
                await self._handle_two_factor_auth(page)
                await self._handle_continue_page(page)

                # Wait for clearinghouse redirect after Login.gov authorization.
                await page.wait_for_url(
                    lambda url: FMCSA_CLEARINGHOUSE_URL in url,
                    timeout=30_000,
                )
                await page.wait_for_load_state("networkidle")

                await page.goto(
                    f"{FMCSA_CLEARINGHOUSE_URL}/Query",
                    wait_until="domcontentloaded",
                )
                await page.wait_for_load_state("networkidle")

                # Find the card by the UUID in the "View Query Details" href.
                # The UUID doesn't appear as visible text — only in the <a> href.
                card = page.locator(
                    f'#card-list .card:has(a[href$="/Query/Result/{query_id}"])'
                ).first
                await card.wait_for(state="visible", timeout=15_000)
                screenshot_bytes = await card.screenshot(type="png")
                logger.info(
                    "clearinghouse_query_card_screenshot_taken", query_id=query_id
                )
                return screenshot_bytes

            except Exception as exc:
                logger.error(
                    "clearinghouse_query_card_screenshot_failed",
                    query_id=query_id,
                    error=str(exc),
                )
                return None
            finally:
                await context.close()
                await browser.close()

    # -----------------------------------------------------------------------
    # Utilities
    # -----------------------------------------------------------------------
    @staticmethod
    async def _save_error_screenshot(
        page: Page,
        client_id: int | None = None,
        driver_id: int | None = None,
    ) -> str | None:
        """Take an error screenshot and upload to S3 for debugging."""
        try:
            screenshot_bytes = await page.screenshot(full_page=True, type="png")
            from datetime import UTC, datetime

            from fleetmule_core.integrations.s3 import get_s3_service

            timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
            if client_id and driver_id:
                s3_key = f"clients/{client_id}/drivers/{driver_id}/clearinghouse/errors/error_{timestamp}.png"
            else:
                s3_key = f"clearinghouse/errors/error_{timestamp}.png"
            get_s3_service().upload_file(screenshot_bytes, s3_key, "image/png")
            logger.info("clearinghouse_error_screenshot_uploaded", s3_key=s3_key)
            return s3_key
        except Exception:
            logger.warning("clearinghouse_error_screenshot_failed", exc_info=True)
            return None
