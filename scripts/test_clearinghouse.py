"""Quick local test of the Clearinghouse browser automation.

Run with: uv run python scripts/test_clearinghouse.py

Opens a visible browser so you can watch the Login.gov + Clearinghouse flow.
"""

import asyncio
import os
import sys

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Force non-headless so we can watch
os.environ.setdefault("APP_FMCSA_CLEARINGHOUSE_SERVICE_SETTINGS__HEADLESS", "false")
os.environ.setdefault("APP_FMCSA_CLEARINGHOUSE_SERVICE_SETTINGS__SLOW_MO", "100")


async def main():
    from src.services.clearinghouse_browser.service import (
        ClearinghouseCheckService,
        DriverInfo,
    )
    from fleetmule_core.models.driver import ClearinghouseQueryType

    service = ClearinghouseCheckService()

    if not service.is_configured():
        print("ERROR: Clearinghouse credentials not configured in .env")
        print("Need: APP_FMCSA_CLEARINGHOUSE__EMAIL, PASSWORD, TOTP_SECRET")
        sys.exit(1)

    print("Clearinghouse service configured OK")
    print("Starting browser automation (visible)...")

    # Test driver info — use a fake/test driver
    driver = DriverInfo(
        first_name="Test",
        last_name="Driver",
        dob_month="1",
        dob_day="15",
        dob_year="1985",
        cdl_number="D1234567",
        country="United States",
        state="CA",
    )

    print(f"Driver: {driver.first_name} {driver.last_name}")
    print(f"CDL: {driver.state} {driver.cdl_number}")
    print(f"Query type: limited")
    print()

    result = await service.run_check(
        driver,
        query_type=ClearinghouseQueryType.limited,
    )

    print()
    print("=" * 60)
    print(f"Success: {result.success}")
    print(f"Message: {result.message}")
    print(f"Submission status: {result.submission_status}")
    print(f"Result: {result.result}")
    if result.error:
        print(f"Error: {result.error}")
    if result.screenshot_path:
        print(f"Error screenshot uploaded: {result.screenshot_path}")
    if result.screenshot_bytes:
        # Save screenshot locally for quick inspection
        out_path = os.path.join(os.path.dirname(__file__), "clearinghouse_result.png")
        with open(out_path, "wb") as f:
            f.write(result.screenshot_bytes)
        print(f"Result screenshot saved: {out_path}")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
