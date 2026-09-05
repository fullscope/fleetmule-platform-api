#!/usr/bin/env python3
"""Prepare an AccuSource-ready hiring candidate for local smoke tests.

Usage (from fleetmule-platform-api, with Postgres up)::

    uv run python scripts/prepare_accusource_smoke_candidate.py
    uv run python scripts/prepare_accusource_smoke_candidate.py --candidate-id 110

Sets DL / DOB / address / SSN / drug+FCRA consents, completes prior pipeline
screening steps so Drug Test is unlocked, and sets carrier drug provider to
AccuSource.

Also add this carrier's AccuSource Client ID / Client Secret under
Settings → Integrations → Credentials (portal name ``accusource``).
Env ``APP_ACCUSOURCE__CLIENT_ID`` / ``CLIENT_SECRET`` are unused.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import UTC, date, datetime
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[1]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from fleetmule_core.db.session import AsyncSessionPool  # noqa: E402
from fleetmule_core.models.carrier import Carrier  # noqa: E402
from fleetmule_core.models.driver import (  # noqa: E402
    ApplicationConsentStatus,
    ApplicationStatus,
    Driver,
    LifecycleStage,
)
from fleetmule_core.models.driver_application import DriverApplication  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402
from sqlmodel import select  # noqa: E402


async def _ensure_application(db: AsyncSession, driver: Driver) -> DriverApplication:
    result = await db.execute(
        select(DriverApplication).where(DriverApplication.driver_id == driver.id)
    )
    app = result.scalar_one_or_none()
    if app is None:
        app = DriverApplication(
            driver_id=driver.id,
            first_name=driver.first_name,
            last_name=driver.last_name,
        )
        db.add(app)
        await db.flush()
    return app


async def prepare(
    *,
    client_id: int,
    candidate_id: int | None,
) -> Driver:
    async with AsyncSessionPool() as db:
        carrier = await Carrier.find(db, client_id)
        if not carrier:
            raise SystemExit(f"Carrier {client_id} not found")

        settings = dict(carrier.settings or {})
        providers = dict(settings.get("default_providers") or {})
        providers["drug_test"] = "accusource"
        providers.setdefault("mvr", "accusource")
        settings["default_providers"] = providers
        carrier.settings = settings
        await carrier.save(db)

        if candidate_id is not None:
            result = await db.execute(
                select(Driver).where(
                    Driver.id == candidate_id,
                    Driver.client_id == client_id,
                )
            )
            driver = result.scalar_one_or_none()
            if not driver:
                raise SystemExit(
                    f"Candidate {candidate_id} not found for carrier {client_id}"
                )
        else:
            result = await db.execute(
                select(Driver)
                .where(
                    Driver.client_id == client_id,
                    Driver.lifecycle_stage == LifecycleStage.background_check,
                )
                .order_by(Driver.id)
                .limit(1)
            )
            driver = result.scalar_one_or_none()
            if not driver:
                result = await db.execute(
                    select(Driver)
                    .where(Driver.client_id == client_id)
                    .order_by(Driver.id)
                    .limit(1)
                )
                driver = result.scalar_one_or_none()
            if not driver:
                raise SystemExit(f"No candidates for carrier {client_id}")

        driver.lifecycle_stage = LifecycleStage.background_check
        driver.date_of_birth = driver.date_of_birth or date(1988, 6, 15)
        driver.license_number = driver.license_number or f"OH{driver.id:07d}"
        driver.license_state = (driver.license_state or "OH").upper()[:2]
        driver.license_class = driver.license_class or "A"
        driver.application_status = ApplicationStatus.submitted
        driver.application_consent_status = ApplicationConsentStatus.submitted

        # Unlock Drug Test: prior pipeline steps must be settled (not pending).
        driver.cdl_review_status = driver.cdl_review_status or "passed"
        driver.mvr_status = (
            "clear"
            if not driver.mvr_status
            or driver.mvr_status
            in (
                "pending",
                "ordered",
                "processing",
            )
            else driver.mvr_status
        )
        driver.mvr_result = driver.mvr_result or "pass"
        driver.psp_status = (
            "clear"
            if not driver.psp_status
            or driver.psp_status
            in (
                "pending",
                "processing",
                "ordered",
            )
            else driver.psp_status
        )
        driver.clearinghouse_status = (
            driver.clearinghouse_status
            if driver.clearinghouse_status
            and driver.clearinghouse_status
            not in ("pending", "processing", "queried", "consent_requested")
            else "clear"
        )
        driver.checkr_background_status = "clear"
        driver.checkr_background_result = "clear"

        app = await _ensure_application(db, driver)
        app.first_name = driver.first_name
        app.last_name = driver.last_name
        app.date_of_birth = driver.date_of_birth
        app.email = driver.email
        app.phone = driver.phone or "614-555-0100"
        app.street_address = app.street_address or f"{100 + driver.id} High St"
        app.city = app.city or "Columbus"
        app.state_province = app.state_province or "OH"
        app.zip_postal = app.zip_postal or "43215"
        app.country = "US"
        app.license_number = driver.license_number
        app.license_state = driver.license_state
        app.license_class = driver.license_class
        app.license_country = "US"
        app.fcra_consent = True
        app.psp_consent = True
        app.drug_alcohol_consent = True
        app.electronic_signature_consent = True
        app.clearinghouse_consent = True
        app.signature_name = f"{driver.first_name} {driver.last_name}"
        app.submitted_at = app.submitted_at or datetime.now(UTC)
        if not app.ssn_decrypted:
            app.ssn_decrypted = f"{(100000000 + driver.id * 17) % 1000000000:09d}"

        await driver.save(db)
        await db.commit()
        await db.refresh(driver)
        print(
            f"Prepared candidate id={driver.id} "
            f"{driver.first_name} {driver.last_name} "
            f"stage={driver.lifecycle_stage} "
            f"dl={driver.license_number}/{driver.license_state} "
            f"consent=drug+fcra providers={providers}"
        )
        return driver


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client-id", type=int, default=2)
    parser.add_argument("--candidate-id", type=int, default=None)
    args = parser.parse_args()
    asyncio.run(prepare(client_id=args.client_id, candidate_id=args.candidate_id))


if __name__ == "__main__":
    main()
