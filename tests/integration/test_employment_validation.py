"""
Integration tests for employment history overlap validation and coverage
calculation on the public driver application endpoints.
"""

from datetime import date, timedelta

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import ApplicationStatus, Driver
from fleetmule_core.models.driver_application import EmploymentHistory
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


async def _make_driver_with_app(db: AsyncSession, usdot: str = "1234567") -> Driver:
    """Create a driver with an active application token ready for public endpoints."""
    carrier = Client(
        name=f"Test Carrier {usdot}",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)

    driver = Driver(
        client_id=carrier.id,
        first_name="Test",
        last_name="Driver",
        application_status=ApplicationStatus.in_progress,
    )
    await driver.save(db)

    # Trigger application creation (creates the DriverApplication row).
    await driver.get_application(db)

    return driver


class TestEmploymentOverlapValidation:
    """POST /apply/{token}/application/employment overlap checks."""

    async def test_add_non_overlapping_entry_returns_200(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Non-overlapping employment entries save successfully."""
        driver = await _make_driver_with_app(db, usdot="1000001")
        token = driver.application_token

        # First entry: Jan 2020 – Dec 2020
        r1 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Company A",
                "start_date": "2020-01-01",
                "end_date": "2020-12-31",
            },
        )
        assert r1.status_code == 200, r1.text

        # Second entry: Jan 2021 – Dec 2021 (no overlap)
        r2 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Company B",
                "start_date": "2021-01-01",
                "end_date": "2021-12-31",
            },
        )
        assert r2.status_code == 200, r2.text

    async def test_add_overlapping_entry_returns_422(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Adding an employment entry that overlaps an existing one raises 422."""
        driver = await _make_driver_with_app(db, usdot="1000002")
        token = driver.application_token

        # First entry: Jan 2020 – Jun 2021
        r1 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Company A",
                "start_date": "2020-01-01",
                "end_date": "2021-06-30",
            },
        )
        assert r1.status_code == 200

        # Second entry: Jan 2021 – Dec 2021 (overlaps with first)
        r2 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Company B",
                "start_date": "2021-01-01",
                "end_date": "2021-12-31",
            },
        )
        assert r2.status_code == 422
        assert "overlap" in r2.json()["detail"].lower()

    async def test_add_entry_end_before_start_returns_422(
        self, client: AsyncClient, db: AsyncSession
    ):
        """end_date before start_date raises 422."""
        driver = await _make_driver_with_app(db, usdot="1000003")
        token = driver.application_token

        r = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Bad Dates Co",
                "start_date": "2021-06-01",
                "end_date": "2021-01-01",
            },
        )
        assert r.status_code == 422
        assert (
            "end_date" in r.json()["detail"] or "before" in r.json()["detail"].lower()
        )

    async def test_add_entry_with_is_current_overlaps_returns_422(
        self, client: AsyncClient, db: AsyncSession
    ):
        """is_current=True entry overlapping another entry raises 422."""
        driver = await _make_driver_with_app(db, usdot="1000004")
        token = driver.application_token

        # Existing entry spans into the present
        r1 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Old Company",
                "start_date": "2019-01-01",
                "end_date": "2022-12-31",
            },
        )
        assert r1.status_code == 200

        # New is_current=True entry starting in 2022 overlaps the first
        r2 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Current Employer",
                "start_date": "2022-06-01",
                "is_current": True,
            },
        )
        assert r2.status_code == 422
        assert "overlap" in r2.json()["detail"].lower()

    async def test_add_incomplete_entry_no_overlap_error(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Incomplete entries (missing end_date and is_current) don't trigger
        false overlap errors even when start_dates are the same."""
        driver = await _make_driver_with_app(db, usdot="1000005")
        token = driver.application_token

        # First entry — complete
        r1 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Company A",
                "start_date": "2020-01-01",
                "end_date": "2021-12-31",
            },
        )
        assert r1.status_code == 200

        # Second entry — incomplete (no end_date, no is_current)
        # Should save without overlap error even though start_date is same year.
        r2 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Company B",
                "start_date": "2020-06-01",
            },
        )
        assert r2.status_code == 200


class TestEmploymentUpdateOverlapValidation:
    """PUT /apply/{token}/application/employment/{id} overlap checks."""

    async def test_update_entry_to_overlap_returns_422(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Updating an entry so it overlaps another raises 422."""
        driver = await _make_driver_with_app(db, usdot="2000001")
        token = driver.application_token

        # Entry A: Jan 2020 – Dec 2020
        r1 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Company A",
                "start_date": "2020-01-01",
                "end_date": "2020-12-31",
            },
        )
        assert r1.status_code == 200
        entry_a_id = r1.json()["employment_history"][0]["id"]

        # Entry B: Jan 2021 – Dec 2021
        r2 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Company B",
                "start_date": "2021-01-01",
                "end_date": "2021-12-31",
            },
        )
        assert r2.status_code == 200
        entry_b_id = r2.json()["employment_history"][-1]["id"]

        # Update Entry A to extend into 2021, creating overlap with B
        r3 = await client.put(
            f"/api/v1/public/apply/{token}/application/employment/{entry_a_id}",
            json={
                "employer_name": "Company A",
                "start_date": "2020-01-01",
                "end_date": "2021-06-30",
            },
        )
        assert r3.status_code == 422
        assert "overlap" in r3.json()["detail"].lower()
        _ = entry_b_id  # used implicitly to confirm two entries exist

    async def test_update_entry_no_overlap_returns_200(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Updating an entry without creating overlap saves successfully."""
        driver = await _make_driver_with_app(db, usdot="2000002")
        token = driver.application_token

        # Entry A: Jan 2020 – Jun 2020
        r1 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Company A",
                "start_date": "2020-01-01",
                "end_date": "2020-06-30",
            },
        )
        assert r1.status_code == 200
        entry_a_id = r1.json()["employment_history"][0]["id"]

        # Entry B: Jul 2020 – Dec 2021
        r2 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Company B",
                "start_date": "2020-07-01",
                "end_date": "2021-12-31",
            },
        )
        assert r2.status_code == 200

        # Extend Entry A to Jun 30 2020 — still no overlap with Jul 1 start
        r3 = await client.put(
            f"/api/v1/public/apply/{token}/application/employment/{entry_a_id}",
            json={
                "employer_name": "Company A Updated",
                "start_date": "2020-01-01",
                "end_date": "2020-06-30",
            },
        )
        assert r3.status_code == 200

    async def test_update_entry_self_overlap_not_flagged(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Updating an entry to the same dates should not flag self-overlap."""
        driver = await _make_driver_with_app(db, usdot="2000003")
        token = driver.application_token

        r1 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Self Co",
                "start_date": "2020-01-01",
                "end_date": "2021-12-31",
            },
        )
        assert r1.status_code == 200
        entry_id = r1.json()["employment_history"][0]["id"]

        # Update with same dates — must not self-overlap
        r2 = await client.put(
            f"/api/v1/public/apply/{token}/application/employment/{entry_id}",
            json={
                "employer_name": "Self Co",
                "start_date": "2020-01-01",
                "end_date": "2021-12-31",
            },
        )
        assert r2.status_code == 200


class TestEmploymentCoverageCalculation:
    """employment_validation dict in _build_app_response."""

    async def test_empty_application_owes_no_minimum_coverage(
        self, client: AsyncClient, db: AsyncSession
    ):
        """No minimum length of history: zero months covered is not a blocker."""
        driver = await _make_driver_with_app(db, usdot="3000001")
        token = driver.application_token

        r = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={"employer_name": "Only Employer"},  # no dates — incomplete
        )
        assert r.status_code == 200
        ev = r.json()["employment_validation"]
        assert ev["months_required"] == 0
        assert ev["is_sufficient"] is True
        assert ev["total_months_covered"] == 0
        assert "earliest_required_date" in ev

    async def test_sufficient_coverage_with_employment_entries(
        self, client: AsyncClient, db: AsyncSession
    ):
        """36+ months of employment coverage reports is_sufficient=True."""
        driver = await _make_driver_with_app(db, usdot="3000002")
        token = driver.application_token

        today = date.today()
        four_years_ago = today - timedelta(days=365 * 4)
        one_year_ago = today - timedelta(days=365)

        r = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Long Employer",
                "start_date": four_years_ago.isoformat(),
                "end_date": one_year_ago.isoformat(),
            },
        )
        assert r.status_code == 200
        ev = r.json()["employment_validation"]
        assert ev["is_sufficient"] is True
        assert ev["total_months_covered"] >= 36

    async def test_coverage_includes_unemployment_periods(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Unemployment periods contribute to total coverage calculation.

        We trigger the endpoint to pick up the unemployment_periods by adding an
        unemployment period via its dedicated endpoint, then posting an employment
        entry and inspecting the combined coverage in the response.
        """
        driver = await _make_driver_with_app(db, usdot="3000003")
        token = driver.application_token

        # Add an unemployment period via the dedicated endpoint.
        ru = await client.post(
            f"/api/v1/public/apply/{token}/application/unemployment",
            json={"from_date": "2021-01-01", "to_date": "2021-12-31"},
        )
        assert ru.status_code == 200

        # Add a non-overlapping employment entry.
        r = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Non-overlapping Employer",
                "start_date": "2022-01-01",
                "end_date": "2022-12-31",
            },
        )
        assert r.status_code == 200
        ev = r.json()["employment_validation"]
        # Combined: ~12 months unemployment + ~12 months employment = ~24 months.
        assert ev["total_months_covered"] >= 20  # generous lower bound

    async def test_overlapping_entry_ids_reported_in_validation(
        self, client: AsyncClient, db: AsyncSession
    ):
        """overlapping_entry_ids lists pairs when overlaps exist in DB."""
        driver = await _make_driver_with_app(db, usdot="3000004")
        token = driver.application_token
        app = await driver.get_application(db)

        # Directly insert two overlapping entries to bypass the endpoint's guard
        # so we can verify the coverage checker also detects them.
        e1 = EmploymentHistory(
            driver_application_id=app.id,
            employer_name="Employer X",
            start_date=date(2020, 1, 1),
            end_date=date(2021, 6, 30),
        )
        await e1.save(db)

        e2 = EmploymentHistory(
            driver_application_id=app.id,
            employer_name="Employer Y",
            start_date=date(2021, 1, 1),
            end_date=date(2021, 12, 31),
        )
        await e2.save(db)

        # Trigger a response that includes coverage calculation
        r = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={"employer_name": "New Employer (no dates)"},
        )
        assert r.status_code == 200
        ev = r.json()["employment_validation"]
        # The two overlapping DB entries should be flagged
        assert len(ev["overlapping_entry_ids"]) >= 1
        pair = ev["overlapping_entry_ids"][0]
        assert set(pair) == {e1.id, e2.id}

    async def test_coverage_with_is_current_entry(
        self, client: AsyncClient, db: AsyncSession
    ):
        """is_current=True entry contributes coverage up to today."""
        driver = await _make_driver_with_app(db, usdot="3000005")
        token = driver.application_token

        today = date.today()
        four_years_ago = today - timedelta(days=365 * 4)

        r = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Current Job",
                "start_date": four_years_ago.isoformat(),
                "is_current": True,
            },
        )
        assert r.status_code == 200
        ev = r.json()["employment_validation"]
        # 4 years >= 36 months
        assert ev["is_sufficient"] is True
        assert ev["total_months_covered"] >= 36


class TestEmploymentGapDetection:
    """gap_periods / has_gaps in employment_validation."""

    async def test_no_employment_history_has_no_gaps(
        self, client: AsyncClient, db: AsyncSession
    ):
        """An applicant with no (complete) employment history reports no gaps."""
        driver = await _make_driver_with_app(db, usdot="4000001")
        token = driver.application_token

        r = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={"employer_name": "Only Employer"},  # no dates — incomplete
        )
        assert r.status_code == 200
        ev = r.json()["employment_validation"]
        assert ev["has_gaps"] is False
        assert ev["gap_periods"] == []

    async def test_current_job_reaching_today_has_no_gaps(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A single current job spanning to today reports no gaps."""
        driver = await _make_driver_with_app(db, usdot="4000002")
        token = driver.application_token

        four_years_ago = date.today() - timedelta(days=365 * 4)
        r = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Current Job",
                "start_date": four_years_ago.isoformat(),
                "is_current": True,
            },
        )
        assert r.status_code == 200
        ev = r.json()["employment_validation"]
        assert ev["has_gaps"] is False
        assert ev["gap_periods"] == []

    async def test_trailing_gap_up_to_today_reported(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A job that ended well before today leaves a trailing gap."""
        driver = await _make_driver_with_app(db, usdot="4000003")
        token = driver.application_token

        four_years_ago = date.today() - timedelta(days=365 * 4)
        one_year_ago = date.today() - timedelta(days=365)
        r = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Old Job",
                "start_date": four_years_ago.isoformat(),
                "end_date": one_year_ago.isoformat(),
            },
        )
        assert r.status_code == 200
        ev = r.json()["employment_validation"]
        assert ev["has_gaps"] is True
        assert len(ev["gap_periods"]) == 1
        # Trailing gap starts at the prior job's end date.
        assert ev["gap_periods"][0][0] == one_year_ago.isoformat()

    async def test_internal_gap_between_jobs_reported(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A gap between two jobs is reported even when the latest reaches today."""
        driver = await _make_driver_with_app(db, usdot="4000004")
        token = driver.application_token

        # Old job: ends ~2.5 years ago.
        r1 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "First Job",
                "start_date": (date.today() - timedelta(days=365 * 4)).isoformat(),
                "end_date": (date.today() - timedelta(days=900)).isoformat(),
            },
        )
        assert r1.status_code == 200, r1.text

        # Current job: started ~1 year ago, leaving a gap in the middle.
        r2 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Current Job",
                "start_date": (date.today() - timedelta(days=365)).isoformat(),
                "is_current": True,
            },
        )
        assert r2.status_code == 200, r2.text
        ev = r2.json()["employment_validation"]
        assert ev["has_gaps"] is True
        assert len(ev["gap_periods"]) == 1

    async def test_gap_filled_by_unemployment_clears_gap(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Filling the middle gap with an unemployment period clears has_gaps."""
        driver = await _make_driver_with_app(db, usdot="4000005")
        token = driver.application_token

        end_old = date.today() - timedelta(days=900)
        start_new = date.today() - timedelta(days=365)

        r1 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "First Job",
                "start_date": (date.today() - timedelta(days=365 * 4)).isoformat(),
                "end_date": end_old.isoformat(),
            },
        )
        assert r1.status_code == 200, r1.text

        r2 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Current Job",
                "start_date": start_new.isoformat(),
                "is_current": True,
            },
        )
        assert r2.status_code == 200, r2.text
        assert r2.json()["employment_validation"]["has_gaps"] is True

        # Fill the gap with a career break / unemployment period.
        ru = await client.post(
            f"/api/v1/public/apply/{token}/application/unemployment",
            json={
                "from_date": end_old.isoformat(),
                "to_date": start_new.isoformat(),
                "reason": "Career break",
            },
        )
        assert ru.status_code == 200, ru.text
        ev = ru.json()["employment_validation"]
        assert ev["has_gaps"] is False
        assert ev["gap_periods"] == []

    async def test_sub_month_gap_not_flagged(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A gap of a few days within the same month is not a gap (months only)."""
        driver = await _make_driver_with_app(db, usdot="4000006")
        token = driver.application_token

        r1 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "First Job",
                "start_date": "2021-01-01",
                "end_date": "2024-03-05",
            },
        )
        assert r1.status_code == 200, r1.text

        # Starts 23 days later but in the SAME calendar month — no month gap.
        r2 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Current Job",
                "start_date": "2024-03-28",
                "is_current": True,
            },
        )
        assert r2.status_code == 200, r2.text
        ev = r2.json()["employment_validation"]
        assert ev["has_gaps"] is False
        assert ev["gap_periods"] == []

    async def test_whole_month_gap_is_flagged(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A full uncovered calendar month between jobs is reported as a gap."""
        driver = await _make_driver_with_app(db, usdot="4000007")
        token = driver.application_token

        r1 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "First Job",
                "start_date": "2021-01-01",
                "end_date": "2024-03-31",
            },
        )
        assert r1.status_code == 200, r1.text

        # Resumes 2024-05-01, leaving April entirely uncovered.
        r2 = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Current Job",
                "start_date": "2024-05-01",
                "is_current": True,
            },
        )
        assert r2.status_code == 200, r2.text
        ev = r2.json()["employment_validation"]
        assert ev["has_gaps"] is True
        assert ev["gap_periods"] == [["2024-03-31", "2024-05-01"]]

    async def test_trailing_gap_flagged_even_with_sufficient_coverage(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Coverage must reach the current month, even with 36+ months total.

        Reproduces the bug where a driver with years of continuous history that
        ended a couple of months ago (no current job) showed sufficient
        coverage and no gap, leaving the most recent months unaccounted for.
        """
        driver = await _make_driver_with_app(db, usdot="4000008")
        token = driver.application_token

        today = date.today()
        five_years_ago = today - timedelta(days=365 * 5)
        ended_months_ago = today - timedelta(days=75)  # ~2.5 months ago

        r = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Long Job",
                "start_date": five_years_ago.isoformat(),
                "end_date": ended_months_ago.isoformat(),
            },
        )
        assert r.status_code == 200, r.text
        ev = r.json()["employment_validation"]
        assert ev["is_sufficient"] is True  # 5 years >> 36 months
        assert ev["has_gaps"] is True
        assert ev["gap_periods"][0][0] == ended_months_ago.isoformat()

    async def test_no_trailing_gap_when_coverage_reaches_current_month(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A job ending earlier in the current month (not current) leaves no gap."""
        driver = await _make_driver_with_app(db, usdot="4000009")
        token = driver.application_token

        today = date.today()
        five_years_ago = today - timedelta(days=365 * 5)
        first_of_this_month = today.replace(day=1)

        r = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={
                "employer_name": "Long Job",
                "start_date": five_years_ago.isoformat(),
                "end_date": first_of_this_month.isoformat(),
            },
        )
        assert r.status_code == 200, r.text
        ev = r.json()["employment_validation"]
        assert ev["has_gaps"] is False
        assert ev["gap_periods"] == []


class TestNoPreviousEmployment:
    """The driver's "I have no previous employment" answer on the public form.

    Ticked, an application with no employers owes no employment history;
    unticked, at least one employer is still required. It only stands in for an
    empty employer list: employers, once listed, are checked as usual.
    """

    async def test_an_empty_history_is_owed_without_the_box(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(db, usdot="5000001")
        token = driver.application_token

        r = await client.get(f"/api/v1/public/apply/{token}/application")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["no_previous_employment"] is None
        assert "employment_history" in body["missing_fields"]

    async def test_the_box_round_trips_and_completes_an_empty_history(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(db, usdot="5000002")
        token = driver.application_token

        patched = await client.patch(
            f"/api/v1/public/apply/{token}/application",
            json={"no_previous_employment": True},
        )
        assert patched.status_code == 200, patched.text
        assert patched.json()["no_previous_employment"] is True
        assert "employment_history" not in patched.json()["missing_fields"]

        r = await client.get(f"/api/v1/public/apply/{token}/application")
        assert r.status_code == 200, r.text
        assert r.json()["no_previous_employment"] is True
        assert "employment_history" not in r.json()["missing_fields"]

    async def test_the_box_can_be_unticked(self, client: AsyncClient, db: AsyncSession):
        driver = await _make_driver_with_app(db, usdot="5000003")
        token = driver.application_token

        await client.patch(
            f"/api/v1/public/apply/{token}/application",
            json={"no_previous_employment": True},
        )
        r = await client.patch(
            f"/api/v1/public/apply/{token}/application",
            json={"no_previous_employment": False},
        )
        assert r.status_code == 200, r.text
        assert r.json()["no_previous_employment"] is False
        assert "employment_history" in r.json()["missing_fields"]

    async def test_the_box_does_not_excuse_a_listed_employer(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_driver_with_app(db, usdot="5000004")
        token = driver.application_token

        await client.patch(
            f"/api/v1/public/apply/{token}/application",
            json={"no_previous_employment": True},
        )
        r = await client.post(
            f"/api/v1/public/apply/{token}/application/employment",
            json={"employer_name": "Only Employer"},  # no dates — incomplete
        )
        assert r.status_code == 200, r.text
        assert "employment_entry_1_details" in r.json()["missing_fields"]
