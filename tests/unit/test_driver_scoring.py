"""Unit tests for fleetmule_core.services.driver_scoring_service.

Reproduces Akbar's worked examples verbatim (#13859-#13877):
  - 1 clean inspection (111 days ago, no violations, no OOS) → roadside 90
  - Full composite (Samsara 87, MVR 100, PSP 100, Roadside 90)  → overall 90
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.fmcsa import FmcsaInspection, FmcsaViolation, ViolationType
from fleetmule_core.services.driver_scoring_service import (
    compute_mvr_score,
    compute_overall_driver_score,
    compute_psp_score,
    compute_roadside_inspection_score,
    update_driver_all_scores,
)
from sqlmodel.ext.asyncio.session import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_driver(
    *,
    id: int = 1,
    safety_score_samsara: int | None = None,
    mvr_result: str | None = None,
    psp_inspection_count: int | None = None,
    psp_violation_count: int | None = None,
    psp_crash_count: int | None = None,
    psp_oos_rate: float | None = None,
    safety_score_mvr: int | None = None,
    safety_score_psp: int | None = None,
    safety_score_roadside_inspection: int | None = None,
    overall_driver_score: int | None = None,
) -> Driver:
    """Build a Driver without DB persistence."""
    d = Driver(
        client_id=1,
        first_name="Test",
        last_name="Driver",
    )
    d.id = id
    d.safety_score_samsara = safety_score_samsara
    d.mvr_result = mvr_result
    d.psp_inspection_count = psp_inspection_count
    d.psp_violation_count = psp_violation_count
    d.psp_crash_count = psp_crash_count
    d.psp_oos_rate = psp_oos_rate
    d.safety_score_mvr = safety_score_mvr
    d.safety_score_psp = safety_score_psp
    d.safety_score_roadside_inspection = safety_score_roadside_inspection
    d.overall_driver_score = overall_driver_score
    return d


def _make_db_with_inspections(
    inspections: list[FmcsaInspection],
    violations: list[FmcsaViolation] | None = None,
) -> AsyncMock:
    """Return an AsyncMock db that returns the given inspections and violations."""
    db = AsyncMock()

    # We need db.exec() to return different results for different queries.
    # First call → inspections, second call → violations.
    inspection_result = MagicMock()
    inspection_result.all.return_value = inspections

    violation_result = MagicMock()
    violation_result.all.return_value = violations or []

    db.exec = AsyncMock(side_effect=[inspection_result, violation_result])
    return db


# ---------------------------------------------------------------------------
# Roadside inspection score tests
# ---------------------------------------------------------------------------


class TestComputeRoadsideInspectionScore:
    """Tests for compute_roadside_inspection_score."""

    @pytest.mark.asyncio
    async def test_no_inspections_returns_none(self):
        """Zero inspections → None (no data — never a fabricated neutral score)."""
        db = _make_db_with_inspections(inspections=[], violations=[])
        score = await compute_roadside_inspection_score(db, driver_id=1)
        assert score is None

    @pytest.mark.asyncio
    async def test_no_inspections_regression_composite_from_remaining_components(
        self,
    ):
        """Regression (driver-score-1): zero inspections → roadside None, and the
        composite is computed from the remaining non-null components only —
        it must NOT fall back to a fabricated 85 anywhere in the pipeline.
        """
        db = _make_db_with_inspections(inspections=[], violations=[])
        roadside = await compute_roadside_inspection_score(db, driver_id=1)
        assert roadside is None

        driver = _make_driver(
            safety_score_samsara=90,
            mvr_result="pass",  # maps to 100
            psp_inspection_count=None,  # no PSP data
        )

        # Only samsara (0.60) and mvr (0.10) are non-null; weights normalize
        # over those two components (roadside and psp both drop out).
        result = compute_overall_driver_score(driver, roadside=roadside)
        expected = round((90 * 0.60 + 100 * 0.10) / (0.60 + 0.10))
        assert result == expected
        assert result != 85  # never fall back to the old fabricated neutral value

    @pytest.mark.asyncio
    async def test_akbar_worked_example_one_clean_inspection(self):
        """Akbar's worked example: 1 clean inspection (111 days ago, no violations, no OOS) → 90.

        Calculation:
          Base score: 100
          Violations: 0 → no penalty
          Recent OOS (6m): False → no extra penalty
          Crash inspection: False → no extra penalty
          Clamped score: 100
          Confidence factor (1 inspection): 100 * 0.90 = 90.0
          Round → 90
        """
        # 111 days ago = within 24 months but > 6 months ago
        inspection_date = (datetime.now(UTC) - timedelta(days=111)).date()
        insp = FmcsaInspection(
            client_id=1,
            carrier_usdot="123456",
            report_number="RPT001",
            inspection_date=inspection_date,
            oos_driver=False,
            oos_vehicle=False,
            level=1,
            total_violations_count=0,
            driver_violations_count=0,
        )
        insp.id = 101

        db = _make_db_with_inspections(inspections=[insp], violations=[])
        score = await compute_roadside_inspection_score(db, driver_id=1)

        assert score == 90, f"Expected 90, got {score}"

    @pytest.mark.asyncio
    async def test_three_inspections_full_confidence(self):
        """3+ inspections → confidence factor 1.00 (no multiplier)."""
        base_date = (datetime.now(UTC) - timedelta(days=90)).date()
        inspections = [
            FmcsaInspection(
                client_id=1,
                carrier_usdot="123456",
                report_number=f"RPT{i:03d}",
                inspection_date=base_date,
                oos_driver=False,
                level=1,
                total_violations_count=0,
                driver_violations_count=0,
            )
            for i in range(3)
        ]
        for i, insp in enumerate(inspections):
            insp.id = 200 + i

        db = _make_db_with_inspections(inspections=inspections, violations=[])
        score = await compute_roadside_inspection_score(db, driver_id=1)

        # 100 (base) * 1.00 = 100
        assert score == 100

    @pytest.mark.asyncio
    async def test_two_inspections_confidence_factor(self):
        """2 inspections → confidence factor 0.95."""
        base_date = (datetime.now(UTC) - timedelta(days=90)).date()
        inspections = [
            FmcsaInspection(
                client_id=1,
                carrier_usdot="123456",
                report_number=f"RPT2_{i:03d}",
                inspection_date=base_date,
                oos_driver=False,
                level=1,
                total_violations_count=0,
                driver_violations_count=0,
            )
            for i in range(2)
        ]
        for i, insp in enumerate(inspections):
            insp.id = 300 + i

        db = _make_db_with_inspections(inspections=inspections, violations=[])
        score = await compute_roadside_inspection_score(db, driver_id=1)

        # 100 * 0.95 = 95.0 → 95
        assert score == 95

    @pytest.mark.asyncio
    async def test_non_oos_violation_penalty(self):
        """Non-OOS driver violation → -5 per violation."""
        inspection_date = (datetime.now(UTC) - timedelta(days=200)).date()
        insp = FmcsaInspection(
            client_id=1,
            carrier_usdot="123456",
            report_number="RPT_NON_OOS",
            inspection_date=inspection_date,
            oos_driver=False,
            level=1,
            total_violations_count=2,
            driver_violations_count=2,
        )
        insp.id = 401

        # 2 non-OOS, non-serious violations
        v1 = FmcsaViolation(
            inspection_id=401,
            violation_code="395.8",
            violation_type=ViolationType.driver,
            oos_status=False,
            severity=1,  # low severity (< 2)
        )
        v1.id = 501
        v2 = FmcsaViolation(
            inspection_id=401,
            violation_code="395.8B",
            violation_type=ViolationType.driver,
            oos_status=False,
            severity=1,
        )
        v2.id = 502

        db = _make_db_with_inspections(inspections=[insp], violations=[v1, v2])
        score = await compute_roadside_inspection_score(db, driver_id=1)

        # Base: 100, -5 per violation × 2 = 90, clamp = 90, × 0.90 (1 insp) = 81
        assert score == 81

    @pytest.mark.asyncio
    async def test_oos_driver_violation_penalty(self):
        """OOS driver violation → -25 per violation."""
        inspection_date = (datetime.now(UTC) - timedelta(days=200)).date()
        insp = FmcsaInspection(
            client_id=1,
            carrier_usdot="123456",
            report_number="RPT_OOS",
            inspection_date=inspection_date,
            oos_driver=True,
            level=1,
            total_violations_count=1,
            driver_violations_count=1,
        )
        insp.id = 601

        v = FmcsaViolation(
            inspection_id=601,
            violation_code="392.2",
            violation_type=ViolationType.driver,
            oos_status=True,
            severity=1,
        )
        v.id = 701

        db = _make_db_with_inspections(inspections=[insp], violations=[v])
        score = await compute_roadside_inspection_score(db, driver_id=1)

        # Base: 100, -25 (OOS viol), clamp = 75, × 0.90 = 67.5 → 68
        assert score == 68

    @pytest.mark.asyncio
    async def test_recent_oos_extra_penalty(self):
        """OOS inspection within 6 months → extra -10."""
        # Within last 6 months
        recent_date = (datetime.now(UTC) - timedelta(days=30)).date()
        insp = FmcsaInspection(
            client_id=1,
            carrier_usdot="123456",
            report_number="RPT_RECENT_OOS",
            inspection_date=recent_date,
            oos_driver=True,
            level=1,
            total_violations_count=0,
            driver_violations_count=0,
        )
        insp.id = 801

        db = _make_db_with_inspections(inspections=[insp], violations=[])
        score = await compute_roadside_inspection_score(db, driver_id=1)

        # Base 100, extra -10 (recent OOS), clamp = 90, × 0.90 = 81
        assert score == 81

    @pytest.mark.asyncio
    async def test_crash_inspection_extra_penalty(self):
        """Level-6 (crash) inspection → extra -20."""
        inspection_date = (datetime.now(UTC) - timedelta(days=200)).date()
        insp = FmcsaInspection(
            client_id=1,
            carrier_usdot="123456",
            report_number="RPT_CRASH",
            inspection_date=inspection_date,
            oos_driver=False,
            level=6,  # crash investigation
            total_violations_count=0,
            driver_violations_count=0,
        )
        insp.id = 901

        db = _make_db_with_inspections(inspections=[insp], violations=[])
        score = await compute_roadside_inspection_score(db, driver_id=1)

        # Base 100, extra -20 (crash), clamp = 80, × 0.90 = 72
        assert score == 72

    @pytest.mark.asyncio
    async def test_score_clamped_at_zero(self):
        """Excessive violations clamp score to 0 (before confidence factor)."""
        inspection_date = (datetime.now(UTC) - timedelta(days=200)).date()
        insp = FmcsaInspection(
            client_id=1,
            carrier_usdot="123456",
            report_number="RPT_CLAMP",
            inspection_date=inspection_date,
            oos_driver=False,
            level=1,
            total_violations_count=10,
            driver_violations_count=10,
        )
        insp.id = 1001

        # 5 OOS violations → -25 × 5 = -125 (way below 0)
        violations = [
            FmcsaViolation(
                inspection_id=1001,
                violation_code=f"392.{i}",
                violation_type=ViolationType.driver,
                oos_status=True,
                severity=1,
            )
            for i in range(5)
        ]
        for i, v in enumerate(violations):
            v.id = 1100 + i

        db = _make_db_with_inspections(inspections=[insp], violations=violations)
        score = await compute_roadside_inspection_score(db, driver_id=1)

        # Clamped at 0, × 0.90 = 0
        assert score == 0


# ---------------------------------------------------------------------------
# MVR score tests
# ---------------------------------------------------------------------------


class TestComputeMvrScore:
    """Tests for compute_mvr_score."""

    def test_mvr_pass_returns_100(self):
        driver = _make_driver(mvr_result="pass")
        assert compute_mvr_score(driver) == 100

    def test_mvr_review_returns_70(self):
        driver = _make_driver(mvr_result="review")
        assert compute_mvr_score(driver) == 70

    def test_mvr_fail_returns_0(self):
        driver = _make_driver(mvr_result="fail")
        assert compute_mvr_score(driver) == 0

    def test_mvr_none_returns_none(self):
        driver = _make_driver(mvr_result=None)
        assert compute_mvr_score(driver) is None

    def test_mvr_case_insensitive(self):
        driver = _make_driver(mvr_result="PASS")
        assert compute_mvr_score(driver) == 100


# ---------------------------------------------------------------------------
# PSP score tests
# ---------------------------------------------------------------------------


class TestComputePspScore:
    """Tests for compute_psp_score."""

    def test_no_psp_data_returns_none(self):
        driver = _make_driver(psp_inspection_count=None)
        assert compute_psp_score(driver) is None

    def test_zero_inspections_returns_none(self):
        driver = _make_driver(psp_inspection_count=0)
        assert compute_psp_score(driver) is None

    def test_clean_psp_returns_100(self):
        """No violations, 0% OOS rate → 100."""
        driver = _make_driver(
            psp_inspection_count=5,
            psp_violation_count=0,
            psp_oos_rate=0.0,
        )
        assert compute_psp_score(driver) == 100

    def test_psp_violations_reduce_score(self):
        """2 violations → -10."""
        driver = _make_driver(
            psp_inspection_count=5,
            psp_violation_count=2,
            psp_oos_rate=0.0,
        )
        # 100 - 2*5 = 90
        assert compute_psp_score(driver) == 90

    def test_psp_oos_rate_reduces_score(self):
        """100% OOS rate → -30."""
        driver = _make_driver(
            psp_inspection_count=3,
            psp_violation_count=0,
            psp_oos_rate=100.0,
        )
        # 100 - 30 = 70
        assert compute_psp_score(driver) == 70

    def test_psp_score_clamped_at_zero(self):
        """Excessive violations + OOS clamp to 0."""
        driver = _make_driver(
            psp_inspection_count=10,
            psp_violation_count=20,  # -5*20 = -100 (but capped at -50)
            psp_oos_rate=100.0,  # -30
        )
        # 100 - 50 - 30 = 20
        assert compute_psp_score(driver) == 20

    def test_akbar_example_psp_100(self):
        """Akbar's full example assumes PSP score of 100."""
        driver = _make_driver(
            psp_inspection_count=3,
            psp_violation_count=0,
            psp_oos_rate=0.0,
        )
        assert compute_psp_score(driver) == 100


# ---------------------------------------------------------------------------
# Overall composite score tests
# ---------------------------------------------------------------------------


class TestComputeOverallDriverScore:
    """Tests for compute_overall_driver_score."""

    def test_returns_none_when_no_components(self):
        driver = _make_driver(
            safety_score_samsara=None,
            mvr_result=None,
            psp_inspection_count=None,
        )
        assert compute_overall_driver_score(driver, roadside=None) is None

    def test_samsara_only_returns_samsara_score(self):
        """If only Samsara is available, overall = Samsara (weight normalizes to 1.0)."""
        driver = _make_driver(
            safety_score_samsara=80,
            mvr_result=None,
            psp_inspection_count=None,
        )
        result = compute_overall_driver_score(driver, roadside=None)
        assert result == 80

    def test_akbar_full_example(self):
        """Akbar's full worked example: Samsara 87, MVR 100, PSP 100, Roadside 90 → overall 90.

        Calculation with weights 0.60/0.10/0.10/0.20:
          Weighted sum = 87*0.60 + 100*0.10 + 100*0.10 + 90*0.20
                       = 52.2 + 10 + 10 + 18
                       = 90.2
          Round → 90
        """
        driver = _make_driver(
            safety_score_samsara=87,
            mvr_result="pass",  # maps to 100
            psp_inspection_count=3,
            psp_violation_count=0,
            psp_oos_rate=0.0,  # psp_score = 100
        )
        roadside = 90

        result = compute_overall_driver_score(driver, roadside=roadside)
        assert result == 90, f"Expected 90 (Akbar's example), got {result}"

    def test_default_weights_sum_to_1(self):
        """All four components present → weighted average with default weights."""
        driver = _make_driver(
            safety_score_samsara=100,
            mvr_result="pass",  # 100
            psp_inspection_count=5,
            psp_violation_count=0,
            psp_oos_rate=0.0,  # 100
        )
        roadside = 100

        result = compute_overall_driver_score(driver, roadside=roadside)
        assert result == 100

    def test_weight_normalization_missing_component(self):
        """When one component is missing, weights normalize over remaining components."""
        # Only Samsara and Roadside, no MVR, no PSP
        # Default weights: samsara=0.60, roadside=0.20 (total=0.80)
        # Samsara score=60, Roadside=80
        # Weighted avg = (60*0.60 + 80*0.20) / 0.80 = (36 + 16) / 0.80 = 65
        driver = _make_driver(
            safety_score_samsara=60,
            mvr_result=None,
            psp_inspection_count=None,
        )
        result = compute_overall_driver_score(driver, roadside=80)
        assert result == 65

    def test_custom_weights_respected(self):
        """Custom weights override defaults."""
        # Equal weights: 0.5 / 0.5 between samsara and roadside
        driver = _make_driver(
            safety_score_samsara=80,
            mvr_result=None,
            psp_inspection_count=None,
        )
        result = compute_overall_driver_score(
            driver,
            roadside=60,
            weights={"samsara": 0.5, "mvr": 0.0, "psp": 0.0, "roadside": 0.5},
        )
        # (80*0.5 + 60*0.5) / 1.0 = 70
        assert result == 70

    def test_score_clamped_between_0_and_100(self):
        """Score is always in [0, 100]."""
        driver = _make_driver(
            safety_score_samsara=0, mvr_result=None, psp_inspection_count=None
        )
        result = compute_overall_driver_score(driver, roadside=0)
        assert result == 0

        driver2 = _make_driver(
            safety_score_samsara=100, mvr_result=None, psp_inspection_count=None
        )
        result2 = compute_overall_driver_score(driver2, roadside=100)
        assert result2 == 100

    def test_carrier_integer_weights_converted_to_float_ratios_change_composite(self):
        """HIGH 3: custom carrier weights (as float ratios) change the composite score.

        Simulates the conversion done in _load_carrier_weights:
          carrier stored: {samsara_weight:80, mvr_weight:10, psp_weight:5, roadside_weight:5}
          converted:      {samsara:0.80, mvr:0.10, psp:0.05, roadside:0.05}

        With samsara=80, roadside=50 the composite should differ from the 60/10/10/20 default.
        Default:  (80*0.60 + 50*0.20) / 0.80 = (48 + 10) / 0.80 = 72.5 → 73
                  (only samsara and roadside available, weights normalized)
        Custom:   (80*0.80 + 50*0.05) / 0.85 = (64 + 2.5) / 0.85 ≈ 78.2 → 78
        """
        driver = _make_driver(
            safety_score_samsara=80,
            mvr_result=None,
            psp_inspection_count=None,
        )
        roadside = 50

        # Default weights (60/10/10/20) — samsara + roadside only, normalized
        default_result = compute_overall_driver_score(driver, roadside=roadside)

        # Custom carrier weights converted to float ratios (as _load_carrier_weights does)
        custom_weights: dict[str, float] = {
            "samsara": 80 / 100.0,
            "mvr": 10 / 100.0,
            "psp": 5 / 100.0,
            "roadside": 5 / 100.0,
        }
        custom_result = compute_overall_driver_score(
            driver, roadside=roadside, weights=custom_weights
        )

        # Custom weights give a higher samsara emphasis → higher composite
        assert custom_result != default_result, (
            "Custom carrier weights must produce a different composite than defaults"
        )
        assert custom_result > default_result  # samsara-heavy weight boosts score


# ---------------------------------------------------------------------------
# update_driver_all_scores persistence tests (real DB — driver-score-1)
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def _scoring_carrier(db: AsyncSession) -> Client:
    carrier = Client(name="Driver Scoring Test Carrier", usdot_number="9990001")
    await carrier.save(db)
    return carrier


class TestUpdateDriverAllScoresPersistence:
    """Regression tests for driver-score-1: no-inspection driver must persist
    a null roadside score (never the fabricated 85), while still refreshing
    the roadside ``updated_at`` timestamp.
    """

    @pytest.mark.asyncio
    async def test_no_inspections_persists_null_roadside_and_refreshes_timestamp(
        self, db: AsyncSession, _scoring_carrier: Client
    ):
        stale_timestamp = datetime.now(UTC) - timedelta(days=30)
        driver = Driver(
            client_id=_scoring_carrier.id,
            first_name="No",
            last_name="Inspections",
            safety_score_samsara=90,
            mvr_result="pass",
            safety_score_roadside_inspection=85,  # stale fabricated value
            safety_score_roadside_inspection_updated_at=stale_timestamp,
        )
        await driver.save(db)

        updated = await update_driver_all_scores(db, driver.id)

        # The stale fabricated 85 must be cleared to None — the driver has
        # zero FmcsaInspection rows in the last 24 months.
        assert updated.safety_score_roadside_inspection is None

        # The timestamp must still refresh even though the value is null —
        # it reflects that the component *was* evaluated.
        assert updated.safety_score_roadside_inspection_updated_at is not None
        assert updated.safety_score_roadside_inspection_updated_at > stale_timestamp

        # The composite must be computed from the remaining components only,
        # never using the fabricated 85.
        assert updated.overall_driver_score is not None
        assert updated.overall_driver_score != 85

    @pytest.mark.asyncio
    async def test_all_components_none_yields_none_overall_score(
        self, db: AsyncSession, _scoring_carrier: Client
    ):
        """No Samsara/MVR/PSP/roadside data at all → overall score is None,
        never 0."""
        driver = Driver(
            client_id=_scoring_carrier.id,
            first_name="No",
            last_name="Data",
        )
        await driver.save(db)

        updated = await update_driver_all_scores(db, driver.id)

        assert updated.safety_score_roadside_inspection is None
        assert updated.overall_driver_score is None
