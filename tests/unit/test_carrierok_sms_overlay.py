"""Unit tests for CarrierOK overlay, cache invalidation, and percentiles fallback."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.integrations.carrierok.mapping import parse_profile_item
from fleetmule_core.integrations.searchmule.basics_percentiles import (
    BasicPercentileItem,
    BasicsPercentilesResult,
)
from fleetmule_core.schemas.compliance import BasicScoreItem

from src.api.v1.endpoints.compliance import (
    _basics_cache,
    _CachedBasics,
    _with_carrierok_sms_overlay,
    get_basic_percentiles,
    invalidate_basics_caches,
)
from src.schemas.compliance import CarrierSafetyOverview, ComplianceBasicsResponse

SERVICE = "fleetmule_core.services.carrierok_sms_service"


def _response(**overrides: object) -> ComplianceBasicsResponse:
    data: dict = {
        "basic_scores": [
            BasicScoreItem(
                category="Crash Indicator",
                category_key="crash_indicator",
                measure=1.31,
                percentile=88.0,
                threshold=65,
                exceeds_threshold=True,
            )
        ],
        "carrier_overview": CarrierSafetyOverview(iss_score="10"),
        "source": "computed",
    }
    data.update(overrides)
    return ComplianceBasicsResponse(**data)


def _full_profile() -> dict:
    return {
        "dot_number": "3452424",
        "snapshot_date": "2026-08-31",
        "iss_value": "45",
        "iss_recommendation": "PASS",
        "iss_recommendation_reason": "Sufficient Data",
        "basic_measure_unsafe_driving": "0.84",
        "basic_percentile_unsafe_driving": 0.72,
        "intervention_threshold_unsafe_driving": 0.65,
        "basic_alert_unsafe_driving": True,
        "basic_measure_crash_indicator": 0.152,
        "basic_percentile_crash_indicator": 0.88,
        "intervention_threshold_crash_indicator": 0.65,
        "basic_alert_crash_indicator": True,
    }


@pytest.mark.asyncio
async def test_overlay_skipped_when_disabled() -> None:
    response = _response()
    with (
        patch(f"{SERVICE}.is_carrierok_enabled", return_value=False),
        patch(f"{SERVICE}.get_snapshot_record", new_callable=AsyncMock) as get_rec,
        patch(
            f"{SERVICE}.enqueue_refresh_if_needed", new_callable=AsyncMock
        ) as enqueue,
    ):
        out = await _with_carrierok_sms_overlay(AsyncMock(), "3452424", response)
    assert out is response
    get_rec.assert_not_called()
    enqueue.assert_not_called()


@pytest.mark.asyncio
async def test_overlay_no_snapshot_returns_original() -> None:
    response = _response()
    with (
        patch(f"{SERVICE}.is_carrierok_enabled", return_value=True),
        patch(
            f"{SERVICE}.get_snapshot_record", new_callable=AsyncMock, return_value=None
        ),
        patch(f"{SERVICE}.enqueue_refresh_if_needed", new_callable=AsyncMock),
        patch(f"{SERVICE}.snapshot_from_record", return_value=None),
    ):
        out = await _with_carrierok_sms_overlay(AsyncMock(), "3452424", response)
    assert out is response


@pytest.mark.asyncio
async def test_overlay_merges_iss_and_marks_source_mixed() -> None:
    response = _response()
    snap = parse_profile_item(_full_profile())
    with (
        patch(f"{SERVICE}.is_carrierok_enabled", return_value=True),
        patch(
            f"{SERVICE}.get_snapshot_record",
            new_callable=AsyncMock,
            return_value=object(),
        ),
        patch(f"{SERVICE}.enqueue_refresh_if_needed", new_callable=AsyncMock),
        patch(f"{SERVICE}.snapshot_from_record", return_value=snap),
    ):
        out = await _with_carrierok_sms_overlay(AsyncMock(), "3452424", response)

    assert out is not response
    assert out.source == "mixed"
    assert out.sms_snapshot_date == "2026-08-31"
    assert out.carrier_overview is not None
    assert out.carrier_overview.iss_score == "45"
    assert out.carrier_overview.iss_recommendation == "PASS"
    assert out.carrier_overview.iss_recommendation_reason == "Sufficient Data"
    crash = next(i for i in out.basic_scores if i.category_key == "crash_indicator")
    assert crash.percentile == 88.0
    assert crash.exceeds_threshold is True
    assert response.source == "computed"
    assert response.carrier_overview is not None
    assert response.carrier_overview.iss_score == "10"


@pytest.mark.asyncio
async def test_overlay_creates_overview_when_missing() -> None:
    response = _response(carrier_overview=None)
    snap = parse_profile_item(_full_profile())
    with (
        patch(f"{SERVICE}.is_carrierok_enabled", return_value=True),
        patch(
            f"{SERVICE}.get_snapshot_record",
            new_callable=AsyncMock,
            return_value=object(),
        ),
        patch(f"{SERVICE}.enqueue_refresh_if_needed", new_callable=AsyncMock),
        patch(f"{SERVICE}.snapshot_from_record", return_value=snap),
    ):
        out = await _with_carrierok_sms_overlay(AsyncMock(), "3452424", response)

    assert out.carrier_overview is not None
    assert out.carrier_overview.iss_score == "45"
    assert out.carrier_overview.iss_recommendation == "PASS"


def test_invalidate_basics_caches_drops_both_dots() -> None:
    _basics_cache.clear()
    _basics_cache["111"] = _CachedBasics(data=_response(), expires_at=9e9)
    _basics_cache["222"] = _CachedBasics(data=_response(), expires_at=9e9)
    with (
        patch(
            "fleetmule_core.integrations.fmcsa.fmcsa_sms_output_service.clear_sms_output_cache"
        ) as sms,
        patch(
            "fleetmule_core.integrations.searchmule.clear_basics_percentiles_cache"
        ) as percentiles,
        patch(
            "fleetmule_core.integrations.searchmule.clear_basics_history_cache"
        ) as history,
    ):
        invalidate_basics_caches("111", "222", "", "111")
    assert "111" not in _basics_cache
    assert "222" not in _basics_cache
    assert sms.call_count == 2
    assert percentiles.call_count == 2
    # A sync that refreshes every other tab must not leave History serving
    # pre-sync numbers for up to 30 minutes.
    assert history.call_count == 2
    _basics_cache.clear()


def test_invalidate_basics_caches_drops_the_trajectory_profile() -> None:
    """Same for the Trajectory tab's SearchMule profile, once core carries it."""
    pytest.importorskip("fleetmule_core.integrations.searchmule.sms_profile")
    with patch(
        "fleetmule_core.integrations.searchmule.sms_profile.clear_sms_profile_cache"
    ) as trajectory:
        invalidate_basics_caches("111", "222", "", "111")
    assert trajectory.call_count == 2


def test_invalidate_basics_caches_survives_a_core_without_the_profile() -> None:
    """Before the pin bump: the other caches still drop, and nothing raises.

    An ``ImportError`` here is a 500 on a USDOT change that has already
    committed, and a sync that silently skips its CarrierOK refresh.
    """
    with (
        patch(
            "src.api.v1.endpoints.compliance._sms_profile_available",
            return_value=False,
        ),
        patch(
            "fleetmule_core.integrations.searchmule.clear_basics_history_cache"
        ) as history,
    ):
        invalidate_basics_caches("111")
    assert history.call_count == 1


@pytest.mark.asyncio
async def test_percentiles_falls_through_to_searchmule_when_carrierok_empty() -> None:
    client = MagicMock()
    client.usdot_number = "3452424"
    snap = parse_profile_item({"dot_number": "3452424"})
    searchmule = BasicsPercentilesResult(
        dot="3452424",
        basics=[
            BasicPercentileItem(
                category_key="unsafe_driving",
                label="Unsafe Driving",
                percentile=40.0,
                threshold=65,
                exceeds_threshold=False,
            )
        ],
        source="searchmule",
        snapshot_month="2026-08",
    )
    with (
        patch(f"{SERVICE}.is_carrierok_enabled", return_value=True),
        patch(
            f"{SERVICE}.get_snapshot_record",
            new_callable=AsyncMock,
            return_value=object(),
        ),
        patch(f"{SERVICE}.enqueue_refresh_if_needed", new_callable=AsyncMock),
        patch(f"{SERVICE}.snapshot_from_record", return_value=snap),
        patch(
            "fleetmule_core.integrations.searchmule.fetch_basics_percentiles",
            new_callable=AsyncMock,
            return_value=searchmule,
        ),
    ):
        out = await get_basic_percentiles(
            current_user=MagicMock(), client=client, db=AsyncMock()
        )

    assert out.available is True
    assert out.source == "searchmule"
    assert out.basics[0].percentile == 40.0


@pytest.mark.asyncio
async def test_percentiles_uses_carrierok_when_basics_present() -> None:
    client = MagicMock()
    client.usdot_number = "3452424"
    snap = parse_profile_item(_full_profile())
    with (
        patch(f"{SERVICE}.is_carrierok_enabled", return_value=True),
        patch(
            f"{SERVICE}.get_snapshot_record",
            new_callable=AsyncMock,
            return_value=object(),
        ),
        patch(f"{SERVICE}.enqueue_refresh_if_needed", new_callable=AsyncMock),
        patch(f"{SERVICE}.snapshot_from_record", return_value=snap),
        patch(
            "fleetmule_core.integrations.searchmule.fetch_basics_percentiles",
            new_callable=AsyncMock,
        ) as fetch,
    ):
        out = await get_basic_percentiles(
            current_user=MagicMock(), client=client, db=AsyncMock()
        )

    fetch.assert_not_called()
    assert out.available is True
    assert out.source == "carrierok"
    assert out.snapshot_month == "2026-08-31"
    by_key = {row.category_key: row for row in out.basics}
    assert by_key["unsafe_driving"].percentile == 72.0


# ---------------------------------------------------------------------------
# ISS + out-of-service tiers reach the response schema
# ---------------------------------------------------------------------------


def _iss_oos_profile(**overrides: object) -> dict:
    item = _full_profile()
    item.update(
        {
            "iss_value": "99",
            "iss_recommendation": "INSPECT",
            "iss_recommendation_reason": "High-Risk Carrier",
            "inspections_vehicle": "43",
            "inspections_vehicle_out_of_service": "14",
            "inspections_vehicle_out_of_service_pct": "0.326",
            "natl_avg_oos_vehicle": "0.2226",
            "oos_alert_vehicle": True,
            "inspections_driver": "120",
            "inspections_driver_out_of_service": "12",
            "inspections_driver_out_of_service_pct": "0.1",
            "natl_avg_oos_driver": "0.0667",
            "oos_alert_driver": True,
            "inspections_hazmat": "0",
            "inspections_hazmat_out_of_service": "0",
            "inspections_hazmat_out_of_service_pct": "0",
            "natl_avg_oos_hazmat": "0.0444",
            "oos_alert_hazmat": False,
        }
    )
    item.update(overrides)
    return item


async def _overlay(item: dict, response: ComplianceBasicsResponse | None = None):
    record = MagicMock(raw_payload=item)
    with (
        patch(f"{SERVICE}.is_carrierok_enabled", return_value=True),
        patch(
            f"{SERVICE}.get_snapshot_record",
            new_callable=AsyncMock,
            return_value=record,
        ),
        patch(f"{SERVICE}.enqueue_refresh_if_needed", new_callable=AsyncMock),
        patch(
            f"{SERVICE}.snapshot_from_record",
            return_value=parse_profile_item(item),
        ),
    ):
        return await _with_carrierok_sms_overlay(
            AsyncMock(), "3452424", response or _response()
        )


@pytest.mark.asyncio
async def test_overlay_puts_iss_band_and_threshold_on_the_overview() -> None:
    out = await _overlay(_iss_oos_profile())
    ov = out.carrier_overview
    assert ov.iss_numeric == 99
    assert ov.iss_threshold == 75
    assert ov.iss_band == "inspect"
    assert ov.iss_band_label == "Inspect"
    assert ov.iss_exceeds_threshold is True
    assert "weigh station" in ov.iss_band_meaning
    # The raw vendor strings still ship alongside the derived fields.
    assert ov.iss_score == "99"
    assert ov.iss_recommendation_reason == "High-Risk Carrier"


@pytest.mark.asyncio
async def test_overlay_emits_oos_tiers_with_national_averages() -> None:
    out = await _overlay(_iss_oos_profile())
    by_key = {t.tier_key: t for t in out.oos_tiers}
    assert set(by_key) == {"vehicle", "driver", "hazmat"}

    assert by_key["vehicle"].rate == pytest.approx(32.6)
    assert by_key["vehicle"].national_average == pytest.approx(22.26)
    assert by_key["vehicle"].above_national_average is True
    assert by_key["vehicle"].inspection_count == 43
    assert by_key["vehicle"].oos_count == 14


@pytest.mark.asyncio
async def test_overlay_reports_no_rate_for_a_tier_never_inspected() -> None:
    """0 inspections must not reach the client as a 0.0% out-of-service rate."""
    hazmat = {t.tier_key: t for t in (await _overlay(_iss_oos_profile())).oos_tiers}[
        "hazmat"
    ]
    assert hazmat.inspection_count == 0
    assert hazmat.rate is None
    assert hazmat.above_national_average is None
    # The benchmark still ships so the card can say what the bar is.
    assert hazmat.national_average == pytest.approx(4.44)


@pytest.mark.asyncio
async def test_overlay_without_iss_value_leaves_derived_fields_unset() -> None:
    item = _iss_oos_profile()
    del item["iss_value"]
    ov = (await _overlay(item)).carrier_overview
    assert ov.iss_numeric is None
    assert ov.iss_band is None
    assert ov.iss_exceeds_threshold is None


@pytest.mark.asyncio
async def test_overlay_leaves_oos_tiers_alone_when_vendor_reports_none() -> None:
    """A profile with no OOS fields must not blank tiers already on the response."""
    out = await _overlay(_full_profile())
    assert out.oos_tiers == []
