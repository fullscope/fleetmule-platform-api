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
        "inspections_vehicle_out_of_service_pct": "0.24",
        "natl_avg_oos_vehicle": "0.2226",
        "oos_alert_vehicle": True,
        "inspections_driver_out_of_service_pct": "0.009",
        "natl_avg_oos_driver": "0.0667",
        "oos_alert_driver": False,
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
    assert out.inspections_vehicle_oos_rate == 24.0
    assert out.vehicle_oos_above_average is True
    assert out.inspections_driver_oos_rate == pytest.approx(0.9)
    assert out.driver_oos_above_average is False
    assert out.carrier_overview.vehicle_oos_rate_national_average == "22.3"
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


@pytest.mark.asyncio
async def test_overlay_preserves_existing_oos_when_snapshot_has_none() -> None:
    response = _response(
        inspections_vehicle_oos_rate=15.5,
        inspections_driver_oos_rate=8.3,
        vehicle_oos_above_average=False,
    )
    snap = parse_profile_item({"dot_number": "3452424", "iss_value": "60"})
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

    assert out.inspections_vehicle_oos_rate == 15.5
    assert out.inspections_driver_oos_rate == 8.3
    assert out.vehicle_oos_above_average is False
    assert out.carrier_overview is not None
    assert out.carrier_overview.iss_score == "60"


@pytest.mark.asyncio
async def test_overlay_driver_sub_one_percent_stays_sub_one_percent() -> None:
    """0.009 decimal → 0.9%. Must not become 90% anywhere on the response."""
    response = _response(inspections_driver_oos_rate=5.0)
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

    assert out.inspections_driver_oos_rate == pytest.approx(0.9)
    assert out.inspections_driver_oos_rate < 1.5
    assert out.driver_oos_above_average is False
    assert out.driver_oos_national_average == pytest.approx(6.67)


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
    ):
        invalidate_basics_caches("111", "222", "", "111")
    assert "111" not in _basics_cache
    assert "222" not in _basics_cache
    assert sms.call_count == 2
    assert percentiles.call_count == 2
    _basics_cache.clear()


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
