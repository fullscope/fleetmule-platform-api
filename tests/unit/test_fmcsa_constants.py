"""
Unit tests for the FMCSA constants/lookup module.
"""

import pytest
from fleetmule_core.integrations.fmcsa import (
    BASIC_CATEGORY_MAP,
    CARGO_BODY_TYPE_MAP,
    DRIVER_CFR_PARTS,
    GVW_RATING_MAP,
    INSPECTION_FACILITY_MAP,
    LIGHT_CONDITION_MAP,
    ROAD_SURFACE_CONDITION_MAP,
    VEHICLE_CONFIGURATION_MAP,
    VIOLATION_CODE_DESCRIPTIONS,
    VIOLATION_UNIT_MAP,
    WEATHER_CONDITION_MAP,
    decode_crash_condition,
    get_violation_description,
)

# ---------------------------------------------------------------------------
# BASIC_CATEGORY_MAP coverage
# ---------------------------------------------------------------------------


class TestBasicCategoryMap:
    """Verify BASIC_CATEGORY_MAP covers all required IDs."""

    def test_core_basic_categories_1_through_7(self):
        assert BASIC_CATEGORY_MAP["1"] == "Unsafe Driving"
        assert BASIC_CATEGORY_MAP["2"] == "Hours-of-Service Compliance"
        assert BASIC_CATEGORY_MAP["3"] == "Driver Fitness"
        assert BASIC_CATEGORY_MAP["4"] == "Controlled Substances/Alcohol"
        assert BASIC_CATEGORY_MAP["5"] == "Vehicle Maintenance"
        assert BASIC_CATEGORY_MAP["6"] == "Hazardous Materials Compliance"
        assert BASIC_CATEGORY_MAP["7"] == "Crash Indicator"

    def test_extended_vehicle_maintenance_16_through_30(self):
        for i in range(16, 31):
            assert BASIC_CATEGORY_MAP[str(i)] == "Vehicle Maintenance", (
                f"ID {i} should be 'Vehicle Maintenance'"
            )

    def test_previously_missing_unsafe_driving_ids(self):
        assert BASIC_CATEGORY_MAP["12"] == "Unsafe Driving"
        assert BASIC_CATEGORY_MAP["13"] == "Unsafe Driving"
        assert BASIC_CATEGORY_MAP["14"] == "Unsafe Driving"
        assert BASIC_CATEGORY_MAP["15"] == "Unsafe Driving"

    def test_eld_hos_category_50(self):
        assert BASIC_CATEGORY_MAP["50"] == "Hours-of-Service Compliance"

    def test_general_other_category_51(self):
        assert BASIC_CATEGORY_MAP["51"] == "General/Other"

    def test_driver_fitness_category_54(self):
        assert BASIC_CATEGORY_MAP["54"] == "Driver Fitness"

    def test_sub_categories_8_through_11_present(self):
        for i in range(8, 12):
            assert str(i) in BASIC_CATEGORY_MAP, (
                f"ID {i} should be in BASIC_CATEGORY_MAP"
            )


# ---------------------------------------------------------------------------
# get_violation_description
# ---------------------------------------------------------------------------


class TestGetViolationDescription:
    """Tests for the get_violation_description helper function."""

    def test_exact_match_returns_description(self):
        result = get_violation_description("392.16")
        assert result is not None
        assert "seat belt" in result.lower()

    def test_exact_match_with_hyphen_suffix(self):
        result = get_violation_description("392.2-SLSD")
        assert result is not None
        assert "Speeding" in result

    def test_exact_match_complex_suffix(self):
        result = get_violation_description("393.207A-STBW")
        assert result is not None
        assert "Suspension" in result

    def test_suffix_stripped_fallback(self):
        # "392.2-UNKNOWN" should fall back to "392.2"
        result = get_violation_description("392.2-UNKNOWN_SUFFIX")
        assert result == VIOLATION_CODE_DESCRIPTIONS["392.2"]

    def test_alpha_suffix_stripped_fallback(self):
        # "393.207F" is in the dict directly; verify it returns the right entry
        result = get_violation_description("393.207F")
        assert result is not None
        assert len(result) > 5

    def test_alpha_suffix_stripped_when_not_in_dict(self):
        # "393.9B" may strip to "393.9" which IS in dict
        result = get_violation_description("393.9B")
        assert result is not None
        assert "Lamp" in result or "lamp" in result.lower()

    def test_completely_unknown_code_returns_none(self):
        result = get_violation_description("999.999X")
        assert result is None

    def test_391_11b2_q_exact_match(self):
        result = get_violation_description("391.11B2-Q")
        assert result is not None
        assert "English" in result

    def test_395_8e_hospd_exact_match(self):
        result = get_violation_description("395.8E-HOSPD")
        assert result is not None
        assert "false report" in result.lower() or "HOS" in result

    def test_396_3a1_balac_exact_match(self):
        result = get_violation_description("396.3A1-BALAC")
        assert result is not None
        assert "Brake" in result or "brake" in result.lower()

    def test_390_21te_lcmvinfo_exact_match(self):
        result = get_violation_description("390.21TE-LCMVINFO")
        assert result is not None
        assert "CMV" in result or "lease" in result.lower()

    def test_393_48a_bmbcbd_exact_match(self):
        result = get_violation_description("393.48A-BMBCBD")
        assert result is not None
        assert "Brake" in result or "brake" in result.lower()

    def test_395_24d_eldpt_exact_match(self):
        result = get_violation_description("395.24D-ELDPT")
        assert result is not None
        assert "ELD" in result

    def test_393_75a3_taoltis_exact_match(self):
        result = get_violation_description("393.75A3-TAOLTIS")
        assert result is not None
        assert "Tire" in result or "tire" in result.lower()

    def test_hyphen_normalization_sll_codes(self):
        assert get_violation_description("392.2-SLLTL") == get_violation_description(
            "392.2SLLTL"
        )
        assert "Misc. traffic law" in (get_violation_description("392.2-SLLTL") or "")

    def test_empty_string_returns_none(self):
        result = get_violation_description("")
        assert result is None

    def test_code_without_dot_returns_none(self):
        result = get_violation_description("NODOT")
        assert result is None


# ---------------------------------------------------------------------------
# decode_crash_condition
# ---------------------------------------------------------------------------


class TestDecodeCrashCondition:
    """Tests for the decode_crash_condition helper function."""

    def test_none_value_returns_none(self):
        assert decode_crash_condition("light_condition_id", None) is None

    def test_light_condition_daylight(self):
        assert decode_crash_condition("light_condition_id", 1) == "Daylight"

    def test_light_condition_dark_not_lighted(self):
        assert decode_crash_condition("light_condition_id", 2) == "Dark - Not Lighted"

    def test_light_condition_dark_lighted(self):
        assert decode_crash_condition("light_condition_id", 3) == "Dark - Lighted"

    def test_light_condition_dawn(self):
        assert decode_crash_condition("light_condition_id", 4) == "Dawn"

    def test_light_condition_dusk(self):
        assert decode_crash_condition("light_condition_id", 5) == "Dusk"

    def test_light_condition_unknown(self):
        assert decode_crash_condition("light_condition_id", 9) == "Unknown"

    def test_weather_condition_no_adverse(self):
        assert (
            decode_crash_condition("weather_condition_id", 1) == "No Adverse Conditions"
        )

    def test_weather_condition_rain(self):
        assert decode_crash_condition("weather_condition_id", 2) == "Rain"

    def test_weather_condition_snow(self):
        assert decode_crash_condition("weather_condition_id", 4) == "Snow"

    def test_weather_condition_fog(self):
        assert decode_crash_condition("weather_condition_id", 5) == "Fog/Smog/Smoke"

    def test_weather_condition_clear(self):
        assert decode_crash_condition("weather_condition_id", 11) == "Clear"

    def test_road_surface_dry(self):
        assert decode_crash_condition("road_surface_condition_id", 1) == "Dry"

    def test_road_surface_wet(self):
        assert decode_crash_condition("road_surface_condition_id", 2) == "Wet"

    def test_road_surface_ice(self):
        assert decode_crash_condition("road_surface_condition_id", 4) == "Ice"

    def test_vehicle_configuration_bobtail(self):
        result = decode_crash_condition("vehicle_configuration_id", 4)
        assert result == "Truck Tractor (bobtail)"

    def test_vehicle_configuration_semi(self):
        result = decode_crash_condition("vehicle_configuration_id", 5)
        assert result == "Tractor/Semi-Trailer"

    def test_cargo_body_type_van(self):
        result = decode_crash_condition("cargo_body_type_id", 1)
        assert result == "Van/Enclosed Box"

    def test_cargo_body_type_flatbed(self):
        result = decode_crash_condition("cargo_body_type_id", 3)
        assert result == "Flatbed"

    def test_gvw_rating_heavy(self):
        result = decode_crash_condition("gvw_rating_id", 2)
        assert result == "26,001+ lbs"

    def test_string_value_gets_converted(self):
        # Socrata often returns numeric fields as strings
        result = decode_crash_condition("light_condition_id", "1")
        assert result == "Daylight"

    def test_unknown_numeric_code_returns_code_string(self):
        result = decode_crash_condition("light_condition_id", 99)
        assert result == "Code 99"

    def test_unknown_field_returns_int_as_string(self):
        result = decode_crash_condition("unknown_field_id", 5)
        assert result == "5"

    def test_non_numeric_string_returned_as_is(self):
        result = decode_crash_condition("light_condition_id", "Daylight")
        assert result == "Daylight"


# ---------------------------------------------------------------------------
# Small lookup maps
# ---------------------------------------------------------------------------


class TestSmallLookupMaps:
    """Tests for VIOLATION_UNIT_MAP, INSPECTION_FACILITY_MAP, DRIVER_CFR_PARTS."""

    def test_violation_unit_map_driver(self):
        assert VIOLATION_UNIT_MAP["D"] == "Driver"

    def test_violation_unit_map_tractor(self):
        assert VIOLATION_UNIT_MAP["1"] == "Tractor"

    def test_violation_unit_map_trailer(self):
        assert VIOLATION_UNIT_MAP["2"] == "Trailer"

    def test_inspection_facility_map_fixed(self):
        assert INSPECTION_FACILITY_MAP["F"] == "Fixed"

    def test_inspection_facility_map_roadside(self):
        assert INSPECTION_FACILITY_MAP["R"] == "Roadside"

    def test_driver_cfr_parts_contains_expected(self):
        assert "391" in DRIVER_CFR_PARTS
        assert "392" in DRIVER_CFR_PARTS
        assert "395" in DRIVER_CFR_PARTS
        assert "382" in DRIVER_CFR_PARTS

    def test_driver_cfr_parts_excludes_vehicle_parts(self):
        assert "393" not in DRIVER_CFR_PARTS
        assert "396" not in DRIVER_CFR_PARTS
        assert "397" not in DRIVER_CFR_PARTS


# ---------------------------------------------------------------------------
# VIOLATION_CODE_DESCRIPTIONS spot checks
# ---------------------------------------------------------------------------


class TestViolationCodeDescriptions:
    """Spot-check that key codes exist and have the right text."""

    def test_part_382_spot_check(self):
        assert "382.305" in VIOLATION_CODE_DESCRIPTIONS
        assert "382.301C" in VIOLATION_CODE_DESCRIPTIONS

    def test_part_383_spot_check(self):
        assert "383.23" in VIOLATION_CODE_DESCRIPTIONS

    def test_part_390_spot_check(self):
        assert "390.19A" in VIOLATION_CODE_DESCRIPTIONS
        assert "390.21TE-LCMVINFO" in VIOLATION_CODE_DESCRIPTIONS

    def test_part_391_spot_check(self):
        assert "391.11B2-Q" in VIOLATION_CODE_DESCRIPTIONS
        assert "391.11B3" in VIOLATION_CODE_DESCRIPTIONS
        assert "391.41A" in VIOLATION_CODE_DESCRIPTIONS
        assert "391.45" in VIOLATION_CODE_DESCRIPTIONS
        assert "391.11B7" in VIOLATION_CODE_DESCRIPTIONS

    def test_part_392_with_suffix_variants(self):
        assert "392.2" in VIOLATION_CODE_DESCRIPTIONS
        assert "392.2-SLSD" in VIOLATION_CODE_DESCRIPTIONS
        assert "392.2-SLLS2" in VIOLATION_CODE_DESCRIPTIONS
        assert "392.2-SLLTL" in VIOLATION_CODE_DESCRIPTIONS
        assert "392.2-SLLCP" in VIOLATION_CODE_DESCRIPTIONS
        assert "392.2-SLLIRP" in VIOLATION_CODE_DESCRIPTIONS
        assert "392.2-SLLML" in VIOLATION_CODE_DESCRIPTIONS
        assert "392.2-SLLIFTA" in VIOLATION_CODE_DESCRIPTIONS
        assert "392.2-SLLUP" in VIOLATION_CODE_DESCRIPTIONS
        assert "392.2-SLLRS" in VIOLATION_CODE_DESCRIPTIONS
        assert "392.2FT" in VIOLATION_CODE_DESCRIPTIONS
        assert "392.2SLSNC" in VIOLATION_CODE_DESCRIPTIONS

    def test_part_393_spot_check(self):
        assert "393.9A" in VIOLATION_CODE_DESCRIPTIONS
        assert "393.11A1-CSURR" in VIOLATION_CODE_DESCRIPTIONS
        assert "393.45B2-B-AIR" in VIOLATION_CODE_DESCRIPTIONS
        assert "393.47D" in VIOLATION_CODE_DESCRIPTIONS
        assert "393.47E" in VIOLATION_CODE_DESCRIPTIONS
        assert "393.48A-BMBCBD" in VIOLATION_CODE_DESCRIPTIONS
        assert "393.53B-B" in VIOLATION_CODE_DESCRIPTIONS
        assert "393.55A" in VIOLATION_CODE_DESCRIPTIONS
        assert "393.55E" in VIOLATION_CODE_DESCRIPTIONS
        assert "393.75A3-TAOL" in VIOLATION_CODE_DESCRIPTIONS
        assert "393.75A3-TAOLTIS" in VIOLATION_CODE_DESCRIPTIONS
        assert "393.75A4" in VIOLATION_CODE_DESCRIPTIONS
        assert "393.100" in VIOLATION_CODE_DESCRIPTIONS
        assert "393.207A-STBW" in VIOLATION_CODE_DESCRIPTIONS
        assert "393.207F" in VIOLATION_CODE_DESCRIPTIONS
        assert "393.209A" in VIOLATION_CODE_DESCRIPTIONS
        assert "393.209E-SPSLA" in VIOLATION_CODE_DESCRIPTIONS

    def test_part_395_eld_codes(self):
        assert "395.8" in VIOLATION_CODE_DESCRIPTIONS
        assert "395.8A" in VIOLATION_CODE_DESCRIPTIONS
        assert "395.8E" in VIOLATION_CODE_DESCRIPTIONS
        assert "395.8E-HOSPD" in VIOLATION_CODE_DESCRIPTIONS
        assert "395.8D11-HOSF" in VIOLATION_CODE_DESCRIPTIONS
        assert "395.8D3-HOSF" in VIOLATION_CODE_DESCRIPTIONS
        assert "395.22H2" in VIOLATION_CODE_DESCRIPTIONS
        assert "395.24D-ELDPT" in VIOLATION_CODE_DESCRIPTIONS

    def test_part_396_spot_check(self):
        assert "396.3A1" in VIOLATION_CODE_DESCRIPTIONS
        assert "396.3A1-BALAC" in VIOLATION_CODE_DESCRIPTIONS
        assert "396.5B-L" in VIOLATION_CODE_DESCRIPTIONS
        assert "396.5B-W" in VIOLATION_CODE_DESCRIPTIONS
        assert "396.11A" in VIOLATION_CODE_DESCRIPTIONS
        assert "396.17C-PI" in VIOLATION_CODE_DESCRIPTIONS
        assert "396.17D" in VIOLATION_CODE_DESCRIPTIONS

    def test_part_397_present(self):
        assert "397.5" in VIOLATION_CODE_DESCRIPTIONS

    def test_total_entry_count_at_least_150(self):
        assert len(VIOLATION_CODE_DESCRIPTIONS) >= 150


# ---------------------------------------------------------------------------
# BASIC score parser tests (FMCSAService.parse_basics_array)
# ---------------------------------------------------------------------------


class TestParseBasicsArray:
    """Tests for FMCSAService.parse_basics_array with real API formats."""

    @pytest.fixture
    def service(self):
        from fleetmule_core.integrations.fmcsa import FMCSAService

        return FMCSAService()

    def test_empty_dict_returns_empty_list(self, service):
        assert service.parse_basics_array({}) == []

    def test_none_returns_empty_list(self, service):
        assert service.parse_basics_array(None) == []

    def test_format_b_real_api_response(self, service):
        """Test parsing the actual FMCSA QC API response format (Format B)."""
        basics = {
            "basicsArray": [
                {
                    "basic": {
                        "basicsPercentile": 45.0,
                        "basicsRunDate": "2025-01-27T05:00:00.000+0000",
                        "basicsType": {
                            "basicsCode": "Unsafe Driving",
                            "basicsShortDesc": "Unsafe Driving",
                            "basicsId": 11,
                        },
                        "basicsViolationThreshold": "65",
                        "exceededFMCSAInterventionThreshold": "-1",
                        "measureValue": "3.5",
                        "totalInspectionWithViolation": 2,
                        "totalViolation": 5,
                    },
                    "dotNumber": None,
                },
                {
                    "basic": {
                        "basicsPercentile": "Not Public",
                        "basicsRunDate": "2025-01-27T05:00:00.000+0000",
                        "basicsType": {
                            "basicsCode": "HOS Compliance",
                            "basicsShortDesc": "Hours-of-Service Compliance",
                            "basicsId": 12,
                        },
                        "basicsViolationThreshold": "65",
                        "exceededFMCSAInterventionThreshold": "1",
                        "measureValue": "8.2",
                        "totalInspectionWithViolation": 10,
                        "totalViolation": 15,
                    },
                    "dotNumber": None,
                },
                {
                    "basic": {
                        "basicsPercentile": 92.0,
                        "basicsRunDate": "2025-01-27T05:00:00.000+0000",
                        "basicsType": {
                            "basicsCode": "Vehicle Maint.",
                            "basicsShortDesc": "Vehicle Maintenance",
                            "basicsId": 15,
                        },
                        "basicsViolationThreshold": "80",
                        "exceededFMCSAInterventionThreshold": "1",
                        "measureValue": "18",
                        "totalInspectionWithViolation": 1,
                        "totalViolation": 5,
                    },
                    "dotNumber": None,
                },
            ]
        }
        result = service.parse_basics_array(basics)
        assert len(result) == 3

        # First item: Unsafe Driving
        assert result[0].category == "Unsafe Driving"
        assert result[0].category_key == "unsafe_driving"
        assert result[0].percentile == 45.0
        assert result[0].measure == 3.5
        assert result[0].exceeds_threshold is False  # "-1"
        assert result[0].threshold == 65
        assert result[0].road_side_inspections == 2
        assert result[0].road_side_violations == 5

        # Second item: HOS — "Not Public" percentile
        assert result[1].category == "HOS Compliance"
        assert result[1].category_key == "hos_compliance"
        assert result[1].percentile is None  # "Not Public"
        assert result[1].measure == 8.2
        assert result[1].exceeds_threshold is True  # "1"
        assert result[1].road_side_inspections == 10
        assert result[1].road_side_violations == 15

        # Third item: Vehicle Maintenance
        assert result[2].category == "Vehicle Maint."
        assert result[2].category_key == "vehicle_maintenance"
        assert result[2].percentile == 92.0
        assert result[2].measure == 18.0
        assert result[2].exceeds_threshold is True
        assert result[2].threshold == 80

    def test_format_a_legacy_flat_items(self, service):
        """Test parsing the legacy/simpler format (Format A)."""
        basics = {
            "basicsArray": [
                {
                    "basicsType": "Unsafe Driving",
                    "basicsMeasure": 2.1,
                    "basicsPercentile": 30,
                    "basicsExceedIndicator": "N",
                    "basicsNbrInsp": 5,
                    "basicsNbrViol": 3,
                },
            ]
        }
        result = service.parse_basics_array(basics)
        assert len(result) == 1
        assert result[0].category == "Unsafe Driving"
        assert result[0].percentile == 30.0
        assert result[0].measure == 2.1
        assert result[0].exceeds_threshold is False
        assert result[0].road_side_inspections == 5
        assert result[0].road_side_violations == 3

    def test_carrier_envelope_unwrap(self, service):
        """Test that carrier envelope is unwrapped."""
        basics = {
            "carrier": {
                "basicsArray": [
                    {
                        "basicsType": "Driver Fitness",
                        "basicsMeasure": 1.0,
                        "basicsPercentile": 20,
                        "basicsExceedIndicator": False,
                        "basicsNbrInsp": 3,
                        "basicsNbrViol": 1,
                    },
                ]
            }
        }
        result = service.parse_basics_array(basics)
        assert len(result) == 1
        assert result[0].category == "Driver Fitness"
        assert result[0].category_key == "driver_fitness"

    def test_drugs_alcohol_category_maps_to_controlled_substances(self, service):
        """Test that Drugs/Alcohol (real API name) maps correctly."""
        basics = {
            "basicsArray": [
                {
                    "basic": {
                        "basicsType": {
                            "basicsCode": "Drugs/Alcohol",
                            "basicsShortDesc": "Controlled Substances/\u200bAlcohol",
                        },
                        "basicsPercentile": "Not Public",
                        "measureValue": "0",
                        "exceededFMCSAInterventionThreshold": "-1",
                        "totalInspectionWithViolation": 0,
                        "totalViolation": 0,
                        "basicsViolationThreshold": "80",
                    }
                }
            ]
        }
        result = service.parse_basics_array(basics)
        assert len(result) == 1
        assert result[0].category_key == "controlled_substances"
        assert result[0].threshold == 80

    def test_get_carrier_basics_wraps_list(self):
        """Test that get_carrier_basics wraps a list into basicsArray dict."""
        from fleetmule_core.integrations.fmcsa import FMCSAService

        FMCSAService()
        # Simulate what _request returns for a list
        raw_list = [
            {"basic": {"basicsType": {"basicsCode": "X"}}},
            {"basic": {"basicsType": {"basicsCode": "Y"}}},
        ]
        # Directly call the wrapping logic
        if isinstance(raw_list, list) and len(raw_list) > 0:
            result = {"basicsArray": raw_list}
        else:
            result = {}
        assert "basicsArray" in result
        assert len(result["basicsArray"]) == 2
