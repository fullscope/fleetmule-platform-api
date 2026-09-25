"""The people lists' date parameters, at either side of the fleetmule-core pin.

At a core that predates ENG-677 the lists take no date parameters and sort by
no issue date — the app has to import and answer exactly as before. Both halves
run here whatever the pin is.
"""

from __future__ import annotations

import importlib.util
from dataclasses import fields
from datetime import date

import pytest
from fastapi import HTTPException

from src.api.v1 import person_date_params as params
from src.api.v1.endpoints.candidates import _CANDIDATE_SORT_COLUMNS
from src.api.v1.endpoints.drivers import _DRIVER_SORT_COLUMNS
from tests.conftest import ENG677_IN_CORE, requires_eng677_core


def _bounds(**given: date) -> params._PersonDateRangeParams:
    # Built by hand, a FastAPI dependency holds its ``Query`` defaults.
    values = {f.name: None for f in fields(params._PersonDateRangeParams)}
    return params._PersonDateRangeParams(**{**values, **given})


class TestEitherSideOfThePin:
    def test_the_flag_is_the_installed_core(self) -> None:
        found = importlib.util.find_spec("fleetmule_core.services.person_date_filters")
        assert params.PERSON_DATE_FILTERS_IN_CORE is (found is not None)
        assert params.PERSON_DATE_FILTERS_IN_CORE is ENG677_IN_CORE

    def test_the_lists_take_the_class_the_core_supports(self) -> None:
        expected = (
            params._PersonDateRangeParams
            if params.PERSON_DATE_FILTERS_IN_CORE
            else params._NoDateRangeParams
        )
        assert params.PersonDateRangeParams is expected

    def test_an_older_core_filters_nothing(self) -> None:
        assert params._NoDateRangeParams().service_kwargs() == {}

    def test_both_lists_sort_by_every_date_they_filter_on(self) -> None:
        """The drivers agent is taught one set of names for both, so the set
        is read off the parameters rather than listed again here."""
        dates = {
            f.name.rsplit("_", 1)[0] for f in fields(params._PersonDateRangeParams)
        }
        if params.LICENSE_ISSUE_DATE_COLUMN is None:
            dates.discard("license_issue_date")
        assert len(dates) >= 3
        assert dates <= set(_DRIVER_SORT_COLUMNS)
        assert dates <= set(_CANDIDATE_SORT_COLUMNS)

    @requires_eng677_core
    def test_the_parameters_are_the_columns_the_core_filters_on(self) -> None:
        """Both directions: a column core gains needs a parameter here, and a
        parameter core does not know is a 500 at the call."""
        from fleetmule_core.services.person_date_filters import (
            FILTERABLE_DATE_COLUMNS,
        )

        asked = {
            f.name.rsplit("_", 1)[0] for f in fields(params._PersonDateRangeParams)
        }
        assert asked == set(FILTERABLE_DATE_COLUMNS)

    def test_the_issue_date_sorts_only_where_the_column_exists(self) -> None:
        has_column = params.LICENSE_ISSUE_DATE_COLUMN is not None
        assert ("license_issue_date" in _DRIVER_SORT_COLUMNS) is has_column
        assert ("license_issue_date" in _CANDIDATE_SORT_COLUMNS) is has_column
        assert all(column is not None for column in _DRIVER_SORT_COLUMNS.values())


@requires_eng677_core
class TestTheFilters:
    def test_no_bounds_passes_nothing_to_the_service(self) -> None:
        assert _bounds().service_kwargs() == {}

    def test_bounds_reach_the_service(self) -> None:
        kwargs = _bounds(date_of_hire_from=date(2025, 10, 25)).service_kwargs()
        assert kwargs["date_filters"].date_of_hire_from == date(2025, 10, 25)

    def test_an_inverted_range_is_a_422(self) -> None:
        with pytest.raises(HTTPException) as refused:
            _bounds(
                license_expiry_from=date(2027, 1, 1),
                license_expiry_to=date(2026, 1, 1),
            ).service_kwargs()
        assert refused.value.status_code == 422
        assert "license_expiry_from" in refused.value.detail
