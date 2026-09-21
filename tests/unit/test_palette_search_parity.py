"""Parity between the palette search predicates and how they are described.

``PALETTE_SEARCH_DESCRIPTION`` is published on the ``q`` parameter, so it
reaches OpenAPI and the generated agent tool schema. A caller that believes a
column is searchable when the predicate never touches it reads an empty result
as "no such record", which is the failure this pairing exists to prevent.

Expectations are derived from the compiled predicates rather than listed by
hand — the drift that happens is a column added to the SQL and forgotten in
the prose, which a hand-kept list cannot see.
"""

import re

from fleetmule_core.db.utils import DATE_SEARCH_TERM_HELP
from sqlalchemy.dialects import postgresql
from sqlmodel import or_

from src.api.v1.endpoints.search import (
    PALETTE_SEARCH_DESCRIPTION,
    _driver_search_conditions,
    _ilike_pattern,
    _vehicle_search_conditions,
)

# How the description has to refer to each column a predicate can match. A
# column missing from this map fails the test rather than passing silently.
COLUMN_WORDS = {
    "drivers.first_name": "first name",
    "drivers.last_name": "last name",
    "drivers.middle_name": "middle name",
    "drivers.email": "email",
    "drivers.phone": "phone",
    "drivers.license_number": "cdl",
    "drivers.date_of_birth": "date of birth",
    "vehicles.unit_number": "unit number",
    "vehicles.vin": "vin",
    "vehicles.make": "make",
    "vehicles.model": "model",
    "vehicles.license_plate": "license plate",
    "vehicles.notes": "notes",
}

# Columns the description mentions that the predicates deliberately do NOT
# match. A scope decision, not a derivation: the test below pins it to exactly
# the mapped columns the SQL leaves out, so moving one in or out forces the
# decision to be made again rather than drifting.
NOT_MATCHED = frozenset({"drivers.middle_name"})


def _sql(conditions) -> str:
    return str(
        or_(*conditions).compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
        )
    )


def _columns(sql: str) -> set[str]:
    return set(re.findall(r"((?:drivers|vehicles)\.\w+)", sql))


class TestPaletteSearchParity:
    def test_every_searched_column_is_named_in_the_description(self):
        """The direction that catches real drift: a column added to a
        predicate whose prose nobody updated."""
        # A date term so the date-of-birth branch is present too.
        searched = _columns(_sql(_driver_search_conditions("02/01/1994")))
        searched |= _columns(_sql(_vehicle_search_conditions("TRK-1")))
        described = PALETTE_SEARCH_DESCRIPTION.lower()
        for column in sorted(searched):
            assert column in COLUMN_WORDS, (
                f"{column} is searchable but this test does not know what to "
                f"call it — add it to COLUMN_WORDS and to the description"
            )
            assert COLUMN_WORDS[column] in described, (
                f"{column} is searchable but PALETTE_SEARCH_DESCRIPTION never "
                f"mentions it, so callers cannot know to use it"
            )

    def test_the_unmatched_columns_are_exactly_the_disclaimed_one(self):
        """The other direction, which the test above cannot see. A column that
        quietly stops being searched leaves prose promising a match that is
        gone — and a real record then reads as absent, which is the whole
        failure this pairing exists to prevent."""
        searched = _columns(_sql(_driver_search_conditions("02/01/1994")))
        searched |= _columns(_sql(_vehicle_search_conditions("TRK-1")))
        assert set(COLUMN_WORDS) - searched == NOT_MATCHED

    def test_middle_name_is_disclaimed_and_really_unsearched(self):
        """Both halves matter: prose that disclaims a matched column sends
        callers away from a question this could have answered."""
        assert "middle name is not matched" in PALETTE_SEARCH_DESCRIPTION.lower()
        assert "drivers.middle_name" not in _sql(_driver_search_conditions("Mugisha"))

    def test_date_term_adds_a_date_of_birth_equality(self):
        sql = _sql(_driver_search_conditions("02/01/1994"))
        assert "drivers.date_of_birth = '1994-02-01'" in sql

    def test_non_date_term_adds_no_date_of_birth_clause(self):
        """A name must not silently constrain on a date column."""
        assert "date_of_birth" not in _sql(_driver_search_conditions("Ezekiel"))

    def test_description_carries_the_generated_date_format_help(self):
        """Spelling the formats out again here is how they go stale."""
        assert DATE_SEARCH_TERM_HELP in PALETTE_SEARCH_DESCRIPTION

    def test_terms_are_escaped_before_they_reach_ilike(self):
        """A wildcard typed into the palette must match itself, not everything.
        Asserted on the builder rather than the compiled SQL, whose literal
        rendering doubles every ``%`` and hides what was escaped."""
        assert _ilike_pattern("100%") == r"%100\%%"
