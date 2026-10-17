"""This repo's copy of the email rule agrees with fleetmule-core's (ENG-1023).

``src/utils/email_address.py`` exists only because the pinned core predates
``fleetmule_core.utils.email_address``. Two copies of one rule drift, so once
the installed core has its copy, they are compared here; with the pin bump the
local one is deleted and this test with it.
"""

import pytest

from src.utils.email_address import normalize_email, normalize_email_field

_SAMPLES = [
    "plain@example.com",
    "John.Doe@Example.COM",
    "  padded@example.com\t\n",
    "MiXeD+tag@Sub.Example.Org",
    "ünïcode@Example.com",
]


@pytest.mark.parametrize("raw", _SAMPLES)
def test_trims_and_lowercases(raw: str):
    assert normalize_email(raw) == raw.strip().lower()


def test_the_field_validator_leaves_non_strings_for_the_type_check():
    assert normalize_email_field(None) is None
    assert normalize_email_field(42) == 42
    assert normalize_email_field(" A@B.C ") == "a@b.c"


@pytest.mark.parametrize("raw", _SAMPLES)
def test_agrees_with_fleetmule_core(raw: str):
    core = pytest.importorskip(
        "fleetmule_core.utils.email_address",
        reason="the installed fleetmule-core predates ENG-1023",
    )
    assert normalize_email(raw) == core.normalize_email(raw)
