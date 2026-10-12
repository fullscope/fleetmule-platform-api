"""The one canonicaliser for a document request's types (B7-04).

The request route stores with it and the public upload page reads, matches
and gates with it, so rows written before canonicalisation still work.
"""

import pytest

from src.services.document_request_types import (
    canonical_request_types,
    filed_type,
    normalise_type_key,
    request_type_key,
)


@pytest.mark.parametrize(
    ("raw", "key"),
    [
        ("Drug Test", "drug_test"),
        ("W-9", "w_9"),
        ("  medical--card ", "medical_card"),
        ("Road_test", "road_test"),
        ("CDL Front", "cdl_front"),
    ],
)
def test_keys_ignore_case_and_separators(raw: str, key: str):
    assert normalise_type_key(raw) == key


def test_dialog_ids_and_typed_spellings_become_slot_names():
    assert canonical_request_types(
        ["cdl", "Medical Card", "medical-card", "W-9", "w9", "Drug Test", "mvr"]
    ) == [
        "CDL Front",
        "CDL Back",
        "Medical card",
        "W-9 tax form",
        "Pre-employment drug test results",
        "Pre-hire MVR report",
    ]


def test_unknown_types_pass_through_and_blanks_are_dropped():
    assert canonical_request_types(
        ["Lease", " ", "LEASE", None, "Lease agreement"]
    ) == [
        "Lease",
        "Lease agreement",
    ]


def test_an_alias_naming_one_slot_matches_that_slot():
    assert request_type_key("medical_card") == request_type_key("Medical card")
    assert request_type_key("mvr") == request_type_key("Pre-hire MVR report")
    assert request_type_key("cdl front") == request_type_key("CDL Front")


def test_cdl_names_two_slots_so_it_matches_neither():
    assert request_type_key("cdl") not in {
        request_type_key("CDL Front"),
        request_type_key("CDL Back"),
    }


@pytest.mark.parametrize(
    ("sent", "stored"),
    [
        ("medical_card", "Medical card"),
        ("Medical Card", "Medical card"),
        ("w9", "W-9 tax form"),
        ("mvr", "Pre-hire MVR report"),
        ("clearinghouse_query", "Clearinghouse pre-employment query result"),
        ("cdl", "cdl"),
        ("CDL Front", "CDL Front"),
        ("other", "other"),
    ],
)
def test_filed_type_stores_single_slot_aliases_as_their_slot(sent, stored):
    assert filed_type(sent) == stored
