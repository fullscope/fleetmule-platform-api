"""Unit tests for ``_billing_address_fields`` in permit_automation.

The permit card carries its own billing address (portals run AVS against it).
Each field independently falls back to the carrier's saved address so cards
saved before the address columns existed keep working exactly as before.
"""

from __future__ import annotations

from src.workers.tasks.permit_automation import _billing_address_fields

CARRIER = {
    "carrier_address": "1 Carrier Way",
    "carrier_city": "Albuquerque",
    "carrier_state": "NM",
    "carrier_zip": "87101",
}


class TestBillingAddressFields:
    def test_card_address_wins_over_carrier(self):
        assert _billing_address_fields(
            card_address="500 Card St",
            card_city="Santa Fe",
            card_state="NM",
            card_zip="87501",
            **CARRIER,
        ) == {
            "billing_address": "500 Card St",
            "billing_city": "Santa Fe",
            "billing_state": "NM",
            "billing_zip": "87501",
        }

    def test_card_without_address_falls_back_to_carrier(self):
        assert _billing_address_fields(
            card_address=None,
            card_city=None,
            card_state=None,
            card_zip=None,
            **CARRIER,
        ) == {
            "billing_address": "1 Carrier Way",
            "billing_city": "Albuquerque",
            "billing_state": "NM",
            "billing_zip": "87101",
        }

    def test_fallback_is_per_field(self):
        """A card with only a ZIP keeps the carrier's street/city/state."""
        merged = _billing_address_fields(
            card_address="   ",
            card_city="",
            card_state=None,
            card_zip="87501",
            **CARRIER,
        )
        assert merged["billing_address"] == "1 Carrier Way"
        assert merged["billing_city"] == "Albuquerque"
        assert merged["billing_state"] == "NM"
        assert merged["billing_zip"] == "87501"

    def test_no_card_and_no_carrier_yields_empty_strings(self):
        assert _billing_address_fields() == {
            "billing_address": "",
            "billing_city": "",
            "billing_state": "",
            "billing_zip": "",
        }
