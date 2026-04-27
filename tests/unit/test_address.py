"""Unit tests for src/utils/address.py."""

from __future__ import annotations

from unittest.mock import MagicMock

from src.utils.address import build_client_full_address


class TestBuildClientFullAddress:
    """Tests for build_client_full_address()."""

    def _make_client(
        self,
        address=None,
        city=None,
        state=None,
        zip_code=None,
    ):
        client = MagicMock()
        client.address = address
        client.city = city
        client.state = state
        client.zip_code = zip_code
        return client

    def test_full_address(self):
        """All parts present → full formatted string."""
        client = self._make_client("123 Main St", "Springfield", "IL", "62701")
        assert build_client_full_address(client) == "123 Main St, Springfield, IL 62701"

    def test_no_address_parts_returns_none(self):
        """All parts None → returns None."""
        client = self._make_client()
        assert build_client_full_address(client) is None

    def test_address_only(self):
        """Only street address → returns just street."""
        client = self._make_client(address="123 Main St")
        assert build_client_full_address(client) == "123 Main St"

    def test_city_and_state_only(self):
        """City + state, no street or zip."""
        client = self._make_client(city="Austin", state="TX")
        assert build_client_full_address(client) == "Austin, TX"

    def test_zip_only(self):
        """Only zip code → returns just zip."""
        client = self._make_client(zip_code="90210")
        assert build_client_full_address(client) == "90210"

    def test_city_state_zip_no_street(self):
        """City + state + zip, no street."""
        client = self._make_client(city="Austin", state="TX", zip_code="78701")
        assert build_client_full_address(client) == "Austin, TX 78701"

    def test_address_and_zip_no_city_state(self):
        """Street + zip, no city/state."""
        client = self._make_client(address="123 Main St", zip_code="62701")
        assert build_client_full_address(client) == "123 Main St, 62701"

    def test_city_only(self):
        """Only city → returns just city."""
        client = self._make_client(city="Chicago")
        assert build_client_full_address(client) == "Chicago"

    def test_state_only(self):
        """Only state → returns just state."""
        client = self._make_client(state="CA")
        assert build_client_full_address(client) == "CA"

    def test_address_and_city_state(self):
        """Street + city + state, no zip."""
        client = self._make_client(address="456 Oak Ave", city="Denver", state="CO")
        assert build_client_full_address(client) == "456 Oak Ave, Denver, CO"
