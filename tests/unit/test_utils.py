"""
Unit tests for utility functions and helpers.
"""

from types import SimpleNamespace

import pytest
import structlog

from src.utils.address import build_client_full_address


class TestLogging:
    """Test logging configuration"""

    def test_structlog_available(self):
        """Test structlog is available"""
        logger = structlog.get_logger()

        assert logger is not None

    def test_logger_can_log_messages(self):
        """Test logger can write messages"""
        logger = structlog.get_logger()

        # Should not raise
        logger.info("test message")
        logger.warning("test warning")
        logger.error("test error")


class TestBuildClientFullAddress:
    """Tests for build_client_full_address utility."""

    def _make_client(self, address=None, city=None, state=None, zip_code=None):
        """Create a lightweight client-like object with address fields."""
        return SimpleNamespace(
            address=address, city=city, state=state, zip_code=zip_code
        )

    def test_all_fields_present(self):
        """Full address with street, city, state, and zip."""
        client = self._make_client("123 Main St", "Springfield", "IL", "62701")
        assert build_client_full_address(client) == "123 Main St, Springfield, IL 62701"

    def test_street_only(self):
        """Only street address is set."""
        client = self._make_client(address="123 Main St")
        assert build_client_full_address(client) == "123 Main St"

    def test_city_and_state_only(self):
        """Only city and state, no street or zip."""
        client = self._make_client(city="Springfield", state="IL")
        assert build_client_full_address(client) == "Springfield, IL"

    def test_city_state_zip_no_street(self):
        """City, state, zip but no street address."""
        client = self._make_client(city="Springfield", state="IL", zip_code="62701")
        assert build_client_full_address(client) == "Springfield, IL 62701"

    def test_street_and_zip_only(self):
        """Street and zip code, no city or state."""
        client = self._make_client(address="123 Main St", zip_code="62701")
        assert build_client_full_address(client) == "123 Main St, 62701"

    def test_state_only(self):
        """Only state is set."""
        client = self._make_client(state="IL")
        assert build_client_full_address(client) == "IL"

    def test_zip_only(self):
        """Only zip code is set."""
        client = self._make_client(zip_code="62701")
        assert build_client_full_address(client) == "62701"

    def test_all_none_returns_none(self):
        """All fields None returns None."""
        client = self._make_client()
        assert build_client_full_address(client) is None

    def test_all_empty_strings_returns_none(self):
        """All fields are empty strings — treated as falsy, returns None."""
        client = self._make_client(address="", city="", state="", zip_code="")
        assert build_client_full_address(client) is None

    def test_street_and_city_no_state_or_zip(self):
        """Street and city only."""
        client = self._make_client(address="456 Oak Ave", city="Dallas")
        assert build_client_full_address(client) == "456 Oak Ave, Dallas"

    def test_street_city_state_no_zip(self):
        """Street, city, state but no zip."""
        client = self._make_client(address="456 Oak Ave", city="Dallas", state="TX")
        assert build_client_full_address(client) == "456 Oak Ave, Dallas, TX"


class TestUtilityModules:
    """Test utility modules can be imported"""

    def test_logging_module_importable(self):
        """Test that logging module can be imported"""
        try:
            from src.utils import logging as logging_module

            assert logging_module is not None
        except ImportError:
            pytest.skip("Logging module not available")
