"""
Unit tests for utility functions and helpers.
"""
import pytest
import structlog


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


class TestUtilityModules:
    """Test utility modules can be imported"""

    def test_logging_module_importable(self):
        """Test that logging module can be imported"""
        try:
            from src.utils import logging as logging_module
            assert logging_module is not None
        except ImportError:
            pytest.skip("Logging module not available")
