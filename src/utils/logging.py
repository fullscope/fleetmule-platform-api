# src/utils/logging.py
import logging
import os
import sys
from logging.handlers import RotatingFileHandler

import structlog

from src.settings import settings


def setup_global_logging():
    log_level_str = settings.LOG_LEVEL.upper()
    numeric_level = getattr(logging, log_level_str, logging.INFO)

    # ── Base processors (applied to ALL log entries, regardless of renderer) ──
    # ExceptionRenderer is intentionally excluded here: ConsoleRenderer handles
    # exc_info natively with rich/better-exceptions formatting.  Adding
    # ExceptionRenderer before ConsoleRenderer pre-formats the exception as a
    # plain string, which triggers a structlog UserWarning ("Remove
    # format_exc_info from your processor chain if you want pretty
    # exceptions.").  ExceptionRenderer is added only to JSON formatter chains
    # where plain-text exception serialisation is required.
    base_processors: list = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.CallsiteParameterAdder(
            {
                structlog.processors.CallsiteParameter.FILENAME,
                structlog.processors.CallsiteParameter.LINENO,
            }
        ),
        structlog.processors.TimeStamper(
            fmt="%Y-%m-%d %H:%M:%S" if settings.DEBUG else "iso"
        ),
    ]

    # ── JSON processors (base + exception serialisation for JSON renderers) ──
    json_pre_chain: list = base_processors + [structlog.processors.ExceptionRenderer()]

    # ── Configure structlog ──
    # Chain ends with wrap_for_formatter so each stdlib handler
    # can apply its own final renderer via ProcessorFormatter.
    # Use base_processors (no ExceptionRenderer) so native structlog logs also
    # arrive at ConsoleRenderer with a raw exc_info tuple, not a pre-formatted
    # string.  JSON formatters re-add ExceptionRenderer in their own chains.
    structlog.configure(
        processors=base_processors
        + [structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # ── Formatters ──
    if settings.DEBUG:
        # ConsoleRenderer handles exc_info natively — no ExceptionRenderer needed.
        stdout_formatter = structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=base_processors,
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                structlog.dev.ConsoleRenderer(),
            ],
        )
    else:
        stdout_formatter = structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=json_pre_chain,
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                structlog.processors.JSONRenderer(),
            ],
        )
    json_formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=json_pre_chain,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.JSONRenderer(),
        ],
    )

    # ── Stdout handler (all logs) ──
    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setFormatter(stdout_formatter)

    # ── Root logger setup ──
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(numeric_level)
    root_logger.addHandler(stdout_handler)

    # ── File handlers (optional) ──
    if settings.LOG_FILE_ENABLED:
        # App log file — excludes access logs
        app_log_dir = os.path.dirname(settings.LOG_FILE_PATH)
        if app_log_dir:
            os.makedirs(app_log_dir, exist_ok=True)

        app_file_handler = RotatingFileHandler(
            filename=settings.LOG_FILE_PATH,
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=5,
            encoding="utf-8",
        )
        app_file_handler.setFormatter(json_formatter)
        _excluded = {settings.LOG_ACCESS_LOGGER_NAME, settings.LOG_DEBUG_LOGGER_NAME}
        app_file_handler.addFilter(lambda record: record.name not in _excluded)
        root_logger.addHandler(app_file_handler)

        # Access log file — only access logs
        access_log_dir = os.path.dirname(settings.LOG_ACCESS_FILE_PATH)
        if access_log_dir:
            os.makedirs(access_log_dir, exist_ok=True)

        access_file_handler = RotatingFileHandler(
            filename=settings.LOG_ACCESS_FILE_PATH,
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=5,
            encoding="utf-8",
        )
        access_file_handler.setFormatter(json_formatter)

        access_logger = logging.getLogger(settings.LOG_ACCESS_LOGGER_NAME)
        access_logger.addHandler(access_file_handler)
        access_logger.setLevel(numeric_level)
        access_logger.propagate = True  # Still goes to stdout via root

        # Debug log file — large payloads, verbose dumps
        debug_log_dir = os.path.dirname(settings.LOG_DEBUG_FILE_PATH)
        if debug_log_dir:
            os.makedirs(debug_log_dir, exist_ok=True)

        debug_file_handler = RotatingFileHandler(
            filename=settings.LOG_DEBUG_FILE_PATH,
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=5,
            encoding="utf-8",
        )
        debug_file_handler.setFormatter(json_formatter)

        debug_logger = logging.getLogger(settings.LOG_DEBUG_LOGGER_NAME)
        debug_logger.addHandler(debug_file_handler)
        debug_logger.setLevel(numeric_level)
        debug_logger.propagate = False  # Does NOT go to stdout (large data)

    # ── Silence noisy loggers in debug mode ──
    if settings.DEBUG:
        logging.getLogger("src").setLevel(logging.DEBUG)

        noisy_loggers = [
            "aiosqlite",
            "sqlite3",
            "postgres",
            "openai",
            "sqlalchemy.engine",
            "redis",
            "aiohttp.access",
            "aiohttp.client",
            "opentelemetry",
            "httpcore",
            "httpx",
            "asyncio",
            "watchfiles",
        ]

        for logger_name in noisy_loggers:
            logging.getLogger(logger_name).setLevel(logging.WARNING)


def get_debug_logger():
    """Get the debug logger for large/verbose data. Writes to debug.log only (not stdout)."""
    return structlog.get_logger(settings.LOG_DEBUG_LOGGER_NAME)


__all__ = ["setup_global_logging", "get_debug_logger"]
