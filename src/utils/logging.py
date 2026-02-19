# src/utils/logging.py
import logging
import sys

import structlog

from src.settings import settings


# TODO: add this to shared_processors
def emoji_processor(logger, method_name, event_dict):
    """
    Optional: Automatically adds an icon key based on the log level
    """
    icons = {
        "debug": "🔍",
        "info": "ℹ️",
        "warning": "⚠️",
        "error": "🚨",
        "critical": "💀",
    }
    event_dict["icon"] = icons.get(method_name, "📝")
    return event_dict


def strip_leading_icon(logger, log_method, event_dict):
    event = event_dict.get("event")
    # If the first character is non-ASCII (high byte), chop the first word
    if isinstance(event, str) and event and ord(event[0]) > 127:
        # Split on the first space, take the second part
        parts = event.split(" ", 1)
        if len(parts) > 1:
            event_dict["event"] = parts[1]
    return event_dict


def setup_global_logging():
    # TODO: not production safe, uncomment the below later
    log_level_str = settings.LOG_LEVEL.upper()
    numeric_level = getattr(logging, log_level_str, logging.INFO)
    # numeric_level = logging.WARNING

    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.CallsiteParameterAdder(
            {
                structlog.processors.CallsiteParameter.FILENAME,
                structlog.processors.CallsiteParameter.LINENO,
            }
        ),
    ]

    if settings.DEBUG:
        processors = shared_processors + [
            structlog.processors.TimeStamper(fmt="%Y-%m-%d %H:%M:%S"),
            structlog.dev.ConsoleRenderer(),
        ]
    else:
        processors = shared_processors + [
            strip_leading_icon,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.dict_tracebacks,
            structlog.processors.JSONRenderer(),
        ]

    logging.basicConfig(
        level=numeric_level,
        stream=sys.stdout,
        format="%(message)s",
        force=True,
    )

    structlog.configure(
        processors=processors,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    if settings.DEBUG:
        logging.getLogger("src").setLevel(logging.DEBUG)

        # Silence noisy libs (important when root level is DEBUG)
        # @TODO: scan other libs to silence
        noisy_loggers = [
            "aiosqlite",
            "sqlite3",
            "postgres",
            "openai",
            # "mcp",
            "sqlalchemy.engine",
            "redis",
            "aiohttp.access",  # HTTP requests (GET / ...)
            "aiohttp.client",  # Low-level client connection details
            "opentelemetry",  # Internal tracing noise
            "httpcore",  # Low-level HTTP stuff (if used)
            "httpx",  # HTTP client (if used)
            "asyncio",  # Event loop warnings
            "watchfiles",  # Docker/Reload watcher
        ]

        for logger_name in noisy_loggers:
            logging.getLogger(logger_name).setLevel(logging.WARNING)


__all__ = ["setup_global_logging"]
