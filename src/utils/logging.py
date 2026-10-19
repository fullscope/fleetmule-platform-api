# src/utils/logging.py
import logging
import os
import re
import sys
from logging.handlers import RotatingFileHandler

import structlog

from src.middleware.logging_middleware import redact_library_paths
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


class DropEventFilter(logging.Filter):
    """Drop records whose structlog event name is in ``events``.

    With ``wrap_for_formatter`` the record's ``msg`` is the event dict; plain
    stdlib records carry a string, so both are matched.
    """

    def __init__(self, events: set[str]):
        super().__init__()
        self.events = frozenset(events)

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.msg
        if isinstance(msg, dict):
            return msg.get("event") not in self.events
        if isinstance(msg, str):
            return not any(e in msg for e in self.events)
        return True


def silence_core_diagnostics():
    """Keep fleetmule-core's per-entity ``missing_doc_type_mismatch`` INFO out
    of exported logs (thousands a minute per scan, with driver names in it).

    TODO: core should log this at debug; remove this filter when it does.
    """
    target = logging.getLogger("fleetmule_core.services.compliance_service")
    if not any(isinstance(f, DropEventFilter) for f in target.filters):
        target.addFilter(DropEventFilter({"missing_doc_type_mismatch"}))


#: Libraries that log every outbound request's full URL at INFO. A URL here can
#: be a credential: the Telegram Bot API carries the bot token in its path, the
#: FMCSA QCMobile API its ``webKey`` in the query. Held at WARNING whatever
#: ``DEBUG`` says (ENG-1076). The 2.x transport pydantic-ai sends through is a
#: separate package with logger names of its own, not a child of ``httpx``.
_URL_LOGGING_LIBRARIES = ("httpx", "httpcore", "httpx2", "httpcore2")

_REDACTED = "<redacted>"

#: A Telegram bot token as a Bot API URL carries it: ``/bot<id>:<secret>/``.
_BOT_TOKEN_RE = re.compile(r"\bbot\d+:[A-Za-z0-9_-]+")

#: Query parameters whose value is a credential, matched by exact name so that
#: ``size=``, ``search=`` and ``keyword=`` keep their values.
_CREDENTIAL_PARAMS = (
    "access_token",
    "api_key",
    "apikey",
    "client_secret",
    "id_token",
    "key",
    "password",
    "refresh_token",
    "secret",
    "token",
    "webkey",
    "x-amz-credential",
    "x-amz-security-token",
    "x-amz-signature",
    "x-goog-credential",
    "x-goog-signature",
)
# The value stops at a quote or backslash as well as at the URL's own
# delimiters, so a line already rendered as JSON stays valid JSON.
_CREDENTIAL_PARAM_RE = re.compile(
    r"([?&](?:" + "|".join(map(re.escape, _CREDENTIAL_PARAMS)) + r")=)"
    r"[^&\s\"'#\\]+",
    re.IGNORECASE,
)


def redact_credentials(text: str) -> str:
    """*text* with bot tokens and credential query values replaced."""
    text = _BOT_TOKEN_RE.sub(f"bot{_REDACTED}", text)
    return _CREDENTIAL_PARAM_RE.sub(rf"\g<1>{_REDACTED}", text)


class RedactingProcessorFormatter(structlog.stdlib.ProcessorFormatter):
    """A ``ProcessorFormatter`` whose rendered line passes :func:`redact_credentials`.

    Applied to the finished line, so a credential is caught wherever it sat: an
    event field, a library's ``%s`` argument or the message of an exception in
    a traceback. It guards the handlers this module installs. The Logfire
    handler fleetmule-agents adds to the root logger renders records itself;
    what keeps request URLs out of it is the level set on
    ``_URL_LOGGING_LIBRARIES`` and that package's own logger denylist.
    """

    def format(self, record: logging.LogRecord) -> str:
        return redact_credentials(super().format(record))


def setup_global_logging():
    log_level_str = settings.LOG_LEVEL.upper()
    numeric_level = getattr(logging, log_level_str, logging.INFO)

    # ── Shared processors (applied to ALL log entries) ──
    shared_processors: list = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.ExceptionRenderer(),
    ]
    if settings.DEBUG:
        # Dev-only: CallsiteParameterAdder walks the stack for every record,
        # which is too expensive to run on every request in production —
        # request_id/user_id contextvars carry correlation there.
        shared_processors.append(
            structlog.processors.CallsiteParameterAdder(
                {
                    structlog.processors.CallsiteParameter.FILENAME,
                    structlog.processors.CallsiteParameter.LINENO,
                }
            )
        )
    shared_processors.append(
        structlog.processors.TimeStamper(
            fmt="%Y-%m-%d %H:%M:%S" if settings.DEBUG else "iso"
        )
    )

    # ── Configure structlog ──
    # Chain ends with wrap_for_formatter so each stdlib handler
    # can apply its own final renderer via ProcessorFormatter.
    structlog.configure(
        processors=shared_processors
        + [structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # ── Formatters ──
    stdout_renderer = (
        structlog.dev.ConsoleRenderer()
        if settings.DEBUG
        else structlog.processors.JSONRenderer()
    )
    stdout_formatter = RedactingProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            stdout_renderer,
        ],
    )
    json_formatter = RedactingProcessorFormatter(
        foreign_pre_chain=shared_processors,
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

    for logger_name in _URL_LOGGING_LIBRARIES:
        logging.getLogger(logger_name).setLevel(logging.WARNING)

    # ── Paths that libraries log themselves ──
    # AccessLogMiddleware redacts the credentials in a path it logs; uvicorn and
    # slowapi log the same path again through loggers of their own.
    redact_library_paths()
    silence_core_diagnostics()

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
            "asyncio",
            "watchfiles",
        ]

        for logger_name in noisy_loggers:
            logging.getLogger(logger_name).setLevel(logging.WARNING)


def get_debug_logger():
    """Get the debug logger for large/verbose data. Writes to debug.log only (not stdout)."""
    return structlog.get_logger(settings.LOG_DEBUG_LOGGER_NAME)


__all__ = ["setup_global_logging", "get_debug_logger", "redact_credentials"]
