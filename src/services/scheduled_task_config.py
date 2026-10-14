"""The numeric ``config`` keys scheduled-task handlers read, and their bounds.

One table, read by the ``scheduled-tasks`` routes (which refuse a value outside
it), by ``list_task_types`` (which publishes it as each type's
``config_schema``) and by the handlers in ``automation_runner`` (which run a
stored value outside it — a row written before the routes checked — with the
default instead). Kept in ``src/services`` because both layers need it.

A task type with no entry here has its ``config`` left alone.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import structlog

logger = structlog.get_logger(__name__)


class IntSetting(NamedTuple):
    default: int
    minimum: int
    maximum: int


CONFIG_INT_SETTINGS: dict[str, dict[str, IntSetting]] = {
    "inactive_candidate_followup": {
        "inactive_hours": IntSetting(24, 1, 8760),
        # The archive cutoff is "last seen before now minus this". At zero the
        # first run archived every early-pipeline candidate past the inactive
        # threshold, so it is held to at least a day.
        "archive_after_hours": IntSetting(72, 24, 8760),
    },
    "weekly_kpi_report": {"days": IntSetting(7, 1, 365)},
}


class ConfigValidationError(ValueError):
    """A ``config`` value outside its bounds. The message is safe to show."""


def _type_key(task_type: Any) -> str:
    return str(getattr(task_type, "value", task_type))


def _valid(value: Any, setting: IntSetting) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and setting.minimum <= value <= setting.maximum
    )


def config_schema(task_type: Any) -> dict | None:
    """The ``config_schema`` ``list_task_types`` publishes for *task_type*."""
    settings = CONFIG_INT_SETTINGS.get(_type_key(task_type))
    if not settings:
        return None
    return {
        key: {
            "type": "integer",
            "default": s.default,
            "minimum": s.minimum,
            "maximum": s.maximum,
        }
        for key, s in settings.items()
    }


def validate_config(task_type: Any, config: Any) -> None:
    """Refuse a ``config`` whose known numeric keys are out of bounds.

    Keys the type does not read, and types with no entry, are left alone.

    :raises ConfigValidationError: naming the key and its range.
    """
    settings = CONFIG_INT_SETTINGS.get(_type_key(task_type))
    if not settings or not config:
        return
    for key, setting in settings.items():
        if key in config and not _valid(config[key], setting):
            raise ConfigValidationError(
                f"config.{key} must be a whole number from {setting.minimum} "
                f"to {setting.maximum}"
            )


def config_int(task: Any, task_type: str, key: str) -> int:
    """*task*'s ``config[key]``, or the default when it is unset or invalid.

    *task_type* is the handler's own type, named by the caller rather than
    read off the row, so the bounds are the ones that handler was written to.

    A stored value outside the bounds is logged and replaced rather than
    used: the handlers turn these into time windows, and one row written
    before the routes checked must not archive a pipeline or fail every run.
    """
    setting = CONFIG_INT_SETTINGS[task_type][key]
    config = task.config if isinstance(task.config, dict) else {}
    if key not in config:
        return setting.default
    value = config[key]
    if _valid(value, setting):
        return value
    logger.warning(
        "scheduled_task_config_out_of_range",
        task_id=task.id,
        key=key,
        value=repr(value),
        used=setting.default,
    )
    return setting.default
