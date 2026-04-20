from collections.abc import Callable
from dataclasses import dataclass

import structlog
from celery import Celery
from redis.asyncio import Redis

from .types import UcEventType

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class UcEventContext:
    """Dependencies available to event listeners."""

    redis: Redis
    db_session_factory: Callable
    celery: Celery | None
    event_type: UcEventType


class UcEventDispatcher:
    """Dispatches events to registered listeners."""

    def __init__(
        self,
        redis: Redis,
        db_session_factory: Callable,
        celery: Celery | None = None,
    ):
        self._listeners: dict[UcEventType, list[Callable]] = {}
        self._redis = redis
        self._db_session_factory = db_session_factory
        self._celery = celery

    def register(self, event_type: UcEventType, listener: Callable):
        self._listeners.setdefault(event_type, []).append(listener)

    async def dispatch(self, event_type: UcEventType, payload: dict):
        logger.info("event_dispatched", event_type=event_type.value)
        ctx = UcEventContext(
            redis=self._redis,
            db_session_factory=self._db_session_factory,
            celery=self._celery,
            event_type=event_type,
        )
        for listener in self._listeners.get(event_type, []):
            try:
                await listener(payload, ctx)
            except Exception:
                logger.error(
                    "event_listener_error",
                    event_type=event_type.value,
                    listener=listener.__name__,
                    exc_info=True,
                )
