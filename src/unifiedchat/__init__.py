import structlog
from celery import Celery
from fastapi import FastAPI
from redis.asyncio import Redis

from .events.dispatcher import EventDispatcher
from .events.listeners import register_listeners
from .routers import build_router
from .tasks import register_tasks

logger = structlog.get_logger(__name__)


def register_unifiedchat(
    app: FastAPI,
    celery_app: Celery,
    redis: Redis,
    db_session_factory,
    prefix: str = "/unifiedchat",
):
    """Mount unifiedchat module onto the host FastAPI application."""
    logger.info("unifiedchat_registering", prefix=prefix)

    # 1. Mount API & webhook routers under prefix
    router = build_router()
    app.include_router(router, prefix=prefix)
    logger.info("unifiedchat_routers_mounted", prefix=prefix)

    # 2. Register Celery tasks with host's Celery app
    register_tasks(celery_app)
    logger.info("unifiedchat_celery_tasks_registered")

    # 3. Wire up event dispatcher with host Redis
    dispatcher = EventDispatcher(
        redis=redis,
        db_session_factory=db_session_factory,
        celery=celery_app,
    )
    register_listeners(dispatcher)
    logger.info("unifiedchat_event_dispatcher_ready")

    # 4. Store shared deps for FastAPI Depends() injection
    app.state.unifiedchat_redis = redis
    app.state.unifiedchat_db_session = db_session_factory
    app.state.unifiedchat_celery = celery_app
    app.state.unifiedchat_dispatcher = dispatcher

    logger.info("unifiedchat_registered", prefix=prefix)
