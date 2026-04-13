import asyncio
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession


def run_async(coro):
    """Run an async coroutine inside a Celery worker safely.

    Creates a fresh event loop so asyncpg connections are never bound
    to a stale or foreign loop (which causes ``attached to a different
    loop`` RuntimeErrors in forked Celery workers).
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


@asynccontextmanager
async def task_db_session():
    """Yield an ``(AsyncSession, session_factory)`` pair with a fresh engine.

    The engine is disposed when the context exits, preventing connection
    leaks across Celery task invocations.
    """
    from src.settings import settings

    engine = create_async_engine(settings.DATABASE_URL, **settings.DB_ENGINE_OPTIONS)
    factory = async_sessionmaker(
        bind=engine, class_=AsyncSession, expire_on_commit=False
    )
    try:
        async with factory() as session:
            yield session, factory
    finally:
        await engine.dispose()


def register_tasks(celery_app):
    """Register all unifiedchat Celery tasks with the host's Celery app."""
    from .email_tasks import process_inbound_email
    from .telegram_tasks import process_telegram_event
    from .twilio_tasks import process_twilio_sms
    from .voice_tasks import process_voice_call, process_voice_status_update

    celery_app.task(name="unifiedchat.process_telegram_event")(process_telegram_event)
    celery_app.task(name="unifiedchat.process_inbound_email")(process_inbound_email)
    celery_app.task(name="unifiedchat.process_twilio_sms")(process_twilio_sms)
    celery_app.task(name="unifiedchat.process_voice_call")(process_voice_call)
    celery_app.task(name="unifiedchat.process_voice_status")(
        process_voice_status_update
    )
