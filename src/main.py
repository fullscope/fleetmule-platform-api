import asyncio
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.sessions import SessionMiddleware
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from src.api.v1.api import api_router
from src.core.observability import setup_observability
from src.db import init_db
from src.db.session import AsyncSessionPool
from src.middleware import AccessLogMiddleware, RequestIDMiddleware
from src.routes.bot import (
    router as bot_router,  # TODO: remove — temporary bot integration
)
from src.services.rbac_service import seed_rbac
from src.settings import get_settings

settings = get_settings()

setup_observability()
logger = structlog.get_logger()
logger.info("settings_loaded", env=settings.ENV)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("application_startup")
    await init_db()

    # Seed RBAC permissions and roles (idempotent)
    async with AsyncSessionPool() as db:
        await seed_rbac(db)

        # Ensure initial admin user exists (idempotent, all environments)
        if settings.INITIAL_ADMIN_EMAIL:
            from src.services.data_seeder import ensure_initial_admin

            await ensure_initial_admin(db, settings.INITIAL_ADMIN_EMAIL)

        if settings.ENV == "dev" or settings.DEBUG_SEED_DEV_DUMMY_DATA:
            from sqlalchemy.exc import IntegrityError

            from src.services.data_seeder import seed_dev_data

            try:
                await seed_dev_data(db)
            except IntegrityError:
                await db.rollback()
                logger.info(
                    "seed_dev_data_conflict",
                    message="Dummy data seed conflicted with another worker",
                )

    # Run compliance scan for all clients in background (non-blocking)
    async def _run_compliance_scan() -> None:
        try:
            from src.services.compliance_service import generate_all_client_alerts

            async with AsyncSessionPool() as db:
                await generate_all_client_alerts(db)
        except Exception:
            logger.error("compliance_startup_scan_error", exc_info=True)

    asyncio.create_task(_run_compliance_scan())

    yield

    logger.info("application_shutdown")


app = FastAPI(lifespan=lifespan)


app.add_middleware(
    SessionMiddleware,
    secret_key=settings.SECRET_KEY.get_secret_value(),
    https_only=settings.ENV == "prod",  # Set to False only for local localhost dev
    same_site="lax",  # Crucial for OAuth redirects
)

cors_origins = [origin.strip() for origin in settings.CORS_ORIGINS.split(",")] + [
    settings.FRONTEND_BASE_URL
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition", "X-Request-ID"],
)

app.add_middleware(AccessLogMiddleware)
app.add_middleware(RequestIDMiddleware)
app.add_middleware(ProxyHeadersMiddleware, trusted_hosts="*")

app.include_router(api_router, prefix="/api/v1")
app.include_router(
    bot_router, prefix="/api/v1/bot", tags=["bot"]
)  # TODO: remove — temporary bot integration


@app.get("/")
async def root():
    """
    Root endpoint returning API information.
    """
    return {
        "message": "Fleetmule API",
        "docs": "/docs",
        "version": "2.x.x",
    }


@app.get("/health")
async def health_check():
    """
    Health check endpoint for container orchestration.
    Used by AWS ECS, Kubernetes, or load balancers to verify service health.
    """
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.DEBUG,
    )
