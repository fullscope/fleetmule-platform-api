from fastapi import APIRouter

from src.api.v1.endpoints import (
    admin,
    auth,
    candidates,
    clients,
    documents,
    drivers,
    esign,
    public,
    research,
    users,
    vehicles,
    webhooks,
)

api_router = APIRouter()

# Auth & Users
api_router.include_router(auth.router, prefix="/auth", tags=["auth"])
api_router.include_router(users.router, prefix="/users", tags=["users"])
api_router.include_router(admin.router, prefix="/admin", tags=["admin"])

# Core Entities
api_router.include_router(clients.router, prefix="/clients", tags=["clients"])

# Nested under Client
api_router.include_router(
    drivers.router,
    prefix="/clients/{client_id}/drivers",
    tags=["drivers"],
)
api_router.include_router(
    candidates.router,
    prefix="/clients/{client_id}/candidates",
    tags=["candidates"],
)
api_router.include_router(
    documents.router,
    prefix="/clients/{client_id}/documents",
    tags=["documents"],
)
api_router.include_router(
    esign.router,
    prefix="/clients/{client_id}/esign",
    tags=["esign"],
)
api_router.include_router(
    vehicles.router,
    prefix="/clients/{client_id}/vehicles",
    tags=["vehicles"],
)

# Public & Webhooks
api_router.include_router(public.router, prefix="/public", tags=["public"])
api_router.include_router(webhooks.router, prefix="/webhooks", tags=["webhooks"])
api_router.include_router(research.router, prefix="/research", tags=["research"])
