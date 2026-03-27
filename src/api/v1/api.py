from fastapi import APIRouter

from src.api.v1.endpoints import (
    admin,
    auth,
    bot_dms,
    bot_groups,
    candidates,
    client_users,
    clients,
    compliance,
    credentials,
    document_templates,
    documents,
    drivers,
    esign,
    fleet_maintenance,
    insurance_contacts,
    notifications,
    pev,
    public,
    research,
    scheduled_tasks,
    tasks,
    telegram_auth,
    users,
    vehicles,
    webhooks,
)
from src.api.v1.endpoints.esign import global_router as esign_global_router

api_router = APIRouter()

# Auth & Users
api_router.include_router(auth.router, prefix="/auth", tags=["auth", "mcp_exclude"])
api_router.include_router(
    telegram_auth.router, prefix="/auth", tags=["auth", "mcp_exclude"]
)
api_router.include_router(users.router, prefix="/users", tags=["users"])
api_router.include_router(admin.router, prefix="/admin", tags=["admin", "mcp_exclude"])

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
    pev.router,
    prefix="/clients/{client_id}/candidates/{driver_id}/pev",
    tags=["pev"],
)
api_router.include_router(
    documents.router,
    prefix="/clients/{client_id}/documents",
    tags=["documents"],
)
api_router.include_router(
    document_templates.generate_router,
    prefix="/clients/{client_id}/documents",
    tags=["documents", "mcp_exclude"],
)
api_router.include_router(
    esign_global_router,
    prefix="/esign",
    tags=["esign", "mcp_exclude"],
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
api_router.include_router(
    tasks.router,
    prefix="/clients/{client_id}/tasks",
    tags=["tasks"],
)
api_router.include_router(
    compliance.alerts_router,
    prefix="/clients/{client_id}/compliance",
    tags=["compliance", "mcp_exclude"],
)
api_router.include_router(
    compliance.router,
    prefix="/clients/{client_id}/compliance",
    tags=["compliance"],
)
api_router.include_router(
    insurance_contacts.router,
    prefix="/clients/{client_id}/insurance-contacts",
    tags=["insurance-contacts"],
)
api_router.include_router(
    credentials.router,
    prefix="/clients/{client_id}/credentials",
    tags=["credentials"],
)
api_router.include_router(
    client_users.router,
    prefix="/clients/{client_id}/users",
    tags=["client-users", "mcp_exclude"],
)
api_router.include_router(
    bot_groups.router,
    prefix="/clients/{client_id}/bot-groups",
    tags=["bot-groups", "mcp_exclude"],
)
api_router.include_router(
    bot_dms.router,
    prefix="/clients/{client_id}/bot-dms",
    tags=["bot-dms", "mcp_exclude"],
)
api_router.include_router(
    scheduled_tasks.router,
    prefix="/clients/{client_id}/scheduled-tasks",
    tags=["scheduled-tasks"],
)

# Fleet Maintenance — vehicle-scoped routes (PM schedules, per-vehicle work orders/dvir)
api_router.include_router(
    fleet_maintenance.vehicle_router,
    prefix="/clients/{client_id}/vehicles",
    tags=["fleet-maintenance", "mcp_exclude"],
)
# Fleet Maintenance — client-scoped routes (all work orders, all dvir, update/delete)
api_router.include_router(
    fleet_maintenance.client_router,
    prefix="/clients/{client_id}",
    tags=["fleet-maintenance", "mcp_exclude"],
)
# VIN Decode — top-level, any authenticated user
api_router.include_router(
    fleet_maintenance.vin_router,
    prefix="/vehicles",
    tags=["fleet-maintenance", "mcp_exclude"],
)

# Document Templates (top-level, admin)
api_router.include_router(
    document_templates.template_router,
    prefix="/document-templates",
    tags=["document-templates", "mcp_exclude"],
)

# Notifications (user-scoped, not nested under client)
api_router.include_router(
    notifications.router,
    prefix="/notifications",
    tags=["notifications"],
)

# Public & Webhooks
api_router.include_router(
    public.router, prefix="/public", tags=["public", "mcp_exclude"]
)
api_router.include_router(
    webhooks.router, prefix="/webhooks", tags=["webhooks", "mcp_exclude"]
)
api_router.include_router(
    research.router, prefix="/research", tags=["research", "mcp_exclude"]
)
