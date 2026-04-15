from fastapi import APIRouter

from src.api.v1.endpoints import (
    admin,
    auth,
    bot_dms,
    bot_groups,
    candidates,
    carriers,
    client_users,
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

# Agent tags (additive to existing domain tags) classify routes for the
# Telegram bot's per-domain sub-agents in fleetmule-agent-tgbot. Routes can
# carry multiple agent:* tags when their tools are useful to more than one
# sub-agent (e.g. drivers is used by both hiring and driver_ops). The bot's
# startup smoke test asserts every enabled MCP tool has at least one agent:* tag.

# Auth & Users
api_router.include_router(auth.router, prefix="/auth", tags=["auth", "mcp_exclude"])
api_router.include_router(
    telegram_auth.router, prefix="/auth", tags=["auth", "mcp_exclude"]
)
# users.context_router: GET /me — previously exposed to agent:hiring for
# lookup_client_context, but client_id is now injected by the bot handler
# before any sub-agent is invoked. No sub-agent needs this via MCP anymore.
api_router.include_router(
    users.context_router,
    prefix="/users",
    tags=["users", "mcp_exclude"],
)
# users.router: PATCH /me (self-management) — explicitly mcp_exclude.
# Sub-agents must not be able to update user profiles or change passwords,
# so this router is hidden from the MCP surface entirely. The smoke test
# in fleetmule-agent-tgbot treats mcp_exclude as a bypass.
api_router.include_router(
    users.router,
    prefix="/users",
    tags=["users", "mcp_exclude"],
)
api_router.include_router(admin.router, prefix="/admin", tags=["admin", "mcp_exclude"])

# Core Entities
# ── Carriers router — dual mount (RBV2.4) ────────────────────────────────────
# The canonical path is /carriers; /clients is a BC shim for one release.
# The SAME router object is mounted at both prefixes so all handlers are shared.
# Deprecation headers on /clients/* responses are injected by the
# ClientsDeprecationMiddleware wired in src/main.py.
# NOTE: clients.router is intentionally omitted — carriers.router supersedes it.
api_router.include_router(
    carriers.router,
    prefix="/carriers",
    tags=["carriers", "mcp_exclude"],
)
api_router.include_router(
    carriers.router,
    prefix="/clients",
    tags=["clients", "mcp_exclude"],
)

# Nested under Client
# drivers: hiring converts candidate→driver; driver_ops owns day-to-day
api_router.include_router(
    drivers.router,
    prefix="/clients/{client_id}/drivers",
    tags=["drivers", "agent:hiring", "agent:driver_ops"],
)
# candidates: pre-driver, owned by hiring
api_router.include_router(
    candidates.router,
    prefix="/clients/{client_id}/candidates",
    tags=["candidates", "agent:hiring"],
)
# candidates internal: application form CRUD + PDF exports — not needed by agents
api_router.include_router(
    candidates.internal_router,
    prefix="/clients/{client_id}/candidates",
    tags=["candidates", "mcp_exclude"],
)
# pev: candidate-scoped concern, owned by hiring
api_router.include_router(
    pev.router,
    prefix="/clients/{client_id}/candidates/{driver_id}/pev",
    tags=["pev", "agent:hiring"],
)
# documents: docs_esign owns workflow; driver_ops attaches/lists CDLs, MVRs
api_router.include_router(
    documents.router,
    prefix="/clients/{client_id}/documents",
    tags=["documents", "agent:docs_esign", "agent:driver_ops"],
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
# esign: the e-sign 9-step workflow, owned by docs_esign
api_router.include_router(
    esign.router,
    prefix="/clients/{client_id}/esign",
    tags=["esign", "agent:docs_esign"],
)
# vehicles: fleet owns the fleet; driver_ops handles assignments
api_router.include_router(
    vehicles.router,
    prefix="/clients/{client_id}/vehicles",
    tags=["vehicles", "agent:fleet", "agent:driver_ops"],
)
# tasks: self-evident
api_router.include_router(
    tasks.router,
    prefix="/clients/{client_id}/tasks",
    tags=["tasks", "agent:tasks"],
)
api_router.include_router(
    compliance.alerts_router,
    prefix="/clients/{client_id}/compliance",
    tags=["compliance", "mcp_exclude"],
)
# compliance: self-evident
api_router.include_router(
    compliance.router,
    prefix="/clients/{client_id}/compliance",
    tags=["compliance", "agent:compliance"],
)
# insurance_contacts: insurance is a compliance + fleet concern
api_router.include_router(
    insurance_contacts.router,
    prefix="/clients/{client_id}/insurance-contacts",
    tags=["insurance-contacts", "agent:compliance", "agent:fleet"],
)
# credentials: compliance owns currency checks
api_router.include_router(
    credentials.router,
    prefix="/clients/{client_id}/credentials",
    tags=["credentials", "agent:compliance"],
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
# scheduled_tasks: self-evident
api_router.include_router(
    scheduled_tasks.router,
    prefix="/clients/{client_id}/scheduled-tasks",
    tags=["scheduled-tasks", "agent:tasks"],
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

# notifications: task-adjacent
api_router.include_router(
    notifications.router,
    prefix="/notifications",
    tags=["notifications", "agent:tasks"],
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
