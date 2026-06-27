from fastapi import APIRouter, Depends

from src.api.v1.endpoints import (
    activity_log,
    admin,
    admin_analytics,
    admin_audit_log,
    admin_carrier_limits,
    admin_carriers,
    admin_delinquency,
    admin_usage,
    auth,
    billing,
    bot_dms,
    bot_groups,
    candidates,
    carrier_billing,
    carriers,
    claim_pipeline,
    client_users,
    compliance,
    compliance_disputes,
    credentials,
    document_templates,
    documents,
    driver_mappings,
    drivers,
    esign,
    fleet_maintenance,
    incidents,
    insurance_contacts,
    integrations,
    molly_memories,
    notification_preferences,
    notifications,
    onboarding,
    payment_cards,
    permit_portal,
    permits,
    pev,
    public,
    research,
    safety_events,
    scheduled_tasks,
    search,
    tasks,
    telegram_auth,
    uc_attachments,
    uc_contacts,
    uc_conversations,
    uc_inboxes,
    uc_messages,
    uc_ringcentral_voice,
    uc_twilio_voice,
    uc_webhook_agentmail,
    uc_webhook_calls,
    uc_webhook_resend,
    uc_webhook_ringcentral,
    uc_webhook_sms,
    uc_webhook_telegram,
    uc_ws,
    usage,
    users,
    vehicles,
    webhooks,
)
from src.api.v1.endpoints.esign import global_router as esign_global_router
from src.api.v1.endpoints.search import global_router as search_global_router
from src.deps.feature_flags import require_unifiedchat_enabled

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
# Carrier-owner prepaid balance / topups / ledger — global, keyed to the user
# (not a carrier). Hidden from the MCP surface (payment surface).
api_router.include_router(
    billing.router,
    prefix="/users/me/billing",
    tags=["billing", "mcp_exclude"],
)
api_router.include_router(admin.router, prefix="/admin", tags=["admin", "mcp_exclude"])
api_router.include_router(
    admin_carriers.router,
    prefix="/admin",
    tags=["admin", "mcp_exclude"],
)
api_router.include_router(
    admin_usage.router,
    prefix="/admin",
    tags=["admin", "mcp_exclude"],
)
api_router.include_router(
    admin_carrier_limits.router,
    prefix="/admin",
    tags=["admin", "mcp_exclude"],
)
api_router.include_router(
    admin_delinquency.router,
    prefix="/admin",
    tags=["admin", "mcp_exclude"],
)
api_router.include_router(
    admin_audit_log.router,
    prefix="/admin",
    tags=["admin", "mcp_exclude"],
)
api_router.include_router(
    admin_analytics.router,
    prefix="/admin",
    tags=["admin", "mcp_exclude"],
)

# Core Entities
# ── Carriers router (RBV2.7: BC /clients shim removed) ───────────────────────
# The canonical path /carriers is the sole mount as of RBV2.7.
# The /clients BC shim (added in RBV2.4, removed in RBV2.7) is gone.
# NOTE: clients.router is intentionally omitted — carriers.router supersedes it.
api_router.include_router(
    carriers.router,
    prefix="/carriers",
    tags=["carriers", "mcp_exclude"],
)

# Nested under Carrier
# drivers: hiring converts candidate→driver; driver_ops owns day-to-day
api_router.include_router(
    drivers.router,
    prefix="/carriers/{client_id}/drivers",
    tags=["drivers", "agent:hiring", "agent:driver_ops"],
)
# candidates: pre-driver, owned by hiring
api_router.include_router(
    candidates.router,
    prefix="/carriers/{client_id}/candidates",
    tags=["candidates", "agent:hiring"],
)
# candidates internal: application form CRUD + PDF exports — not needed by agents
api_router.include_router(
    candidates.internal_router,
    prefix="/carriers/{client_id}/candidates",
    tags=["candidates", "mcp_exclude"],
)
# pev: candidate-scoped concern, owned by hiring
api_router.include_router(
    pev.router,
    prefix="/carriers/{client_id}/candidates/{driver_id}/pev",
    tags=["pev", "agent:hiring"],
)
# carrier billing: member-facing actions on the carrier's shared prepaid balance
# (e.g. nudge the owner to add funds). Owner-only balance/topup lives at
# /users/me/billing. Payment surface — hidden from the MCP tool surface.
api_router.include_router(
    carrier_billing.router,
    prefix="/carriers/{client_id}/billing",
    tags=["billing", "mcp_exclude"],
)
# documents: docs_esign owns workflow; driver_ops attaches/lists CDLs, MVRs
api_router.include_router(
    documents.router,
    prefix="/carriers/{client_id}/documents",
    tags=["documents", "agent:docs_esign", "agent:driver_ops"],
)
api_router.include_router(
    document_templates.generate_router,
    prefix="/carriers/{client_id}/documents",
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
    prefix="/carriers/{client_id}/esign",
    tags=["esign", "agent:docs_esign"],
)
# vehicles: fleet owns the fleet; driver_ops handles assignments
api_router.include_router(
    vehicles.router,
    prefix="/carriers/{client_id}/vehicles",
    tags=["vehicles", "agent:fleet", "agent:driver_ops"],
)
# tasks: self-evident
api_router.include_router(
    tasks.router,
    prefix="/carriers/{client_id}/tasks",
    tags=["tasks", "agent:tasks"],
)
api_router.include_router(
    compliance.alerts_router,
    prefix="/carriers/{client_id}/compliance",
    tags=["compliance", "mcp_exclude"],
)
# compliance: self-evident
api_router.include_router(
    compliance.router,
    prefix="/carriers/{client_id}/compliance",
    tags=["compliance", "agent:compliance"],
)
# incidents & claims: lives under compliance — owned by driver_ops + fleet
api_router.include_router(
    incidents.router,
    prefix="/carriers/{client_id}/compliance",
    tags=["incidents", "agent:driver_ops", "agent:fleet"],
)
# claim pipeline: events, stakeholders, estimates per claim
api_router.include_router(
    claim_pipeline.router,
    prefix="/carriers/{client_id}/compliance",
    tags=["incidents", "agent:driver_ops", "agent:fleet"],
)
# compliance disputes: violation dispute tracker + lawyer escalation
api_router.include_router(
    compliance_disputes.router,
    prefix="/carriers/{client_id}/compliance",
    tags=["compliance", "agent:compliance"],
)
# insurance_contacts: insurance is a compliance + fleet concern
api_router.include_router(
    insurance_contacts.router,
    prefix="/carriers/{client_id}/insurance-contacts",
    tags=["insurance-contacts", "agent:compliance", "agent:fleet"],
)
# credentials: compliance owns currency checks
api_router.include_router(
    credentials.router,
    prefix="/carriers/{client_id}/credentials",
    tags=["credentials", "agent:compliance"],
)
# permits: fleet manages vehicle permits
api_router.include_router(
    permits.router,
    prefix="/carriers/{client_id}/permits",
    tags=["permits", "agent:fleet"],
)
# permit_portal: portal interaction endpoints (portal metadata, config, sync)
api_router.include_router(
    permit_portal.router,
    prefix="/carriers/{client_id}/permits",
    tags=["permits", "agent:fleet"],
)
# payment-cards: permits portal payment card management
api_router.include_router(
    payment_cards.router,
    prefix="/carriers/{client_id}/payment-cards",
    tags=["payment-cards", "agent:fleet"],
)
# Telematics integrations (Samsara)
api_router.include_router(
    integrations.router,
    prefix="/carriers/{client_id}/integrations",
    tags=["integrations", "agent:safety"],
)
# Safety events (from telematics providers)
api_router.include_router(
    safety_events.router,
    prefix="/carriers/{client_id}/safety-events",
    tags=["safety-events", "agent:safety"],
)
# Driver mappings (per-integration)
api_router.include_router(
    driver_mappings.router,
    prefix="/carriers/{client_id}/integrations/{integration_id}/driver-mappings",
    tags=["driver-mappings", "agent:safety"],
)

api_router.include_router(
    client_users.router,
    prefix="/carriers/{client_id}/users",
    tags=["client-users", "mcp_exclude"],
)
api_router.include_router(
    bot_groups.router,
    prefix="/carriers/{client_id}/bot-groups",
    tags=["bot-groups", "mcp_exclude"],
)
api_router.include_router(
    bot_dms.router,
    prefix="/carriers/{client_id}/bot-dms",
    tags=["bot-dms", "mcp_exclude"],
)
# scheduled_tasks: self-evident
api_router.include_router(
    scheduled_tasks.router,
    prefix="/carriers/{client_id}/scheduled-tasks",
    tags=["scheduled-tasks", "agent:tasks"],
)
# search: per-carrier command-palette search across drivers and vehicles
api_router.include_router(
    search.router,
    prefix="/carriers/{client_id}/search",
    tags=["search", "mcp_exclude"],
)
# search: global cross-carrier search for command palette
api_router.include_router(
    search_global_router,
    prefix="/search",
    tags=["search", "mcp_exclude"],
)
# usage: per-carrier AI credit and count usage reporting (settings UI)
api_router.include_router(
    usage.router,
    prefix="/carriers/{client_id}/usage",
    tags=["usage", "mcp_exclude"],
)

# Activity Log — carrier-scoped audit trail
api_router.include_router(
    activity_log.router,
    prefix="/carriers/{client_id}/activity-log",
    tags=["activity-log", "mcp_exclude"],
)

# Onboarding — carrier-scoped onboarding state tracking
api_router.include_router(
    onboarding.router,
    prefix="/carriers/{client_id}/onboarding",
    tags=["onboarding", "mcp_exclude"],
)

# Fleet Maintenance — vehicle-scoped routes (PM schedules, per-vehicle work orders/dvir)
api_router.include_router(
    fleet_maintenance.vehicle_router,
    prefix="/carriers/{client_id}/vehicles",
    tags=["fleet-maintenance", "mcp_exclude"],
)
# Fleet Maintenance — client-scoped routes (all work orders, all dvir, update/delete)
api_router.include_router(
    fleet_maintenance.client_router,
    prefix="/carriers/{client_id}",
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

# Notification preferences (user-scoped, personal settings)
api_router.include_router(
    notification_preferences.catalog_router,
    prefix="/notification-events",
    tags=["notifications", "mcp_exclude"],
)
api_router.include_router(
    notification_preferences.preferences_router,
    prefix="/users/me/notification-preferences",
    tags=["notifications", "mcp_exclude"],
)
api_router.include_router(
    notification_preferences.inbox_channels_router,
    prefix="/users/me/inbox-channel-notifications",
    tags=["notifications", "mcp_exclude"],
)

# Molly memories (user-scoped, personal AI preferences)
api_router.include_router(
    molly_memories.router,
    prefix="/users/me/memories",
    tags=["molly", "mcp_exclude"],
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

# UnifiedChat — API routes (feature-gated by APP_UNIFIEDCHAT_ENABLED)
# Routes are always registered so tests that mount individual routers still
# work; the dependency returns 404 at request time when the flag is off.
_uc_gate = [Depends(require_unifiedchat_enabled)]

api_router.include_router(
    uc_conversations.router,
    prefix="/unifiedchat/conversations",
    tags=["unifiedchat-conversations", "mcp_exclude"],
    dependencies=_uc_gate,
)
api_router.include_router(
    uc_contacts.router,
    prefix="/unifiedchat/contacts",
    tags=["unifiedchat-contacts", "mcp_exclude"],
    dependencies=_uc_gate,
)
api_router.include_router(
    uc_inboxes.router,
    prefix="/unifiedchat/inboxes",
    tags=["unifiedchat-inboxes", "mcp_exclude"],
    dependencies=_uc_gate,
)
api_router.include_router(
    uc_messages.router,
    prefix="/unifiedchat/conversations/{conversation_id}/messages",
    tags=["unifiedchat-messages", "mcp_exclude"],
    dependencies=_uc_gate,
)
api_router.include_router(
    uc_attachments.router,
    prefix="/unifiedchat/attachments",
    tags=["unifiedchat-attachments", "mcp_exclude"],
    dependencies=_uc_gate,
)

# UnifiedChat — WebSocket
api_router.include_router(
    uc_ws.router,
    prefix="/unifiedchat/ws",
    tags=["unifiedchat-ws", "mcp_exclude"],
    dependencies=_uc_gate,
)

# UnifiedChat — Webhook routes
api_router.include_router(
    uc_webhook_telegram.router,
    prefix="/unifiedchat/webhooks/telegram",
    tags=["unifiedchat-webhooks", "mcp_exclude"],
    dependencies=_uc_gate,
)
api_router.include_router(
    uc_webhook_agentmail.router,
    prefix="/unifiedchat/webhooks/agentmail",
    tags=["unifiedchat-webhooks", "mcp_exclude"],
    dependencies=_uc_gate,
)
api_router.include_router(
    uc_webhook_resend.router,
    prefix="/unifiedchat/webhooks/resend",
    tags=["unifiedchat-webhooks", "mcp_exclude"],
    dependencies=_uc_gate,
)
api_router.include_router(
    uc_webhook_sms.router,
    prefix="/unifiedchat/webhooks/sms",
    tags=["unifiedchat-webhooks", "mcp_exclude"],
    dependencies=_uc_gate,
)
api_router.include_router(
    uc_webhook_calls.router,
    prefix="/unifiedchat/webhooks/calls",
    tags=["unifiedchat-webhooks", "mcp_exclude"],
    dependencies=_uc_gate,
)
# RingCentral — single endpoint per inbox handles SMS, telephony, and
# recording events. Validation handshake is performed on the same path.
api_router.include_router(
    uc_webhook_ringcentral.router,
    prefix="/unifiedchat/webhooks/ringcentral",
    tags=["unifiedchat-webhooks", "mcp_exclude"],
    dependencies=_uc_gate,
)

# UnifiedChat — Twilio Voice SDK browser access tokens (operator browsers
# registering as Twilio Devices for the unified voice channel).  Gated by
# the same flag as the rest of UnifiedChat since it depends on the
# unifiedchat inbox resolver and Twilio credentials under APP_UNIFIEDCHAT__*.
api_router.include_router(
    uc_twilio_voice.router,
    prefix="/unifiedchat/voice",
    tags=["unifiedchat-voice", "mcp_exclude"],
    dependencies=_uc_gate,
)
# RingCentral Web Phone SDK browser credentials — analogous to
# ``uc_twilio_voice``. Returned credentials are scoped to inboxes whose
# phone provider is ``ringcentral``.
api_router.include_router(
    uc_ringcentral_voice.router,
    prefix="/unifiedchat/voice/ringcentral",
    tags=["unifiedchat-voice", "mcp_exclude"],
    dependencies=_uc_gate,
)
