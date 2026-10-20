import importlib.util

from fastapi import APIRouter, Depends

from src.api.agent_action import (
    AGENT_ACTIONS_IN_CORE,
    AGENT_ACTIVITY_IN_CORE,
    AGENT_DIGEST_IN_CORE,
)
from src.api.v1.endpoints import (
    active_counts,
    activity_log,
    admin,
    admin_analytics,
    admin_audit_log,
    admin_carrier_limits,
    admin_carriers,
    admin_delinquency,
    admin_mcp_usage,
    admin_permit_health,
    admin_screening,
    admin_stats,
    admin_subscription_tiers,
    admin_subscriptions,
    admin_usage,
    announcements,
    application_questions,
    auth,
    autopilot,
    billing,
    binder,
    bot_dms,
    bot_groups,
    candidates,
    carrier_billing,
    carrier_memories,
    carriers,
    chains_outreach,
    claim_pipeline,
    client_users,
    compliance,
    compliance_disputes,
    credentials,
    document_examiner_verification,
    document_exports,
    document_templates,
    documents,
    driver_mappings,
    drivers,
    esign,
    fleet_maintenance,
    incidents,
    insurance_contacts,
    integrations,
    integrations_hub,
    lead_prequal,
    mcp_connectors,
    medical_examiners,
    molly_memories,
    molly_query,
    motive_oauth,
    notification_automations,
    notification_preferences,
    notifications,
    onboarding,
    permit_cards,
    permit_portal,
    permits,
    personal_schedules,
    pev,
    public,
    public_binder,
    public_uploads,
    research,
    resource_tags,
    safety_events,
    scheduled_tasks,
    screening_integrations,
    search,
    subscription,
    tasks,
    telegram,
    uc_attachments,
    uc_contacts,
    uc_conversations,
    uc_inboxes,
    uc_messages,
    uc_ringcentral_voice,
    uc_sender_rules,
    uc_twilio_voice,
    uc_webhook_agentmail,
    uc_webhook_calls,
    uc_webhook_resend,
    uc_webhook_ringcentral,
    uc_webhook_sms,
    uc_webhook_telegram,
    uc_ws,
    usage,
    user_connections,
    user_onboarding,
    users,
    vehicle_equipment,
    vehicles,
    webhook_motive,
    webhooks,
)
from src.api.v1.endpoints.esign import global_router as esign_global_router
from src.api.v1.endpoints.esign import pages_router as esign_pages_router
from src.api.v1.endpoints.search import global_router as search_global_router
from src.deps.feature_flags import (
    require_subscription_enabled,
    require_unifiedchat_enabled,
)
from src.utils.webhook_body import webhook_body_limit

#: Whether the pinned ``fleetmule-core`` carries the autonomy policy.
#:
#: This arrives in three merges — the core change and its release tag, then a
#: pin bump here, then this code — and until the middle one lands the module
#: does not exist at the version this repo installs. Importing the endpoint
#: unconditionally would take the whole app down on boot for the length of that
#: window, and nothing enforces the order: this repo's ``test`` job is
#: ``if: false``, so a branch landing before the pin bump gets a green tick.
#:
#: ``find_spec`` rather than ``try: import`` on purpose — the question is "is
#: the sibling module there", and catching ImportError around the endpoint
#: import would also swallow a genuine mistake in the endpoint's *own* imports
#: and silently unregister the routes.
_AGENT_POLICY_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.agent_policy") is not None
)
if _AGENT_POLICY_IN_CORE:
    from src.api.v1.endpoints import agent_policy  # noqa: E402
if AGENT_ACTIONS_IN_CORE:
    from src.api.v1.endpoints import agent_actions  # noqa: E402
if AGENT_ACTIVITY_IN_CORE:
    from src.api.v1.endpoints import agent_activity  # noqa: E402
if AGENT_DIGEST_IN_CORE:
    from src.api.v1.endpoints import agent_digests  # noqa: E402


#: Same three-merge window, same reasoning, for the single-use page a portal
#: sign-in is typed into.
_PORTAL_LOGIN_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.portal_login_service") is not None
)
if _PORTAL_LOGIN_IN_CORE:
    from src.api.v1.endpoints import public_portal_login  # noqa: E402

#: Same three-merge window, same reasoning, for a carrier's own
#: screening-vendor account (StarPoint MVR, tickets 1-3's core release).
_SCREENING_ACCOUNTS_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.screening_account_service")
    is not None
)
if _SCREENING_ACCOUNTS_IN_CORE:
    from src.api.v1.endpoints import screening_accounts  # noqa: E402

#: Same three-merge window, same reasoning, for merging a person's second
#: record into the first (the duplicate banner's merge button).
_DRIVER_MERGE_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.driver_merge_service") is not None
)
if _DRIVER_MERGE_IN_CORE:
    from src.api.v1.endpoints import driver_merges  # noqa: E402

#: Same three-merge window, same reasoning, for the Molly connectors directory
#: (catalog, generic OAuth engine): it needs ``fleetmule_core.connectors`` and
#: the ``mcp_oauth_clients`` storage from the core release.
_CONNECTORS_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.connectors") is not None
    and importlib.util.find_spec("fleetmule_core.services.mcp_oauth_client_service")
    is not None
)
if _CONNECTORS_IN_CORE:
    from src.api.v1.endpoints import connectors  # noqa: E402

#: Same three-merge window, same reasoning, for the live read-only telematics
#: routes (locations, HOS, DVIRs, fault codes, roster search) Molly reads
#: through the agent tool manifest. Until the pin carries the service the
#: router is not mounted, so the committed manifest must not list its tools
#: either.
_TELEMATICS_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.telematics_service") is not None
)
if _TELEMATICS_IN_CORE:
    from src.api.v1.endpoints import telematics  # noqa: E402

#: Same three-merge window, same reasoning, for corrective actions on FMCSA
#: records, the audit-readiness report and crash DataQ requests. The reads are
#: tagged, so the committed manifest must not list them until the pin carries
#: the service; the writes are untagged either way.
CORRECTIVE_ACTIONS_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.corrective_action_service")
    is not None
)
if CORRECTIVE_ACTIONS_IN_CORE:
    from src.api.v1.endpoints import compliance_corrective_actions  # noqa: E402

api_router = APIRouter()

# ``agent:*`` tags classify routes for the Telegram bot's per-domain
# sub-agents; a route can carry more than one when its tool is useful to
# multiple domains (e.g. drivers spans hiring + driver_ops). A route is
# exposed as an MCP tool iff it carries at least one ``agent:*`` tag —
# ``TagFilter`` in ``src/main.py`` enforces this. To keep a specific
# handler off the agent surface, drop the router-level ``agent:*`` tag
# and re-add it at the route decorator only where safe.

# Auth & Users — no agent:* tag → excluded from MCP/Tier-2 automatically
api_router.include_router(auth.router, prefix="/auth", tags=["auth"])
# users.context_router: GET /me — not needed by sub-agents via MCP/REST.
api_router.include_router(
    users.context_router,
    prefix="/users",
    tags=["users"],
)
# users.router: PATCH /me (self-management) — sub-agents must not be able
# to update user profiles or change passwords.  No agent:* tag → excluded.
api_router.include_router(
    users.router,
    prefix="/users",
    tags=["users"],
)
# Carrier-owner prepaid balance / topups / ledger — global, keyed to the user
# (not a carrier). Hidden from the MCP surface (payment surface).
api_router.include_router(
    billing.router,
    prefix="/users/me/billing",
    tags=["billing"],
)
# Per-user external tool connections (Google Workspace) — user-scoped like
# billing. No agent:* tags on ANY of these routes: agents must not be able to
# list, mint tokens for, or sever a user's connections via the MCP surface.
api_router.include_router(
    user_connections.router,
    prefix="/users/me/connections",
    tags=["user_connections"],
)
# Unauthenticated OAuth landing for Google's browser redirect — identity
# comes from the signed state token, not a bearer JWT.
api_router.include_router(
    user_connections.callback_router,
    prefix="/connections",
    tags=["user_connections"],
)
# Molly connectors directory — user-scoped, no agent:* tags (Molly must never
# list, connect, sever or read credentials of connectors via the MCP surface).
# The callback is unauthenticated: identity comes from the signed state token.
if _CONNECTORS_IN_CORE:
    api_router.include_router(
        connectors.router,
        prefix="/users/me/connectors",
        tags=["connectors"],
    )
    api_router.include_router(
        connectors.public_router,
        prefix="/connectors",
        tags=["connectors"],
    )
# Per-user custom MCP servers — same policy as connections: no agent:* tags
# on ANY of these routes, so Molly can never manage the servers it is later
# handed tools from.
api_router.include_router(
    mcp_connectors.router,
    prefix="/users/me/mcp-connectors",
    tags=["mcp_connectors"],
)
# Carrier-owner monthly platform subscription + owner usage analytics. Same
# owner-keyed surface as the balance; hidden from the MCP surface (payment).
# Feature-gated by APP_SUBSCRIPTION_ENABLED (routes 404 at request time when
# off); registered unconditionally so router-mount tests stay stable.
api_router.include_router(
    subscription.router,
    prefix="/users/me/billing",
    tags=["billing"],
    dependencies=[Depends(require_subscription_enabled)],
)
# Owner permit-card pool + per-carrier assignment (raw cards for permit portals).
# Global, keyed to the owner-user. Hidden from the MCP surface (payment surface).
api_router.include_router(
    permit_cards.router,
    prefix="/users/me/permit-cards",
    tags=["permit-cards"],
)
api_router.include_router(admin.router, prefix="/admin", tags=["admin"])
api_router.include_router(
    admin_carriers.router,
    prefix="/admin",
    tags=["admin"],
)
api_router.include_router(
    admin_usage.router,
    prefix="/admin",
    tags=["admin"],
)
api_router.include_router(
    admin_carrier_limits.router,
    prefix="/admin",
    tags=["admin"],
)
api_router.include_router(
    admin_delinquency.router,
    prefix="/admin",
    tags=["admin"],
)
# Support actions on a driver's paid screenings (re-open a PSP, with refund).
# Money-moving and super-admin only — kept off the agent:* surface like the
# other admin billing routers.
api_router.include_router(
    admin_screening.router,
    prefix="/admin",
    tags=["admin"],
)
api_router.include_router(
    admin_subscription_tiers.router,
    prefix="/admin",
    tags=["admin"],
    dependencies=[Depends(require_subscription_enabled)],
)
api_router.include_router(
    admin_subscriptions.router,
    prefix="/admin",
    tags=["admin"],
    dependencies=[Depends(require_subscription_enabled)],
)
api_router.include_router(
    admin_audit_log.router,
    prefix="/admin",
    tags=["admin"],
)
api_router.include_router(
    admin_analytics.router,
    prefix="/admin",
    tags=["admin"],
)
# MCP usage tracking read API. Exposing usage stats to the very surface
# they measure would be a privacy leak, so this router carries no
# ``agent:*`` tag and stays off the MCP tool list.
api_router.include_router(
    admin_mcp_usage.router,
    prefix="/admin",
    tags=["admin"],
)
# Permit portal health-check results (R2 synthetic monitoring). Ops/eng
# surface only — no agent:* tag, so it stays off the MCP tool list.
api_router.include_router(
    admin_permit_health.router,
    prefix="/admin",
    tags=["admin"],
)
# Admin stats — users↔carriers hierarchy + carrier-activity. Surfaces
# billing-sensitive balance data, so it's kept off the agent:* surface
# (precedent: admin_delinquency).
api_router.include_router(
    admin_stats.router,
    prefix="/admin",
    tags=["admin"],
)

# Core Entities
# ── Carriers router (RBV2.7: BC /clients shim removed) ───────────────────────
# The canonical path /carriers is the sole mount as of RBV2.7.
# The /clients BC shim (added in RBV2.4, removed in RBV2.7) is gone.
# NOTE: clients.router is intentionally omitted — carriers.router supersedes it.
api_router.include_router(
    carriers.router,
    prefix="/carriers",
    tags=["carriers"],
)

# Molly Query: one governed read-only query over a company's data (and across
# the user's companies). ``agent:query`` is hand-written in the agents repo; the
# Tier-2 tool generator skips it. Gated per entity inside the engine.
api_router.include_router(
    molly_query.carrier_router,
    prefix="/carriers/{client_id}/query",
    tags=["molly_query", "agent:query"],
)
api_router.include_router(
    molly_query.router,
    prefix="/query",
    tags=["molly_query", "agent:query"],
)

# Nested under Carrier
# drivers: hiring converts candidate→driver; driver_ops owns day-to-day
api_router.include_router(
    drivers.router,
    prefix="/carriers/{client_id}/drivers",
    tags=["drivers", "agent:hiring", "agent:driver_ops"],
)
# archive_driver_post: the POST spelling of archive_driver, for the web app only
# and deliberately NO ``agent:*`` tag (see ``drivers.untagged_router``).
api_router.include_router(
    drivers.untagged_router,
    prefix="/carriers/{client_id}/drivers",
    tags=["drivers"],
)
# Merging a second record into a driver or candidate: same prefixes,
# deliberately NO ``agent:*`` tag. It archives a record and moves its whole
# history for good, on a judgement that two records are one person — the
# carrier's call from the duplicate banner, not something a model decides.
if _DRIVER_MERGE_IN_CORE:
    api_router.include_router(
        driver_merges.drivers_router,
        prefix="/carriers/{client_id}/drivers",
        tags=["drivers"],
    )
    api_router.include_router(
        driver_merges.candidates_router,
        prefix="/carriers/{client_id}/candidates",
        tags=["candidates"],
    )
# FMCSA National Registry medical-examiner lookup: deliberately NO ``agent:*``
# tag (unofficial API behind a paid captcha solve; see the endpoint module).
api_router.include_router(
    medical_examiners.router,
    prefix="/carriers/{client_id}/medical-examiners",
    tags=["medical-examiners"],
)
# candidates: pre-driver, owned by hiring
api_router.include_router(
    candidates.router,
    prefix="/carriers/{client_id}/candidates",
    tags=["candidates", "agent:hiring"],
)
# candidates internal: application form CRUD — exposed to agent:hiring
api_router.include_router(
    candidates.internal_router,
    prefix="/carriers/{client_id}/candidates",
    tags=["candidates", "agent:hiring"],
)
# create_medstop_test_request: legacy alias of order_medstop_drug_test, web app
# only, deliberately NO ``agent:*`` tag (see ``candidates.legacy_router``).
api_router.include_router(
    candidates.legacy_router,
    prefix="/carriers/{client_id}/candidates",
    tags=["candidates"],
)
# candidate PDF exports: same prefix, deliberately NO ``agent:*`` tag.
#
# The tag has two consumers — the Tier-2 manifest and the MCP tag filter —
# and both read it as "this is a tool a model may call". These routes answer
# with a PDF, which a model cannot pass on or read, so offering them produces
# a call that spends a context window and cannot succeed. The web app keeps
# downloading them from the same paths.
api_router.include_router(
    candidates.export_router,
    prefix="/carriers/{client_id}/candidates",
    tags=["candidates"],
)
# application questions: the carrier's own questions appended to the driver
# application. Edited in Settings → Hiring Pipeline, answered in the driver
# portal.
#
# Deliberately carries NO ``agent:*`` tag, so the whole set is invisible to the
# tgbot sub-agents. Authoring the wording of what every applicant is asked is a
# recruiter's editorial decision, not a step in any hiring workflow a model
# drives — and ``delete_application_question`` hard-deletes the question along
# with every answer already given to it. The answers themselves stay readable
# to agents on the candidate/driver detail endpoints, which is the only part of
# this feature an agent has a reason to see.
api_router.include_router(
    application_questions.router,
    prefix="/carriers/{client_id}/application-questions",
    tags=["candidates"],
)
# lead pre-qualification: a carrier's yes/no questions for drivers applying,
# each with the answer it wants. Untagged for the same reason as the
# application questions above: the wording every applicant is asked is a
# recruiter's editorial decision, and the delete is destructive. What an agent
# needs — how a candidate answered — is on the candidate and driver reads.
api_router.include_router(
    lead_prequal.router,
    prefix="/carriers/{client_id}/lead-prequal",
    tags=["candidates"],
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
    tags=["billing"],
)
# document exports: untagged, so off the agent tool surface. Mounted before
# documents.router, whose /{document_id} routes would otherwise claim "exports".
api_router.include_router(
    document_exports.router,
    prefix="/carriers/{client_id}/documents/exports",
    tags=["documents"],
)
# document examiner verification: untagged (live, paid registry lookup). Mounted
# before documents.router, whose /{document_id} routes are a sibling prefix.
api_router.include_router(
    document_examiner_verification.router,
    prefix="/carriers/{client_id}/documents/{document_id}/examiner-verification",
    tags=["documents"],
)
# documents: docs_esign owns workflow; driver_ops attaches/lists CDLs, MVRs
api_router.include_router(
    documents.router,
    prefix="/carriers/{client_id}/documents",
    tags=["documents", "agent:docs_esign", "agent:driver_ops"],
)
# documents: correcting the licence number read off a CDL. Untagged, so off
# the agent tool surface — it rewrites what the ENG-952 licence check compares
# paid orders against; see ``correct_cdl_license_number``.
api_router.include_router(
    documents.cdl_correction_router,
    prefix="/carriers/{client_id}/documents",
    tags=["documents"],
)
api_router.include_router(
    document_templates.generate_router,
    prefix="/carriers/{client_id}/documents",
    tags=["documents"],
)
api_router.include_router(
    document_templates.carrier_template_router,
    prefix="/carriers/{client_id}/document-templates",
    tags=["document-templates"],
)
api_router.include_router(
    esign_global_router,
    prefix="/esign",
    tags=["esign"],
)
# Same prefix as esign.router but no agent:* tag. Designer PDF page
# insert/delete: overlay remapping is browser-only; exposing this as a Molly
# tool would let a model rewrite s3_key and silently shift every later
# placement. Package "Download All" and the template editor's preview: a zip
# and a PDF, which a tool would read as text.
api_router.include_router(
    esign_pages_router,
    prefix="/carriers/{client_id}/esign",
    tags=["esign"],
)
# esign: the e-sign 9-step workflow, owned by docs_esign
api_router.include_router(
    esign.router,
    prefix="/carriers/{client_id}/esign",
    tags=["esign", "agent:docs_esign"],
)
# chains outreach: ahead of vehicles.router, whose ``/{vehicle_id}`` would
# otherwise take ``/chains-outreach`` and answer 422. Fleet only, unlike the
# vehicles router: the fleet agent is the one whose prompt teaches these tools,
# and a sub-agent holding a messaging tool it was never taught is how drivers
# get texted without anyone meaning to.
api_router.include_router(
    chains_outreach.router,
    prefix="/carriers/{client_id}/vehicles/chains-outreach",
    tags=["vehicles", "agent:fleet"],
)
# vehicles scan: untagged on purpose (see vehicles.scan_router), and mounted
# ahead of vehicles.router so a POST /{vehicle_id} added there later cannot
# swallow /scan-registration as a vehicle id.
api_router.include_router(
    vehicles.scan_router,
    prefix="/carriers/{client_id}/vehicles",
    tags=["vehicles"],
)
# vehicles: fleet owns the fleet; driver_ops handles assignments
api_router.include_router(
    vehicles.router,
    prefix="/carriers/{client_id}/vehicles",
    tags=["vehicles", "agent:fleet", "agent:driver_ops"],
)
# Tags (ENG-818): human-only, so no ``agent:*`` tag on any of them — see
# ``endpoints/resource_tags.py``. Each sits under the prefix of the record it
# tags, behind that record's own edit permission.
for _tag_router, _prefix, _tag in (
    (resource_tags.driver_router, "/carriers/{client_id}/drivers", "drivers"),
    (
        resource_tags.candidate_router,
        "/carriers/{client_id}/candidates",
        "candidates",
    ),
    (resource_tags.vehicle_router, "/carriers/{client_id}/vehicles", "vehicles"),
    (resource_tags.catalog_router, "/carriers/{client_id}/tags", "tags"),
):
    api_router.include_router(_tag_router, prefix=_prefix, tags=[_tag])
# vehicle equipment: a truck's tablets and toll transponders. ``agent:fleet``
# only, like the binder: fleet already owns the vehicle, and driver_ops reaches
# vehicles for assignments, which devices have nothing to do with.
api_router.include_router(
    vehicle_equipment.router,
    prefix="/carriers/{client_id}/equipment",
    tags=["vehicle-equipment", "agent:fleet"],
)
# truck binder: the per-truck digital permit book.
#
# ``agent:fleet`` ONLY, deliberately. A binder is composed for a vehicle, so
# fleet is its natural home — and every extra domain tag is a second sub-agent
# prompt that has to teach the same workflow and a second one that goes stale.
# The orchestrator reaches it the way it reaches every other vehicle capability:
# delegate_to_fleet.
api_router.include_router(
    binder.router,
    prefix="/carriers/{client_id}/binder",
    tags=["binder", "agent:fleet"],
)
# Binder writes that stay off the agent tool surface: revoking a share link an
# inspector may be holding, and rewriting the carrier's binder policy. Both are
# permission-gated too, but carrying no `agent:*` tag is what keeps them out of
# a model's tool list in the first place.
api_router.include_router(
    binder.internal_router,
    prefix="/carriers/{client_id}/binder",
    tags=["binder"],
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
    tags=["compliance"],
)
# Untagged: acknowledging an inspection hides it from the "not yet linked"
# warning, a person's decision, so it is no agent tool (CRITICAL_OPERATION_IDS).
api_router.include_router(
    compliance.inspection_ack_router,
    prefix="/carriers/{client_id}/compliance",
    tags=["compliance"],
)
# compliance: self-evident
api_router.include_router(
    compliance.router,
    prefix="/carriers/{client_id}/compliance",
    tags=["compliance", "agent:compliance"],
)
# incidents & claims: lives under compliance — compliance + driver_ops + fleet
api_router.include_router(
    incidents.router,
    prefix="/carriers/{client_id}/compliance",
    tags=["incidents", "agent:compliance", "agent:driver_ops", "agent:fleet"],
)
# presign_incident_attachment_upload: web-app only, deliberately NO ``agent:*``
# tag (see ``incidents.untagged_router``).
api_router.include_router(
    incidents.untagged_router,
    prefix="/carriers/{client_id}/compliance",
    tags=["incidents"],
)
# claim pipeline: events, stakeholders, estimates per claim
api_router.include_router(
    claim_pipeline.router,
    prefix="/carriers/{client_id}/compliance",
    tags=["incidents", "agent:compliance", "agent:driver_ops", "agent:fleet"],
)
# compliance disputes: violation dispute tracker + lawyer escalation
api_router.include_router(
    compliance_disputes.router,
    prefix="/carriers/{client_id}/compliance",
    tags=["compliance", "agent:compliance"],
)
# corrective actions + audit-readiness report: reads tagged so Molly can report
# on them; every write (recording a review, close-out, a crash DataQ) is a
# person's, so that router carries no agent:* tag.
if CORRECTIVE_ACTIONS_IN_CORE:
    api_router.include_router(
        compliance_corrective_actions.router,
        prefix="/carriers/{client_id}/compliance",
        tags=["compliance", "agent:compliance"],
    )
    api_router.include_router(
        compliance_corrective_actions.write_router,
        prefix="/carriers/{client_id}/compliance",
        tags=["compliance"],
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
    tags=["credentials"],
)
# screening_accounts: a carrier's own screening-vendor login (StarPoint MVR
# today). Its own prefix rather than a path under /credentials — that
# router's GET /{credential_id} takes an int path param and would 422 before
# ever reaching a string ``provider`` segment here. No router-level agent:*
# tag: only GET .../status opts in per-route (see that module's docstring).
if _SCREENING_ACCOUNTS_IN_CORE:
    api_router.include_router(
        screening_accounts.router,
        prefix="/carriers/{client_id}/screening-accounts",
        tags=["screening-accounts"],
    )
# carrier memories: Molly-Carrier knowledge (carrier-scoped)
api_router.include_router(
    carrier_memories.router,
    prefix="/carriers/{client_id}/memories",
    tags=["molly"],
)
# autopilot: Molly's inbox triage — learned rules, activity log, triage queue.
# Two routers on one prefix, and the tag is the difference. Only the read half
# carries agent:compliance, so the compliance sub-agent can read the triage
# queue and the rule ladder as tools. The write half is untagged and therefore
# invisible to TagFilter: accepting a rule, reverting one, undoing an action and
# editing the threshold policy are the controls *over* Molly, and an agent that
# holds them can approve its own rules and loosen its own limits.
api_router.include_router(
    autopilot.read_router,
    prefix="/carriers/{client_id}/autopilot",
    tags=["molly", "autopilot", "agent:compliance"],
)
api_router.include_router(
    autopilot.write_router,
    prefix="/carriers/{client_id}/autopilot",
    tags=["molly", "autopilot"],
)
# agent-policy: what Molly is allowed to do for this carrier. Same read/write
# split as autopilot above and for a stronger reason — these are the controls
# over the agent itself. The tagged GET lets her explain her own limits when
# asked; the untagged writes are the only thing standing between her and
# raising her own autonomy level or resuming herself after somebody pressed
# stop, because the agent acts as the signed-in user and no permission check
# can tell the two apart.
if _AGENT_POLICY_IN_CORE:
    api_router.include_router(
        agent_policy.read_router,
        prefix="/carriers/{client_id}/agent-policy",
        tags=["molly", "agent-policy", "agent:settings"],
    )
    api_router.include_router(
        agent_policy.write_router,
        prefix="/carriers/{client_id}/agent-policy",
        tags=["molly", "agent-policy"],
    )
# agent-actions: what Molly did or asked to do, and the decisions on it. The same
# split once more, for the most direct reason of the three: an agent that could
# reach approve would turn every proposal into an action it took on its own. The
# tagged reads let her say what is waiting on a person.
if AGENT_ACTIONS_IN_CORE:
    api_router.include_router(
        agent_actions.read_router,
        prefix="/carriers/{client_id}/agent-actions",
        tags=["molly", "agent-actions", "agent:tasks"],
    )
    api_router.include_router(
        agent_actions.write_router,
        prefix="/carriers/{client_id}/agent-actions",
        tags=["molly", "agent-actions"],
    )
    api_router.include_router(
        agent_actions.me_router,
        prefix="/users",
        tags=["users", "agent-actions"],
    )
# agent-activity: what Molly did, read from every record of it. Reads only, and
# tagged like the agent-action listing beside it; doing anything about an item
# is left to the untagged agent-actions and agent-policy write routers above.
if AGENT_ACTIVITY_IN_CORE:
    api_router.include_router(
        agent_activity.read_router,
        prefix="/carriers/{client_id}/agent-activity",
        tags=["molly", "agent-activity", "agent:tasks"],
    )
# permits: fleet manages vehicle permits
api_router.include_router(
    permits.router,
    prefix="/carriers/{client_id}/permits",
    tags=["permits", "agent:fleet"],
)
# permit_portal: portal interaction endpoints (portal metadata, config, sync)
# NOTE: no router-level "agent:fleet" tag here (unlike permits.router above).
# schedule_permit_retry can enroll a vehicle and drive a decrypted-card
# checkout, so it must never be an agent/MCP tool (see B2 in
# docs/tickets/permit-monitoring-2-api-pr503-fixes.md). Every other endpoint
# in this router opts in individually via its own `tags=["agent:fleet"]`
# (the same per-endpoint opt-in pattern used by carriers.router /
# client_users.router), so this mount intentionally omits it.
api_router.include_router(
    permit_portal.router,
    prefix="/carriers/{client_id}/permits",
    tags=["permits"],
)
# Integrations hub — MUST be included before integrations.router below.
# integrations.router mounts GET /{integration_id} on this same prefix, which
# would otherwise swallow GET /hub-status (FastAPI tries to parse
# "hub-status" as the int path param and returns 422) — route matching
# follows include_router() order, not path specificity.
api_router.include_router(
    integrations_hub.router,
    prefix="/carriers/{client_id}/integrations",
    tags=["integrations"],
)
# Screening credentials — MUST also precede integrations.router, for the same
# reason as the hub above: GET /{integration_id} would parse "screening" as an
# int path param and answer 422.
api_router.include_router(
    screening_integrations.router,
    prefix="/carriers/{client_id}/integrations/screening",
    tags=["integrations"],
)
# Telematics integrations (Samsara)
api_router.include_router(
    integrations.router,
    prefix="/carriers/{client_id}/integrations",
    tags=["integrations"],
)
# Safety events (from telematics providers)
api_router.include_router(
    safety_events.router,
    prefix="/carriers/{client_id}/safety-events",
    tags=["safety-events", "agent:safety"],
)
# Live telematics reads (Samsara / Motive / roster search) - read-only, tagged
# for Molly like the stored safety events they complement.
if _TELEMATICS_IN_CORE:
    api_router.include_router(
        telematics.router,
        prefix="/carriers/{client_id}/telematics",
        tags=["telematics", "agent:safety", "agent:fleet"],
    )
# Driver mappings (per-integration)
api_router.include_router(
    driver_mappings.router,
    prefix="/carriers/{client_id}/integrations/{integration_id}/driver-mappings",
    tags=["driver-mappings", "agent:safety"],
)
api_router.include_router(
    motive_oauth.router,
    prefix="/carriers/{client_id}/integrations/motive",
    tags=["integrations"],
)

api_router.include_router(
    client_users.router,
    prefix="/carriers/{client_id}/users",
    tags=["client-users"],
)
api_router.include_router(
    bot_groups.router,
    prefix="/carriers/{client_id}/bot-groups",
    tags=["bot-groups", "agent:settings"],
)
api_router.include_router(
    bot_dms.router,
    prefix="/carriers/{client_id}/bot-dms",
    tags=["bot-dms", "agent:settings"],
)
api_router.include_router(
    telegram.router,
    prefix="/carriers/{client_id}/telegram",
    tags=["telegram"],
)
# Personal schedules: a user's own Molly runs, owner-only, not carrier-nested.
# No ``agent:*`` tag: Molly manages them through hand-written orchestrator tools
# (agents D3), never through generated REST tools.
api_router.include_router(
    personal_schedules.router,
    prefix="/users/me/schedules",
    tags=["personal-schedules"],
)
# scheduled_tasks: self-evident
api_router.include_router(
    scheduled_tasks.router,
    prefix="/carriers/{client_id}/scheduled-tasks",
    tags=["scheduled-tasks", "agent:tasks"],
)
# Daily-brief enablement: same prefix, deliberately NO ``agent:*`` tag.
#
# The brief is seeded paused because starting a recurring outbound message is a
# decision a human makes. The tagged router above can toggle a system row's
# status, and the agent acts as the signed-in user — so no permission check
# could tell them apart. Leaving the tag off is the mechanism: an untagged
# route is not a tool. The tagged update route refuses ``daily_brief`` rows so
# this stays the only door.
api_router.include_router(
    scheduled_tasks.brief_router,
    prefix="/carriers/{client_id}/scheduled-tasks",
    tags=["scheduled-tasks"],
)
# compliance_reminders imports three fleetmule-core modules that arrive in a
# release later than this repo's pin, so it is imported under a guard: at the
# old pin the feature is simply absent, which is correct — core has no
# task_type for it either, so no carrier holds a row to configure.
try:
    from src.api.v1.endpoints import compliance_reminders
except ModuleNotFoundError:  # pragma: no cover — the pin window
    compliance_reminders = None

# compliance_reminders: the reminder setup page. Its own prefix rather than a
# path under scheduled-tasks, whose router already claims /{scheduled_task_id}
# and would match this one first. Deliberately NO ``agent:*`` tag: these are
# recurring outbound messages, and the agent acts as the signed-in user, so an
# untagged router is the only thing that keeps switching one on a human
# decision — the same mechanism the daily brief's enablement route uses.
if compliance_reminders is not None:
    api_router.include_router(
        compliance_reminders.router,
        prefix="/carriers/{client_id}/compliance-reminders",
        tags=["compliance-reminders"],
    )
# notification_automations: carrier-configured "notify_channels" automation
# rules (Notification Automations Phase 2, fleetmule-core#150)
api_router.include_router(
    notification_automations.router,
    prefix="/carriers/{client_id}/notification-automations",
    tags=["notification-automations", "agent:settings"],
)
# search: per-carrier command-palette search across drivers and vehicles
api_router.include_router(
    search.router,
    prefix="/carriers/{client_id}/search",
    tags=["search", "agent:hiring", "agent:driver_ops", "agent:fleet"],
)
# search: global cross-carrier search for command palette
api_router.include_router(
    search_global_router,
    prefix="/search",
    tags=["search"],
)
# active counts: drivers and units on past dates. Fleet owns units, driver_ops
# drivers, and a "how many were active last week" reaches either.
api_router.include_router(
    active_counts.router,
    prefix="/carriers/{client_id}/active-counts",
    tags=["active-counts", "agent:fleet", "agent:driver_ops"],
)
# usage: per-carrier AI credit and count usage reporting (settings UI)
api_router.include_router(
    usage.router,
    prefix="/carriers/{client_id}/usage",
    tags=["usage", "agent:settings"],
)

# Activity Log — carrier-scoped audit trail
api_router.include_router(
    activity_log.router,
    prefix="/carriers/{client_id}/activity-log",
    tags=["activity-log", "agent:settings"],
)

# Onboarding — carrier-scoped onboarding state tracking
api_router.include_router(
    onboarding.router,
    prefix="/carriers/{client_id}/onboarding",
    tags=["onboarding"],
)

# Fleet Maintenance — vehicle-scoped routes (PM schedules, per-vehicle work orders/dvir)
api_router.include_router(
    fleet_maintenance.vehicle_router,
    prefix="/carriers/{client_id}/vehicles",
    tags=["fleet-maintenance", "agent:fleet"],
)
# Fleet Maintenance — client-scoped routes (all work orders, all dvir, update/delete)
api_router.include_router(
    fleet_maintenance.client_router,
    prefix="/carriers/{client_id}",
    tags=["fleet-maintenance", "agent:fleet"],
)
# VIN Decode — top-level, any authenticated user
api_router.include_router(
    fleet_maintenance.vin_router,
    prefix="/vehicles",
    tags=["fleet-maintenance", "agent:fleet"],
)

# Document Templates (top-level, admin)
api_router.include_router(
    document_templates.template_router,
    prefix="/document-templates",
    tags=["document-templates"],
)

# notifications: task-adjacent
api_router.include_router(
    notifications.router,
    prefix="/notifications",
    tags=["notifications", "agent:tasks"],
)

# announcements: What's New feature — system-level, not carrier-scoped
api_router.include_router(
    announcements.router,
    prefix="/announcements",
    tags=["announcements"],
)

# Notification preferences (user-scoped, personal settings)
# agent:user_prefs — a dedicated domain, deliberately not agent:settings.
# These are one person's settings, and SettingsAgent is carrier-scoped and
# usable in group chats; the orchestrator's delegate_to_user_prefs refuses in
# a group conversation, which is the gate that keeps them one-to-one.
#
# An agent:* tag also publishes these as MCP tools (main.py filters the MCP
# surface on that prefix), where the orchestrator's gate does not apply.
# Checked and intended: an MCP session authenticates as one user and carries
# that identity into /users/me/*, so a caller reaches only their own settings
# and there is no audience to leak them to. The group gate answers a question
# that surface does not have.
api_router.include_router(
    notification_preferences.catalog_router,
    prefix="/notification-events",
    tags=["notifications", "agent:user_prefs"],
)
api_router.include_router(
    notification_preferences.preferences_router,
    prefix="/users/me/notification-preferences",
    tags=["notifications", "agent:user_prefs"],
)
api_router.include_router(
    notification_preferences.inbox_channels_router,
    prefix="/users/me/inbox-channel-notifications",
    tags=["notifications", "agent:user_prefs"],
)
# Molly's digest: when a person gets theirs is one more of their own settings,
# tagged like those above for the same reason. The digest itself is untagged —
# opening it records the person's click-through, which a tool must not.
if AGENT_DIGEST_IN_CORE:
    api_router.include_router(
        agent_digests.preferences_router,
        prefix="/users/me/digest-preferences",
        tags=["notifications", "agent:user_prefs"],
    )
    api_router.include_router(
        agent_digests.me_router,
        prefix="/users/me/agent-digests",
        tags=["molly", "agent-digests"],
    )

# Molly memories (user-scoped, personal AI preferences)
api_router.include_router(
    molly_memories.router,
    prefix="/users/me/memories",
    tags=["molly"],
)

# User onboarding ("Meet Molly" setup wizard state) — user-scoped, no
# carrier context. No agent:* tag → excluded from the MCP tool surface,
# matching the other /users/me routers.
api_router.include_router(
    user_onboarding.router,
    prefix="/users/me/onboarding",
    tags=["users"],
)

# Public & Webhooks
api_router.include_router(public.router, prefix="/public", tags=["public"])
# Public truck-binder inspector page. Unauthenticated by design — the share
# token IS the credential, and it expires. No `agent:*` tag: these are the
# anonymous read surfaces, and there is nothing here an agent should reach
# that the carrier-scoped binder router does not already expose.
api_router.include_router(
    public_binder.router, prefix="/public/binder", tags=["public"]
)
# Where an MCP client PUTs a file for an upload tool. Unauthenticated by
# design — the single-use link IS the credential, minted by the MCP
# ``create_upload_link`` tool. No `agent:*` tag: a model cannot send bytes.
api_router.include_router(
    public_uploads.router, prefix="/public/uploads", tags=["public"]
)
# The single-use page a state permit portal sign-in is typed into.
# Unauthenticated by design — the setup token IS the credential, it works once
# and expires in minutes. Deliberately no `agent:*` tag: the request body
# carries the password this whole feature exists to keep away from a model.
if _PORTAL_LOGIN_IN_CORE:
    api_router.include_router(
        public_portal_login.router, prefix="/public/portal-login", tags=["public"]
    )
# Webhook routes read the whole body into memory, so each router caps it
# (src/utils/webhook_body.py); inbound email carries the message itself.
_webhook_body = [Depends(webhook_body_limit("WEBHOOK_MAX_BODY_BYTES"))]
_email_webhook_body = [Depends(webhook_body_limit("WEBHOOK_EMAIL_MAX_BODY_BYTES"))]

api_router.include_router(
    webhooks.router,
    prefix="/webhooks",
    tags=["webhooks"],
    dependencies=_webhook_body,
)
# Motive webhooks — HMAC-SHA1, no agent tag (not an MCP tool).
api_router.include_router(
    webhook_motive.router,
    prefix="/webhooks/motive",
    tags=["webhooks"],
    dependencies=_webhook_body,
)
api_router.include_router(research.router, prefix="/research", tags=["research"])

# UnifiedChat — API routes (feature-gated by APP_UNIFIEDCHAT_ENABLED)
# Routes are always registered so tests that mount individual routers still
# work; the dependency returns 404 at request time when the flag is off.
_uc_gate = [Depends(require_unifiedchat_enabled)]

api_router.include_router(
    uc_conversations.router,
    prefix="/unifiedchat/conversations",
    tags=["unifiedchat-conversations"],
    dependencies=_uc_gate,
)
api_router.include_router(
    uc_contacts.router,
    prefix="/unifiedchat/contacts",
    tags=["unifiedchat-contacts"],
    dependencies=_uc_gate,
)
api_router.include_router(
    uc_inboxes.router,
    prefix="/unifiedchat/inboxes",
    tags=["unifiedchat-inboxes"],
    dependencies=_uc_gate,
)
# uc_sender_rules: which email senders a carrier files away without AI follow-up
# (ENG-945). Carrier-scoped path rather than under /inboxes/{inbox_id}: the
# rules apply to every inbox the carrier owns. Deliberately NO ``agent:*`` tag —
# see the module docstring.
api_router.include_router(
    uc_sender_rules.router,
    prefix="/carriers/{client_id}/unifiedchat/sender-rules",
    tags=["unifiedchat-sender-rules"],
    dependencies=_uc_gate,
)
api_router.include_router(
    uc_messages.router,
    prefix="/unifiedchat/conversations/{conversation_id}/messages",
    tags=["unifiedchat-messages"],
    dependencies=_uc_gate,
)
api_router.include_router(
    uc_attachments.router,
    prefix="/unifiedchat/attachments",
    tags=["unifiedchat-attachments"],
    dependencies=_uc_gate,
)

# UnifiedChat — WebSocket
api_router.include_router(
    uc_ws.router,
    prefix="/unifiedchat/ws",
    tags=["unifiedchat-ws"],
    dependencies=_uc_gate,
)

# UnifiedChat — Webhook routes
api_router.include_router(
    uc_webhook_telegram.router,
    prefix="/unifiedchat/webhooks/telegram",
    tags=["unifiedchat-webhooks"],
    dependencies=[*_uc_gate, *_webhook_body],
)
api_router.include_router(
    uc_webhook_agentmail.router,
    prefix="/unifiedchat/webhooks/agentmail",
    tags=["unifiedchat-webhooks"],
    dependencies=[*_uc_gate, *_email_webhook_body],
)
api_router.include_router(
    uc_webhook_resend.router,
    prefix="/unifiedchat/webhooks/resend",
    tags=["unifiedchat-webhooks"],
    dependencies=[*_uc_gate, *_email_webhook_body],
)
api_router.include_router(
    uc_webhook_sms.router,
    prefix="/unifiedchat/webhooks/sms",
    tags=["unifiedchat-webhooks"],
    dependencies=[*_uc_gate, *_webhook_body],
)
api_router.include_router(
    uc_webhook_calls.router,
    prefix="/unifiedchat/webhooks/calls",
    tags=["unifiedchat-webhooks"],
    dependencies=[*_uc_gate, *_webhook_body],
)
# RingCentral — single endpoint per inbox handles SMS, telephony, and
# recording events. Validation handshake is performed on the same path.
api_router.include_router(
    uc_webhook_ringcentral.router,
    prefix="/unifiedchat/webhooks/ringcentral",
    tags=["unifiedchat-webhooks"],
    dependencies=[*_uc_gate, *_webhook_body],
)

# UnifiedChat — Twilio Voice SDK browser access tokens (operator browsers
# registering as Twilio Devices for the unified voice channel).  Gated by
# the same flag as the rest of UnifiedChat since it depends on the
# unifiedchat inbox resolver and Twilio credentials under APP_UNIFIEDCHAT__*.
api_router.include_router(
    uc_twilio_voice.router,
    prefix="/unifiedchat/voice",
    tags=["unifiedchat-voice"],
    dependencies=_uc_gate,
)
# RingCentral Web Phone SDK browser credentials — analogous to
# ``uc_twilio_voice``. Returned credentials are scoped to inboxes whose
# phone provider is ``ringcentral``.
api_router.include_router(
    uc_ringcentral_voice.router,
    prefix="/unifiedchat/voice/ringcentral",
    tags=["unifiedchat-voice"],
    dependencies=_uc_gate,
)
