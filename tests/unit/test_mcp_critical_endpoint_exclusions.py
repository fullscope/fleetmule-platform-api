"""Regression tests for endpoints intentionally excluded from the MCP surface.

MCP exposure is gated by an ``agent:*`` prefix allowlist in ``TagFilter``:
a FastAPI route is callable as an MCP tool iff at least one of its tags
starts with ``agent:``. The endpoints below have been deliberately kept off
that surface because a prompt-injected agent call would produce irreversible
or high-blast-radius damage (credential exfiltration, ownership transfer,
role escalation, third-party integration takeover, tenant lifecycle mutation).

If a future change re-adds an ``agent:*`` tag to any of these routes, this
test fails immediately — that is the whole point. If an endpoint is
deliberately re-authorized for agents, delete its line here in the same
commit that adds the tag.
"""

from __future__ import annotations

import importlib.util

import pytest
from fastapi.routing import APIRoute

CRITICAL_OPERATION_IDS: frozenset[str] = frozenset(
    {
        # archive_driver_post — the POST twin of archive_driver (DELETE). It is
        # the same action under a second name, so an agent holding both has two
        # spellings of "archive" to choose between (CA-02).
        "archive_driver_post",
        # create_medstop_test_request — legacy alias of order_medstop_drug_test:
        # a second PAID order tool for one action (CA-01).
        "create_medstop_test_request",
        # presign_incident_attachment_upload — a browser-direct S3 upload form
        # for the web app. A model cannot POST to S3; it attaches a file with
        # upload_incident_attachment (CA-01).
        "presign_incident_attachment_upload",
        # credentials — reads leak MFA-bypassing secrets; writes plant them.
        "get_credential_totp",
        "get_credential",
        "create_credential",
        "update_credential",
        "delete_credential",
        # screening accounts — a carrier's own screening-vendor login
        # (StarPoint MVR). The write routes are excluded; the read
        # (get_screening_account) and the status card
        # (get_screening_account_status) are deliberately NOT here — neither
        # response carries a secret (``public_view()`` never returns
        # ``password``/``password_encrypted``), and the status card is the one
        # route in the router meant to carry ``agent:compliance``. See
        # ``src/api/v1/endpoints/screening_accounts.py``.
        "upsert_screening_account",
        "delete_screening_account",
        "test_screening_account_login",
        # carriers — tenant lifecycle, ownership + billing, membership grants.
        # Custom-role authoring (create_role / update_role / delete_role) is
        # deliberately NOT here — Molly is allowed to fully manage carrier
        # role definitions. Member-role grants + revokes are excluded because
        # invite/assign can escalate access to a bad actor and revoke can be
        # weaponized to lock legitimate admins out.
        "create_carrier",
        "delete_carrier",
        "archive_carrier",
        "transfer_carrier_ownership",
        "invite_member",
        "assign_member_role",
        "revoke_member_role",
        # client_users — second entry point for user invite + role grant.
        "invite_carrier_member",
        # invitations — resending re-grants under the caller's authority,
        # withdrawing locks a person out of an offer, and accepting joins a
        # carrier: each is the person's own decision (ENG-1024).
        "list_member_invites",
        "revoke_member_invite",
        "resend_member_invite",
        "accept_carrier_invite",
        # integrations — install/rotate/validate third-party API tokens.
        # validate is excluded because it decrypts + exercises the stored
        # token against the upstream provider (Samsara/Datatruck/etc.),
        # which is exactly the credential-exercise blast radius we're
        # keeping off the agent surface.
        "create_integration",
        "update_integration",
        "validate_integration",
        # telegram — mints the deep link that puts Molly into a new group.
        "create_telegram_group_connect_token",
        # daily brief — starts a recurring outbound message to the carrier's
        # people. Seeded paused precisely so a human decides; the agent acts
        # as the signed-in user, so the missing tag is the only thing that
        # can tell them apart. The tagged create/update/trigger routes refuse
        # this task type for the same reason — see test_daily_brief.py.
        "set_daily_brief_enablement",
        # compliance reminders — the same argument, and the same mechanism.
        # Switching one on starts a recurring outbound message on the
        # obligation's own schedule; the rows ship paused so a human decides,
        # and the tagged create/update/trigger routes refuse this task type
        # for the same reason — see test_compliance_reminders.py. Only the
        # write: reading which reminders are on is not a blast radius.
        "update_compliance_reminder",
        # agent policy — the controls over the agent itself. Molly acts as the
        # signed-in user, so the missing tag is the only thing separating her
        # from raising her own autonomy level, clearing her own cap, or
        # resuming herself after somebody pressed stop. ``get_agent_policy``
        # is deliberately *not* here: it is tagged so she can explain her
        # limits when asked.
        "update_agent_policy",
        "pause_agent_policy",
        "resume_agent_policy",
        # agent actions — deciding what Molly asked to do. She acts as the
        # signed-in user, so an approve she could call would make every
        # proposal an action she took on her own. The listing and the detail
        # are deliberately *not* here: they are tagged so she can say what is
        # waiting on a person.
        "approve_agent_action",
        "reject_agent_action",
        "undo_agent_action",
        "record_agent_action_feedback",
        # a person's own digest — reading it records the click-through it
        # exists to measure, so a tool call would count as somebody opening
        # theirs. The preferences beside it are tagged: saying when a digest
        # arrives is a setting, not a reading of one.
        "get_agent_digest",
        # portal login setup — the public, single-use page a state permit
        # portal password is typed into. The POST body *is* a password, which
        # is the one value Molly may arrange and must never see; the GET is
        # here beside it because a tag on either would put the pair on the
        # agent surface. Unauthenticated by design (the token is the
        # credential), so an agent tag would also hand her a route with no
        # carrier scope of its own.
        "get_portal_login_setup",
        "submit_portal_login_setup",
        # document export — one call builds a zip of every file the carrier
        # holds and the reads hand back a link to it. Nobody has decided to
        # give a model that, and the start holds the platform's single export
        # slot for up to half an hour.
        "start_document_export",
        "get_document_export",
        "get_latest_document_export",
        # record merge — archives a driver or candidate for good and moves
        # their whole history onto another record, on a judgement that the
        # two are one person. That is the carrier's call from the duplicate
        # banner; nothing about it is a step a model should take unasked.
        "merge_driver_records",
        "merge_candidate_records",
        # connectors directory — connect/disconnect and the route that serves
        # connector credentials. Molly must never manage or read them.
        "authorize_connector",
        "complete_connector",
        "put_api_key",
        "disconnect_connector",
        "get_connector_credentials",
        # CDL licence correction — rewrites the number fm-core's licence
        # check compares every paid MVR/PSP order against (ENG-952). That
        # check refuses a mismatch so a person decides which number is right;
        # a model could otherwise settle it by making the CDL agree with the
        # order, silently and for every order after. ``confirm_license_number``
        # is the agent's door: it waives one order, visibly, on that order.
        "correct_cdl_license_number",
        # Inspection link acknowledgement — takes an inspection out of the
        # "not yet linked" warning for good. Accepting that a compliance
        # warning no longer applies is a person's decision, not a tool call.
        "acknowledge_inspection_links",
        "clear_inspection_link_acknowledgements",
    }
)


#: Entries whose router is mounted only once the ``fleetmule-core`` pin carries
#: what it imports, each with the core module ``api.py`` waits for. Named rather
#: than inferred from "the route is missing", because *missing* is also what a
#: renamed or deleted endpoint looks like — and that is the case this test
#: exists to catch. An entry is skipped only while its module is absent, so it
#: asserts for real at the first pin that carries it; delete it with that bump.
_PIN_WINDOW_OPERATION_IDS: dict[str, str] = {
    "update_compliance_reminder": "fleetmule_core.services.compliance_reminder_catalog",
    "update_agent_policy": "fleetmule_core.services.agent_policy",
    "pause_agent_policy": "fleetmule_core.services.agent_policy",
    "resume_agent_policy": "fleetmule_core.services.agent_policy",
    "approve_agent_action": "fleetmule_core.services.agent_actions",
    "reject_agent_action": "fleetmule_core.services.agent_actions",
    "undo_agent_action": "fleetmule_core.services.agent_actions",
    "record_agent_action_feedback": "fleetmule_core.services.agent_actions",
    "get_agent_digest": "fleetmule_core.services.agent_digest",
    "get_portal_login_setup": "fleetmule_core.services.portal_login_service",
    "submit_portal_login_setup": "fleetmule_core.services.portal_login_service",
    "upsert_screening_account": "fleetmule_core.services.screening_account_service",
    "delete_screening_account": "fleetmule_core.services.screening_account_service",
    "test_screening_account_login": (
        "fleetmule_core.services.screening_account_service"
    ),
    "merge_driver_records": "fleetmule_core.services.driver_merge_service",
    "merge_candidate_records": "fleetmule_core.services.driver_merge_service",
    "authorize_connector": "fleetmule_core.connectors",
    "complete_connector": "fleetmule_core.connectors",
    "put_api_key": "fleetmule_core.connectors",
    "disconnect_connector": "fleetmule_core.connectors",
    "get_connector_credentials": "fleetmule_core.connectors",
}


def test_the_pin_window_list_is_a_subset_of_the_critical_ones() -> None:
    """A name that drifted out of ``CRITICAL_OPERATION_IDS`` would sit here
    exempting nothing, which is indistinguishable from being enforced."""
    assert _PIN_WINDOW_OPERATION_IDS.keys() <= CRITICAL_OPERATION_IDS


@pytest.fixture(scope="module")
def routes_by_operation_id() -> dict[str, APIRoute]:
    """Return a map of ``operation_id -> APIRoute`` for the whole app."""
    from src.main import app

    return {
        route.operation_id: route
        for route in app.routes
        if isinstance(route, APIRoute) and route.operation_id
    }


@pytest.mark.parametrize("operation_id", sorted(CRITICAL_OPERATION_IDS))
def test_critical_endpoint_has_no_agent_tag(
    operation_id: str,
    routes_by_operation_id: dict[str, APIRoute],
) -> None:
    """Every endpoint in ``CRITICAL_OPERATION_IDS`` must lack any ``agent:*`` tag.

    ``TagFilter(allow_tag_prefixes={"agent:"})`` in ``src/main.py`` exposes
    a route as an MCP tool iff at least one tag starts with ``agent:``.
    Excluded endpoints therefore hold the invariant: no such tag → not a tool.
    """
    route = routes_by_operation_id.get(operation_id)
    window_module = _PIN_WINDOW_OPERATION_IDS.get(operation_id)
    if (
        route is None
        and window_module is not None
        and importlib.util.find_spec(window_module) is None
    ):
        # Its router is behind a guard in ``api.py`` and this deploy's
        # ``fleetmule-core`` does not carry what it imports,
        # so the route is absent *on purpose* — the feature does not exist yet
        # at this pin. Skipping rather than passing: this entry has to start
        # asserting for real the moment the pin moves, and a silent pass would
        # leave it never doing so.
        pytest.skip(
            f"{operation_id!r}'s router is not mounted at this fleetmule-core "
            "pin; the exclusion is checked once the pin moves"
        )
    assert route is not None, (
        f"operation_id {operation_id!r} is no longer registered on the app — "
        "either the endpoint was renamed or removed. Update this test."
    )
    agent_tags = [t for t in (route.tags or []) if str(t).startswith("agent:")]
    assert not agent_tags, (
        f"operation_id {operation_id!r} carries agent:* tag(s) {agent_tags!r} — "
        "it will be exposed as an MCP tool. If this exposure is intentional, "
        "remove the entry from CRITICAL_OPERATION_IDS in the same commit."
    )
