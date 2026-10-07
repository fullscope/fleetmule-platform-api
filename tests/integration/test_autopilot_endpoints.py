"""Integration tests for the Molly Autopilot REST surface.

Base URL: ``/api/v1/carriers/{client_id}/autopilot``

Two things these are really checking:

1. The RBAC split holds — an operator with ``autopilot.view`` can watch and can
   record their own triage decisions, but only an admin can turn a pattern into
   a running rule or change the policy that decides when Molly acts.
2. The ladder is reachable end to end through HTTP: repeated manual actions
   produce a suggestion, accepting it produces a live rule, and undoing an
   autopilot action produces an override.
"""

from datetime import UTC, datetime

import pytest
from fleetmule_core.models.autopilot import (
    AutopilotActionEvent,
    AutopilotActionStatus,
    AutopilotActionType,
    AutopilotActor,
    AutopilotPatternRule,
    AutopilotRuleStatus,
    MessageCategory,
    MessageClassification,
)
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.notification import NotificationType, UserNotification
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import assign_carrier_role
from fleetmule_core.services.autopilot import config_service, pattern_service
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token, get_password_hash
from tests.conftest import give_carrier_access

pytestmark = pytest.mark.asyncio


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────


def _base(carrier_id: int) -> str:
    return f"/api/v1/carriers/{carrier_id}/autopilot"


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(name="Autopilot Test Carrier", usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _user(db: AsyncSession, email: str) -> User:
    user = User(
        email=email,
        first_name="Ops",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    return user


def _token(user: User) -> str:
    return create_access_token(token_version=0, subject=user.id)


async def _assignee(db: AsyncSession, carrier: Client) -> User:
    """A user who is actually on *carrier* — one per carrier, created on demand.

    A route destination is rejected unless it names a member, so the ladder
    cannot be driven through the API with an arbitrary integer any more. That is
    the point of the check: an ``assignee_id`` in a request body is otherwise
    free to name another carrier's user.
    """
    email = f"assignee-{carrier.id}@example.com"
    existing = (await db.exec(select(User).where(User.email == email))).first()
    if existing is not None:
        return existing
    user = await _user(db, email)
    await give_carrier_access(db, user, carrier)
    return user


async def _classification(
    db: AsyncSession,
    carrier: Client,
    *,
    category: MessageCategory = MessageCategory.dispatch,
    subtype: str = "rate-confirmation",
    confidence: float = 0.95,
) -> MessageClassification:
    """Create a classified message so a manual action has something to hang on."""
    inbox = UcInbox(carrier_id=carrier.id, name="dispatch@", channel_type="email")
    await inbox.save(db)
    contact = UcContact(carrier_id=carrier.id, name="Broker", email="b@example.com")
    await contact.save(db)
    conversation = UcConversation(
        carrier_id=carrier.id,
        inbox_id=inbox.id,
        contact_id=contact.id,
        display_id=1,
    )
    await conversation.save(db)
    message = UcMessage(
        carrier_id=carrier.id,
        conversation_id=conversation.id,
        inbox_id=inbox.id,
        message_type="incoming",
        channel_type="email",
        content="Rate confirmation attached.",
    )
    await message.save(db)
    row = MessageClassification(
        carrier_id=carrier.id,
        message_id=message.id,
        conversation_id=conversation.id,
        category=category,
        subtype=subtype,
        confidence=confidence,
        extracted_fields={"summary": "Rate confirmation"},
        model_version="test",
        above_confidence_floor=True,
    )
    await row.save(db)
    return row


async def _record_actions(
    client: AsyncClient, carrier: Client, db: AsyncSession, token: str, times: int
):
    """Drive the ladder through the public endpoint *times* times."""
    assignee = await _assignee(db, carrier)
    last = None
    for _ in range(times):
        classification = await _classification(db, carrier)
        response = await client.post(
            f"{_base(carrier.id)}/classifications/{classification.id}/actions",
            headers=_auth(token),
            json={"action_type": "route", "assignee_id": assignee.id},
        )
        assert response.status_code == 201, response.text
        last = response.json()
    return last


# ──────────────────────────────────────────────
# RBAC
# ──────────────────────────────────────────────


class TestAutopilotRbac:
    async def test_no_carrier_role_is_403(self, client: AsyncClient, db: AsyncSession):
        carrier = await _carrier(db, "7770001")
        outsider = await _user(db, "outsider@example.com")

        response = await client.get(
            f"{_base(carrier.id)}/rules", headers=_auth(_token(outsider))
        )
        assert response.status_code == 403

    async def test_driver_ops_can_read_but_not_promote(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
    ):
        carrier = await _carrier(db, "7770002")
        operator = await _user(db, "ops@example.com")
        await assign_carrier_role(
            db,
            user=operator,
            carrier_id=carrier.id,
            role_name="driver_ops",
            actor=super_admin_user,
        )
        token = _token(operator)

        # autopilot.view — the triage user can watch what Molly is doing.
        assert (
            await client.get(f"{_base(carrier.id)}/rules", headers=_auth(token))
        ).status_code == 200
        assert (
            await client.get(f"{_base(carrier.id)}/events", headers=_auth(token))
        ).status_code == 200
        assert (
            await client.get(f"{_base(carrier.id)}/config", headers=_auth(token))
        ).status_code == 200

        # autopilot.manage — deciding a rule becomes real is an admin's call.
        response = await client.patch(
            f"{_base(carrier.id)}/config",
            headers=_auth(token),
            json={"enabled": False},
        )
        assert response.status_code == 403

    async def test_operator_can_record_their_own_triage_action(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
    ):
        # Recording what a human already did is the ladder's whole input; gating
        # it behind autopilot.manage would mean only admins teach Molly.
        carrier = await _carrier(db, "7770003")
        operator = await _user(db, "ops2@example.com")
        await assign_carrier_role(
            db,
            user=operator,
            carrier_id=carrier.id,
            role_name="driver_ops",
            actor=super_admin_user,
        )
        classification = await _classification(db, carrier)

        assignee = await _assignee(db, carrier)
        response = await client.post(
            f"{_base(carrier.id)}/classifications/{classification.id}/actions",
            headers=_auth(_token(operator)),
            json={"action_type": "route", "assignee_id": assignee.id},
        )
        assert response.status_code == 201, response.text

    async def test_another_carriers_classification_is_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _carrier(db, "7770004")
        theirs = await _carrier(db, "7770005")
        await give_carrier_access(db, admin_user, mine)
        foreign = await _classification(db, theirs)

        response = await client.post(
            f"{_base(mine.id)}/classifications/{foreign.id}/actions",
            headers=_auth(admin_token),
            json={"action_type": "route"},
        )
        assert response.status_code == 404

    async def test_a_viewer_cannot_record_a_triage_action(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
    ):
        # Recording an action pushes the promotion ladder and writes a payload
        # into the activity log. autopilot.view ends in ".view", so it is granted
        # to viewer automatically — gating this on it would make a read-only role
        # a writer. autopilot.triage is the write key that fixes that.
        carrier = await _carrier(db, "7770006")
        viewer = await _user(db, "viewer@example.com")
        await assign_carrier_role(
            db,
            user=viewer,
            carrier_id=carrier.id,
            role_name="viewer",
            actor=super_admin_user,
        )
        classification = await _classification(db, carrier)
        token = _token(viewer)

        # Reading is still fine — that is what viewer is for.
        assert (
            await client.get(f"{_base(carrier.id)}/rules", headers=_auth(token))
        ).status_code == 200

        response = await client.post(
            f"{_base(carrier.id)}/classifications/{classification.id}/actions",
            headers=_auth(token),
            json={"action_type": "route"},
        )
        assert response.status_code == 403

    async def test_a_viewer_cannot_burn_the_prompt_budget(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        super_admin_user: User,
    ):
        """Marking a suggestion "shown" spends something that cannot be refunded.

        Every pattern gets ``_MAX_PROMPTS`` asks in its life, and once they are
        gone the carrier is never offered that rule again — only a manual accept
        will promote it. ``autopilot.view`` ends in ``.view``, so
        ``_READ_ONLY_KEYS`` hands it to every viewer automatically; on that key
        a read-only account could quietly exhaust the offers on every suggestion
        the carrier will ever have. The route is gated on ``autopilot.triage``.
        """
        from fleetmule_core.models.autopilot import AutopilotPatternRule

        carrier = await _carrier(db, "7770007")
        await give_carrier_access(db, admin_user, carrier)
        body = await _record_actions(client, carrier, db, admin_token, 5)
        rule_id = body["id"]

        viewer = await _user(db, "viewer-prompt@example.com")
        await assign_carrier_role(
            db,
            user=viewer,
            carrier_id=carrier.id,
            role_name="viewer",
            actor=super_admin_user,
        )
        token = _token(viewer)

        # Seeing the suggestion is fine — that is what viewer is for.
        listed = await client.get(
            f"{_base(carrier.id)}/rules/suggestions", headers=_auth(token)
        )
        assert listed.status_code == 200

        response = await client.post(
            f"{_base(carrier.id)}/rules/suggestions/prompted",
            headers=_auth(token),
            json={"rule_ids": [rule_id]},
        )
        assert response.status_code == 403

        rule = await AutopilotPatternRule.find(db, rule_id)
        await db.refresh(rule)
        assert rule.prompt_count == 0
        assert rule.last_prompted_at is None

    async def test_a_triage_role_can_mark_a_suggestion_prompted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        super_admin_user: User,
    ):
        # The other side of the gate: the roles that actually triage the inbox
        # are the ones whose seeing the card is the thing being recorded, and
        # they hold autopilot.triage without autopilot.manage.
        carrier = await _carrier(db, "7770008")
        await give_carrier_access(db, admin_user, carrier)
        body = await _record_actions(client, carrier, db, admin_token, 5)

        operator = await _user(db, "ops-prompt@example.com")
        await assign_carrier_role(
            db,
            user=operator,
            carrier_id=carrier.id,
            role_name="driver_ops",
            actor=super_admin_user,
        )

        response = await client.post(
            f"{_base(carrier.id)}/rules/suggestions/prompted",
            headers=_auth(_token(operator)),
            json={"rule_ids": [body["id"]]},
        )
        assert response.status_code == 200, response.text
        assert response.json()["marked"] == 1

    async def test_an_assignee_from_another_carrier_is_rejected(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        # ClientDep passes — the carrier in the path is the caller's own. The
        # leak is the id in the body, which would be learned into a pattern key
        # and later assign this carrier's conversations to an outsider.
        mine = await _carrier(db, "7770007")
        theirs = await _carrier(db, "7770008")
        await give_carrier_access(db, admin_user, mine)
        outsider = await _assignee(db, theirs)
        classification = await _classification(db, mine)

        response = await client.post(
            f"{_base(mine.id)}/classifications/{classification.id}/actions",
            headers=_auth(admin_token),
            json={"action_type": "route", "assignee_id": outsider.id},
        )
        assert response.status_code == 400
        assert "not a member" in response.json()["detail"]


# ──────────────────────────────────────────────
# The ladder over HTTP
# ──────────────────────────────────────────────


class TestLadderThroughTheApi:
    async def test_five_manual_actions_produce_a_suggestion(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770010")
        await give_carrier_access(db, admin_user, carrier)

        body = await _record_actions(client, carrier, db, admin_token, 5)
        assert body["status"] == "suggested"
        assert body["occurrence_count"] == 5
        assert body["tier"] == "a"
        # The prompt copy is server-rendered so its number can never disagree
        # with the number the ladder actually counted.
        assert "5" in body["prompt_text"]

        response = await client.get(
            f"{_base(carrier.id)}/rules/suggestions", headers=_auth(admin_token)
        )
        assert response.status_code == 200
        assert len(response.json()) == 1

    async def test_listing_suggestions_does_not_burn_the_prompt(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """GET is a read; the prompt clock starts when the card is shown.

        The tab badge polls this listing and the compliance sub-agent can call
        it as a tool. Neither is a human looking at the offer, so neither may
        advance the re-prompt cadence.
        """
        from fleetmule_core.models.autopilot import AutopilotPatternRule

        carrier = await _carrier(db, "7770013")
        await give_carrier_access(db, admin_user, carrier)
        body = await _record_actions(client, carrier, db, admin_token, 5)
        rule_id = body["id"]

        for _ in range(3):
            listed = await client.get(
                f"{_base(carrier.id)}/rules/suggestions", headers=_auth(admin_token)
            )
            assert listed.status_code == 200

        rule = await AutopilotPatternRule.find(db, rule_id)
        await db.refresh(rule)
        assert rule.last_prompted_at is None

        # Rendering the card is what counts.
        marked = await client.post(
            f"{_base(carrier.id)}/rules/suggestions/prompted",
            headers=_auth(admin_token),
            json={"rule_ids": [rule_id]},
        )
        assert marked.status_code == 200
        assert marked.json()["marked"] == 1

        await db.refresh(rule)
        assert rule.last_prompted_at is not None

    async def test_marking_prompted_ignores_another_carriers_rule(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _carrier(db, "7770014")
        theirs = await _carrier(db, "7770015")
        await give_carrier_access(db, admin_user, mine)
        await give_carrier_access(db, admin_user, theirs)
        foreign = await _record_actions(client, theirs, db, admin_token, 5)

        response = await client.post(
            f"{_base(mine.id)}/rules/suggestions/prompted",
            headers=_auth(admin_token),
            json={"rule_ids": [foreign["id"]]},
        )
        assert response.status_code == 200
        assert response.json()["marked"] == 0

    async def test_accepting_a_suggestion_activates_with_a_grace_window(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770011")
        await give_carrier_access(db, admin_user, carrier)
        body = await _record_actions(client, carrier, db, admin_token, 5)

        response = await client.post(
            f"{_base(carrier.id)}/rules/{body['id']}/accept",
            headers=_auth(admin_token),
        )
        assert response.status_code == 200
        rule = response.json()
        assert rule["status"] == "active"
        assert rule["in_grace"] is True
        assert rule["grace_until"] is not None
        assert rule["automation_rule_id"] is not None

    async def test_declining_then_reverting_are_reflected(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770012")
        await give_carrier_access(db, admin_user, carrier)
        body = await _record_actions(client, carrier, db, admin_token, 5)
        rule_id = body["id"]

        declined = await client.post(
            f"{_base(carrier.id)}/rules/{rule_id}/decline", headers=_auth(admin_token)
        )
        assert declined.json()["status"] == "declined"

        accepted = await client.post(
            f"{_base(carrier.id)}/rules/{rule_id}/accept", headers=_auth(admin_token)
        )
        assert accepted.json()["status"] == "active"

        reverted = await client.post(
            f"{_base(carrier.id)}/rules/{rule_id}/revert", headers=_auth(admin_token)
        )
        assert reverted.status_code == 200
        assert reverted.json()["status"] == "declined"
        # The history survives the revert — the carrier said "not this rule",
        # not "forget what you saw".
        assert reverted.json()["occurrence_count"] == 5

    async def test_reverting_a_non_active_rule_conflicts(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770013")
        await give_carrier_access(db, admin_user, carrier)
        body = await _record_actions(client, carrier, db, admin_token, 5)

        response = await client.post(
            f"{_base(carrier.id)}/rules/{body['id']}/revert",
            headers=_auth(admin_token),
        )
        assert response.status_code == 409

    async def test_resuming_a_rule_that_is_not_paused_conflicts(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """resume_rule activates and materializes unconditionally, so without a
        guard this promotes a suggested rule past the ladder in one call."""
        carrier = await _carrier(db, "7770019")
        await give_carrier_access(db, admin_user, carrier)
        body = await _record_actions(client, carrier, db, admin_token, 5)
        assert body["status"] == "suggested"

        response = await client.post(
            f"{_base(carrier.id)}/rules/{body['id']}/resume",
            headers=_auth(admin_token),
        )
        assert response.status_code == 409

    async def test_resuming_a_declined_rule_conflicts(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The carrier said no. Resume must not be the way back to active."""
        carrier = await _carrier(db, "7770020")
        await give_carrier_access(db, admin_user, carrier)
        body = await _record_actions(client, carrier, db, admin_token, 5)
        rule_id = body["id"]
        declined = await client.post(
            f"{_base(carrier.id)}/rules/{rule_id}/decline", headers=_auth(admin_token)
        )
        # Without this the case is untested: a decline that silently failed
        # leaves the rule `suggested`, which also 409s, and the assertion below
        # would pass having proved nothing about a declined rule.
        assert declined.json()["status"] == "declined"

        response = await client.post(
            f"{_base(carrier.id)}/rules/{rule_id}/resume", headers=_auth(admin_token)
        )
        assert response.status_code == 409

    async def test_a_declined_rule_cannot_be_laundered_back_to_active(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """pause then resume must not be a two-call route around the ladder.

        resume_rule promotes whatever it is given, so a decline that could be
        paused would reach active without ever earning it. The ladder refuses
        that on purpose — a declined pattern's ceiling is another prompt.
        """
        carrier = await _carrier(db, "7770021")
        await give_carrier_access(db, admin_user, carrier)
        body = await _record_actions(client, carrier, db, admin_token, 5)
        rule_id = body["id"]
        declined = await client.post(
            f"{_base(carrier.id)}/rules/{rule_id}/decline", headers=_auth(admin_token)
        )
        assert declined.json()["status"] == "declined"

        paused = await client.post(
            f"{_base(carrier.id)}/rules/{rule_id}/pause",
            headers=_auth(admin_token),
            json={"reason": "trying to launder it"},
        )
        assert paused.status_code == 409

        # And the rule is still declined, not sitting in some half state.
        rules = await client.get(
            f"{_base(carrier.id)}/rules?status=declined", headers=_auth(admin_token)
        )
        assert rule_id in [r["id"] for r in rules.json()["items"]]

    async def test_pausing_a_rule_that_is_not_active_conflicts(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770022")
        await give_carrier_access(db, admin_user, carrier)
        body = await _record_actions(client, carrier, db, admin_token, 5)
        assert body["status"] == "suggested"

        response = await client.post(
            f"{_base(carrier.id)}/rules/{body['id']}/pause",
            headers=_auth(admin_token),
            json={"reason": "not running yet"},
        )
        assert response.status_code == 409

    async def test_pause_and_resume(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770014")
        await give_carrier_access(db, admin_user, carrier)
        body = await _record_actions(client, carrier, db, admin_token, 5)
        rule_id = body["id"]
        await client.post(
            f"{_base(carrier.id)}/rules/{rule_id}/accept", headers=_auth(admin_token)
        )

        paused = await client.post(
            f"{_base(carrier.id)}/rules/{rule_id}/pause",
            headers=_auth(admin_token),
            json={"reason": "Dispatch lead changed."},
        )
        assert paused.json()["status"] == "paused"
        assert paused.json()["status_reason"] == "Dispatch lead changed."

        resumed = await client.post(
            f"{_base(carrier.id)}/rules/{rule_id}/resume", headers=_auth(admin_token)
        )
        assert resumed.json()["status"] == "active"
        # A resumed rule is watched again — exactly the case that deserves it.
        assert resumed.json()["in_grace"] is True

    async def test_rules_can_be_filtered_by_status(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770015")
        await give_carrier_access(db, admin_user, carrier)
        await _record_actions(client, carrier, db, admin_token, 5)

        suggested = await client.get(
            f"{_base(carrier.id)}/rules?status=suggested", headers=_auth(admin_token)
        )
        assert len(suggested.json()["items"]) == 1
        learning = await client.get(
            f"{_base(carrier.id)}/rules?status=learning", headers=_auth(admin_token)
        )
        assert learning.json()["items"] == []

    async def test_invalid_status_filter_is_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770016")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"{_base(carrier.id)}/rules?status=banana", headers=_auth(admin_token)
        )
        assert response.status_code == 422


# ──────────────────────────────────────────────
# Pagination
# ──────────────────────────────────────────────


class TestAutopilotPagination:
    """Both listings page on ``limit``/``offset`` with a ``limit + 1`` probe.

    The probe row is the thing worth asserting: over-fetching to compute
    ``has_more`` must not leak the extra row into ``items``, or every page
    boundary would serve one row twice.
    """

    async def test_rules_paginate_without_overlap(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770018")
        await give_carrier_access(db, admin_user, carrier)
        # Three distinct subtypes → three distinct patterns (one action each is
        # enough; the ladder stage does not matter for paging).
        assignee = await _assignee(db, carrier)
        for subtype in ("rate-confirmation", "load-tender", "check-call"):
            classification = await _classification(db, carrier, subtype=subtype)
            created = await client.post(
                f"{_base(carrier.id)}/classifications/{classification.id}/actions",
                headers=_auth(admin_token),
                json={"action_type": "route", "assignee_id": assignee.id},
            )
            assert created.status_code == 201, created.text

        head = (
            await client.get(
                f"{_base(carrier.id)}/rules?limit=2", headers=_auth(admin_token)
            )
        ).json()
        assert head["limit"] == 2
        assert head["offset"] == 0
        assert head["has_more"] is True
        assert len(head["items"]) == 2

        tail = (
            await client.get(
                f"{_base(carrier.id)}/rules?limit=2&offset=2",
                headers=_auth(admin_token),
            )
        ).json()
        assert tail["offset"] == 2
        assert tail["has_more"] is False
        assert len(tail["items"]) == 1
        assert not {r["id"] for r in head["items"]} & {r["id"] for r in tail["items"]}

    async def test_events_paginate_without_overlap(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770019")
        await give_carrier_access(db, admin_user, carrier)
        await _record_actions(client, carrier, db, admin_token, 3)

        head = (
            await client.get(
                f"{_base(carrier.id)}/events?limit=2", headers=_auth(admin_token)
            )
        ).json()
        assert head["has_more"] is True
        assert len(head["items"]) == 2

        tail = (
            await client.get(
                f"{_base(carrier.id)}/events?limit=2&offset=2",
                headers=_auth(admin_token),
            )
        ).json()
        assert tail["has_more"] is False
        assert len(tail["items"]) == 1
        assert not {e["id"] for e in head["items"]} & {e["id"] for e in tail["items"]}

    async def test_filters_survive_paging(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A filtered page must not be padded out with rows the filter excludes."""
        carrier = await _carrier(db, "7770025")
        await give_carrier_access(db, admin_user, carrier)
        await _record_actions(client, carrier, db, admin_token, 2)

        page = (
            await client.get(
                f"{_base(carrier.id)}/events?performed_by=molly&limit=1",
                headers=_auth(admin_token),
            )
        ).json()
        assert page["items"] == []
        assert page["has_more"] is False

    async def test_invalid_action_type_is_rejected(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770017")
        await give_carrier_access(db, admin_user, carrier)
        classification = await _classification(db, carrier)

        response = await client.post(
            f"{_base(carrier.id)}/classifications/{classification.id}/actions",
            headers=_auth(admin_token),
            json={"action_type": "teleport"},
        )
        assert response.status_code == 422


# ──────────────────────────────────────────────
# Activity log & undo
# ──────────────────────────────────────────────


class TestActivityLogAndUndo:
    async def test_events_are_listed_and_filterable(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770020")
        await give_carrier_access(db, admin_user, carrier)
        await _record_actions(client, carrier, db, admin_token, 3)

        response = await client.get(
            f"{_base(carrier.id)}/events", headers=_auth(admin_token)
        )
        assert response.status_code == 200
        events = response.json()["items"]
        assert len(events) == 3
        assert {e["performed_by"] for e in events} == {"human"}
        assert {e["action_type"] for e in events} == {"route"}

        molly_only = await client.get(
            f"{_base(carrier.id)}/events?performed_by=molly",
            headers=_auth(admin_token),
        )
        assert molly_only.json()["items"] == []

    async def test_the_log_says_which_rows_an_undo_would_act_on(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """``undoable`` is the undo service's own rule, served beside the row so
        the client draws the button from it rather than from a copy of the
        status set. Both sides: an action that ran, and the two an undo refuses
        — a shadow entry that never ran, and one already undone."""
        carrier = await _carrier(db, "7770091")
        await give_carrier_access(db, admin_user, carrier)
        classification = await _classification(db, carrier)

        ids: dict[str, int] = {}
        for name, status_ in (
            ("ran", AutopilotActionStatus.executed),
            ("never_ran", AutopilotActionStatus.suggested),
            ("undone", AutopilotActionStatus.undone),
        ):
            event = AutopilotActionEvent(
                carrier_id=carrier.id,
                pattern_key="dispatch:rate-confirmation:route:none",
                category=MessageCategory.dispatch,
                subtype="rate-confirmation",
                action_type=AutopilotActionType.route,
                destination="none",
                performed_by=AutopilotActor.molly,
                status=status_,
                conversation_id=classification.conversation_id,
                undone_at=datetime.now(UTC) if name == "undone" else None,
            )
            await event.save(db)
            ids[name] = event.id

        response = await client.get(
            f"{_base(carrier.id)}/events", headers=_auth(admin_token)
        )

        assert response.status_code == 200
        undoable = {e["id"]: e["undoable"] for e in response.json()["items"]}
        assert undoable == {
            ids["ran"]: True,
            ids["never_ran"]: False,
            ids["undone"]: False,
        }

    async def test_undoing_a_routing_action_restores_the_assignment(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770021")
        await give_carrier_access(db, admin_user, carrier)
        classification = await _classification(db, carrier)
        conversation = await UcConversation.find(db, classification.conversation_id)
        conversation.assignee_id = admin_user.id
        await conversation.save(db)

        # Simulate Molly having routed it away from the original assignee.
        event = AutopilotActionEvent(
            carrier_id=carrier.id,
            pattern_key="dispatch:rate-confirmation:route:user:7",
            category=MessageCategory.dispatch,
            subtype="rate-confirmation",
            action_type=AutopilotActionType.route,
            destination="user:7",
            performed_by=AutopilotActor.molly,
            status=AutopilotActionStatus.executed,
            conversation_id=conversation.id,
            classification_id=classification.id,
            ran_from_rule=True,
            result={
                "conversation_id": conversation.id,
                "assignee_id": 7,
                "previous_assignee_id": admin_user.id,
            },
        )
        await event.save(db)
        conversation.assignee_id = 7
        await conversation.save(db)

        response = await client.post(
            f"{_base(carrier.id)}/events/{event.id}/undo", headers=_auth(admin_token)
        )
        assert response.status_code == 200
        assert response.json()["reversed"] is True

        await db.refresh(conversation)
        assert conversation.assignee_id == admin_user.id
        await db.refresh(event)
        assert event.is_override is True
        assert event.status is AutopilotActionStatus.undone

    async def test_undoing_an_escalation_reports_it_honestly(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        # A notification that already reached somebody's phone cannot be
        # recalled, and the API must say so rather than claim success.
        carrier = await _carrier(db, "7770022")
        await give_carrier_access(db, admin_user, carrier)
        event = AutopilotActionEvent(
            carrier_id=carrier.id,
            pattern_key="claims:new-claim-notice:escalate:none",
            category=MessageCategory.claims,
            subtype="new-claim-notice",
            action_type=AutopilotActionType.escalate,
            destination="none",
            performed_by=AutopilotActor.molly,
            status=AutopilotActionStatus.executed,
            result={"hours_left": 4},
        )
        await event.save(db)

        response = await client.post(
            f"{_base(carrier.id)}/events/{event.id}/undo", headers=_auth(admin_token)
        )
        assert response.status_code == 200
        body = response.json()
        assert body["reversed"] is False
        assert body["reason"] == "escalation_already_delivered"
        # The override is still recorded — it is signal about the rule either way.
        await db.refresh(event)
        assert event.is_override is True

    async def test_repeat_overrides_pause_an_unpromoted_claim_pattern(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The drift valve reaching the claim spine, end to end through HTTP.

        Claim actions run off the bootstrap list, so their events carry
        ``ran_from_rule=False`` and their rule never leaves ``learning``. The
        ladder pauses those rather than demoting them — ``suggested`` is not a
        status that would stop something running off the bootstrap list — and
        ``notify_rule_transition`` has to recognise that landing as the same
        event a promoted rule's demotion is.
        """
        carrier = await _carrier(db, "7770026")
        await give_carrier_access(db, admin_user, carrier)
        policy = await config_service.resolve(db, carrier.id)

        events = []
        for _ in range(2):
            classification = await _classification(
                db,
                carrier,
                category=MessageCategory.claims,
                subtype="new-claim-notice",
            )
            event, rule, _t = await pattern_service.record_action(
                db,
                carrier_id=carrier.id,
                category=MessageCategory.claims,
                subtype="new-claim-notice",
                action_type=AutopilotActionType.escalate,
                destination="none",
                performed_by=AutopilotActor.molly,
                policy=policy,
                classification_id=classification.id,
                conversation_id=classification.conversation_id,
                result={"hours_left": 4},
            )
            events.append(event)
        await db.commit()
        assert rule.status is AutopilotRuleStatus.learning
        # Molly's own bootstrap runs are recorded but are not evidence, so the
        # occurrence count stays at zero while the run count is honest.
        assert rule.occurrence_count == 0
        assert rule.execution_count == 2

        first = await client.post(
            f"{_base(carrier.id)}/events/{events[0].id}/undo",
            headers=_auth(admin_token),
        )
        assert first.status_code == 200
        assert first.json()["demoted"] is False

        second = await client.post(
            f"{_base(carrier.id)}/events/{events[1].id}/undo",
            headers=_auth(admin_token),
        )
        assert second.status_code == 200
        assert second.json()["demoted"] is True

        await db.refresh(rule)
        assert rule.status is AutopilotRuleStatus.paused
        assert "Overridden" in rule.status_reason

        # And the carrier was told, which is the whole point of stopping.
        notifications = (
            await db.exec(
                select(UserNotification).where(
                    UserNotification.client_id == carrier.id,
                    UserNotification.type == NotificationType.autopilot_rule_demoted,
                )
            )
        ).all()
        assert notifications, "a paused claim pattern must notify the carrier"

    async def test_undo_requires_manage(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
    ):
        carrier = await _carrier(db, "7770023")
        operator = await _user(db, "ops3@example.com")
        await assign_carrier_role(
            db,
            user=operator,
            carrier_id=carrier.id,
            role_name="driver_ops",
            actor=super_admin_user,
        )
        event = AutopilotActionEvent(
            carrier_id=carrier.id,
            pattern_key="claims:new-claim-notice:escalate:none",
            category=MessageCategory.claims,
            subtype="new-claim-notice",
            action_type=AutopilotActionType.escalate,
            destination="none",
            performed_by=AutopilotActor.molly,
            status=AutopilotActionStatus.executed,
        )
        await event.save(db)

        response = await client.post(
            f"{_base(carrier.id)}/events/{event.id}/undo",
            headers=_auth(_token(operator)),
        )
        assert response.status_code == 403

    async def test_undoing_an_unknown_event_is_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770024")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base(carrier.id)}/events/999999/undo", headers=_auth(admin_token)
        )
        assert response.status_code == 404

    async def test_undo_cannot_delete_another_carriers_claim_events(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The payload names the ids; the carrier decides which ones exist.

        ``result`` is caller-controlled on any human-recorded action, so an
        append_claim_event undo that trusted the ids in it would delete another
        carrier's claim timeline. Ownership is resolved through the claim's
        incident, and events outside this carrier are simply not selected.
        """
        from fleetmule_core.models.incident import (
            ClaimEvent,
            ClaimEventType,
            Incident,
            IncidentClaim,
            IncidentStatus,
        )

        mine = await _carrier(db, "7770025")
        theirs = await _carrier(db, "7770026")
        await give_carrier_access(db, admin_user, mine)

        # A claim timeline entry belonging to somebody else entirely.
        foreign_incident = Incident(
            client_id=theirs.id,
            incident_number="INC-FOREIGN-1",
            incident_datetime=datetime.now(UTC),
            description="Not ours.",
            status=IncidentStatus.open,
        )
        await foreign_incident.save(db)
        foreign_claim = IncidentClaim(incident_id=foreign_incident.id)
        await foreign_claim.save(db)
        foreign_event = ClaimEvent(
            claim_id=foreign_claim.id,
            event_type=ClaimEventType.internal_note,
            body="Their adjuster called.",
            actor_id=None,  # AI-written, so the actor guard alone would not stop it
        )
        await foreign_event.save(db)

        # An action on OUR carrier whose payload points at THEIR event.
        event = AutopilotActionEvent(
            carrier_id=mine.id,
            pattern_key="claims:claim-status-update:append_claim_event:none",
            category=MessageCategory.claims,
            subtype="claim-status-update",
            action_type=AutopilotActionType.append_claim_event,
            destination="none",
            performed_by=AutopilotActor.molly,
            status=AutopilotActionStatus.executed,
            result={"claim_event_ids": [foreign_event.id]},
        )
        await event.save(db)

        response = await client.post(
            f"{_base(mine.id)}/events/{event.id}/undo", headers=_auth(admin_token)
        )
        assert response.status_code == 200
        assert response.json()["reversed"] is False
        assert response.json()["reason"] == "no_events_to_remove"

        # Still there.
        assert await ClaimEvent.find(db, foreign_event.id) is not None

    async def test_undo_refuses_an_action_that_was_never_taken(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A shadow-mode entry records what Molly *would* have done.

        Every other undo path records an override on the way through, and two
        overrides in five runs pause the rule — so letting this one through
        would demote a rule over an action nobody took. Refused before it gets
        there, and the event is left exactly as it was.
        """
        carrier = await _carrier(db, "7770037")
        await give_carrier_access(db, admin_user, carrier)
        classification = await _classification(db, carrier)

        event = AutopilotActionEvent(
            carrier_id=carrier.id,
            pattern_key="dispatch:rate-confirmation:route:none",
            category=MessageCategory.dispatch,
            subtype="rate-confirmation",
            action_type=AutopilotActionType.route,
            destination="none",
            performed_by=AutopilotActor.molly,
            status=AutopilotActionStatus.suggested,
            conversation_id=classification.conversation_id,
            ran_from_rule=False,
            result={"shadow": True, "intended_reason": "rule_active"},
            summary="Shadow mode: would have run route (rule_active).",
        )
        await event.save(db)

        response = await client.post(
            f"{_base(carrier.id)}/events/{event.id}/undo", headers=_auth(admin_token)
        )

        assert response.status_code == 200
        body = response.json()
        assert body["reversed"] is False
        assert body["reason"] == "nothing_was_done"
        assert body["demoted"] is False

        # ``record_override`` flips the event to ``undone`` and stamps
        # ``undone_at``; both being untouched is what says it never ran.
        await db.refresh(event)
        assert event.status is AutopilotActionStatus.suggested
        assert event.undone_at is None

    async def test_undo_refuses_to_reverse_a_human_recorded_action(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        # A human event's ``result`` came off the wire, and there is no autopilot
        # side effect behind it. The override is still recorded — retracting the
        # decision is signal about the pattern — but nothing is deleted.
        carrier = await _carrier(db, "7770027")
        await give_carrier_access(db, admin_user, carrier)
        classification = await _classification(db, carrier)
        conversation = await UcConversation.find(db, classification.conversation_id)
        conversation.assignee_id = admin_user.id
        await conversation.save(db)

        event = AutopilotActionEvent(
            carrier_id=carrier.id,
            pattern_key="dispatch:rate-confirmation:route:none",
            category=MessageCategory.dispatch,
            subtype="rate-confirmation",
            action_type=AutopilotActionType.route,
            destination="none",
            performed_by=AutopilotActor.human,
            status=AutopilotActionStatus.executed,
            conversation_id=conversation.id,
            result={
                "conversation_id": conversation.id,
                "previous_assignee_id": 999999,
            },
        )
        await event.save(db)

        response = await client.post(
            f"{_base(carrier.id)}/events/{event.id}/undo", headers=_auth(admin_token)
        )
        assert response.status_code == 200
        body = response.json()
        assert body["reversed"] is False
        assert body["reason"] == "not_an_autopilot_action"

        # The assignment was NOT rewritten from the request-supplied payload.
        await db.refresh(conversation)
        assert conversation.assignee_id == admin_user.id
        await db.refresh(event)
        assert event.is_override is True


# ──────────────────────────────────────────────
# Triage queue
# ──────────────────────────────────────────────


class TestClassificationsEndpoint:
    async def test_lists_and_filters_the_triage_queue(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770030")
        await give_carrier_access(db, admin_user, carrier)
        await _classification(db, carrier)
        low = await _classification(db, carrier, confidence=0.3)
        low.above_confidence_floor = False
        await low.save(db)

        listing = await client.get(
            f"{_base(carrier.id)}/classifications", headers=_auth(admin_token)
        )
        assert listing.status_code == 200
        assert len(listing.json()) == 2

        queue = await client.get(
            f"{_base(carrier.id)}/classifications?needs_triage=true",
            headers=_auth(admin_token),
        )
        # The manual queue is exactly what Molly could not act on.
        assert [c["id"] for c in queue.json()] == [low.id]

    async def test_classifications_do_not_leak_across_carriers(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _carrier(db, "7770031")
        theirs = await _carrier(db, "7770032")
        await give_carrier_access(db, admin_user, mine)
        await _classification(db, theirs)

        response = await client.get(
            f"{_base(mine.id)}/classifications", headers=_auth(admin_token)
        )
        assert response.json() == []


# ──────────────────────────────────────────────
# Policy
# ──────────────────────────────────────────────


class TestConfigEndpoint:
    async def test_defaults_are_served_before_anything_is_saved(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770040")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"{_base(carrier.id)}/config", headers=_auth(admin_token)
        )
        assert response.status_code == 200
        body = response.json()
        assert body["is_configured"] is False
        # Thresholds are ready to go; the switches are not. A carrier that has
        # never opened this page is learning, not acting.
        assert body["enabled"] is False
        assert body["claim_autopilot_enabled"] is False
        assert body["suggest_threshold"] == 5
        assert body["autopilot_threshold"] == 10
        assert body["confidence_floor"] == 0.85
        assert body["claim_deadline_buffer_days"] == 3

    async def test_update_persists_and_marks_configured(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770041")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.patch(
            f"{_base(carrier.id)}/config",
            headers=_auth(admin_token),
            json={
                "suggest_threshold": 3,
                "autopilot_threshold": 8,
                "claim_deadline_buffer_days": 5,
                "claim_autopilot_enabled": False,
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["is_configured"] is True
        assert body["suggest_threshold"] == 3
        assert body["autopilot_threshold"] == 8
        assert body["claim_deadline_buffer_days"] == 5
        assert body["claim_autopilot_enabled"] is False

    async def test_escalation_roles_round_trip(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The one config field whose audience is a list, not a number.

        ``config_service.upsert`` accepts it, so if it were missing from
        ``AutopilotConfigUpdate`` the whole per-category escalation audience
        would be settable only from a Python shell. Empty stays empty and falls
        back to the notification catalog's ``relevant_roles``.
        """
        carrier = await _carrier(db, "7770043")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.patch(
            f"{_base(carrier.id)}/config",
            headers=_auth(admin_token),
            json={"escalation_roles": {"claims": ["carrier_owner", "driver_ops"]}},
        )
        assert response.status_code == 200, response.text
        assert response.json()["escalation_roles"] == {
            "claims": ["carrier_owner", "driver_ops"]
        }

        read_back = await client.get(
            f"{_base(carrier.id)}/config", headers=_auth(admin_token)
        )
        assert read_back.json()["escalation_roles"] == {
            "claims": ["carrier_owner", "driver_ops"]
        }

    async def test_out_of_range_values_are_rejected(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770042")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.patch(
            f"{_base(carrier.id)}/config",
            headers=_auth(admin_token),
            json={"confidence_floor": 0.1},
        )
        assert response.status_code == 422

    async def test_a_lowered_threshold_changes_when_a_suggestion_appears(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770043")
        await give_carrier_access(db, admin_user, carrier)
        await client.patch(
            f"{_base(carrier.id)}/config",
            headers=_auth(admin_token),
            json={"suggest_threshold": 2, "autopilot_threshold": 4},
        )

        body = await _record_actions(client, carrier, db, admin_token, 2)
        assert body["status"] == "suggested"

        body = await _record_actions(client, carrier, db, admin_token, 2)
        assert body["status"] == "active"

    async def test_a_suggest_threshold_above_autopilot_is_clamped_below_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        # Otherwise the suggested rung would be skipped entirely and a rule
        # would go straight from silent to running.
        carrier = await _carrier(db, "7770044")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.patch(
            f"{_base(carrier.id)}/config",
            headers=_auth(admin_token),
            json={"suggest_threshold": 20, "autopilot_threshold": 10},
        )
        body = response.json()
        assert body["suggest_threshold"] < body["autopilot_threshold"]
        assert body["suggest_threshold"] == 9


class TestEventPersistence:
    async def test_manual_actions_are_written_as_action_events(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770050")
        await give_carrier_access(db, admin_user, carrier)
        classification = await _classification(db, carrier)

        await client.post(
            f"{_base(carrier.id)}/classifications/{classification.id}/actions",
            headers=_auth(admin_token),
            json={
                "action_type": "route",
                "role": "Dispatch Team",
                "summary": "Forwarded to dispatch",
            },
        )

        events = list(
            (
                await db.exec(
                    select(AutopilotActionEvent).where(
                        AutopilotActionEvent.carrier_id == carrier.id
                    )
                )
            ).all()
        )
        assert len(events) == 1
        event = events[0]
        assert event.performed_by is AutopilotActor.human
        assert event.actor_user_id == admin_user.id
        # The role is normalized into a pattern-key token by the endpoint, so a
        # client never has to know the key format.
        assert event.destination == "role:dispatch-team"
        assert event.pattern_key.endswith("role:dispatch-team")
        assert event.summary == "Forwarded to dispatch"
        assert event.ran_from_rule is False

    async def test_a_reversal_key_in_the_payload_is_stripped(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        # ``result`` is caller input, and the ids inside a Molly-written payload
        # are what one-click undo resolves records from. Undo also refuses to
        # reverse a human-recorded event; this is the other of the two locks.
        carrier = await _carrier(db, "7770053")
        await give_carrier_access(db, admin_user, carrier)
        classification = await _classification(db, carrier)

        response = await client.post(
            f"{_base(carrier.id)}/classifications/{classification.id}/actions",
            headers=_auth(admin_token),
            json={
                "action_type": "route",
                "result": {"note": "sent on", "task_id": 4242, "claim_id": 99},
            },
        )
        assert response.status_code == 201, response.text

        event = (
            await db.exec(
                select(AutopilotActionEvent).where(
                    AutopilotActionEvent.carrier_id == carrier.id
                )
            )
        ).first()
        assert event.result == {"note": "sent on"}

    async def test_an_oversized_result_value_is_rejected(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A key count bounds the shape of the note, not its size.

        Twenty-five keys is a cheap ceiling to pass with a single value holding
        a base64 attachment, and ``result`` is written verbatim into
        ``autopilot_action_events`` — a row per action on every message.
        """
        carrier = await _carrier(db, "7770054")
        await give_carrier_access(db, admin_user, carrier)
        classification = await _classification(db, carrier)

        response = await client.post(
            f"{_base(carrier.id)}/classifications/{classification.id}/actions",
            headers=_auth(admin_token),
            json={"action_type": "route", "result": {"note": "x" * 5000}},
        )
        assert response.status_code == 422

        # Nested values are measured on their JSON form, not skipped.
        nested = await client.post(
            f"{_base(carrier.id)}/classifications/{classification.id}/actions",
            headers=_auth(admin_token),
            json={
                "action_type": "route",
                "result": {"note": {"body": ["y" * 400] * 20}},
            },
        )
        assert nested.status_code == 422

        assert (
            await db.exec(
                select(AutopilotActionEvent).where(
                    AutopilotActionEvent.carrier_id == carrier.id
                )
            )
        ).first() is None

    async def test_too_many_result_keys_are_rejected(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770055")
        await give_carrier_access(db, admin_user, carrier)
        classification = await _classification(db, carrier)

        response = await client.post(
            f"{_base(carrier.id)}/classifications/{classification.id}/actions",
            headers=_auth(admin_token),
            json={
                "action_type": "route",
                "result": {f"k{i}": i for i in range(26)},
            },
        )
        assert response.status_code == 422

    async def test_the_rule_returned_matches_the_stored_pattern(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770051")
        await give_carrier_access(db, admin_user, carrier)
        body = await _record_actions(client, carrier, db, admin_token, 1)
        assignee = await _assignee(db, carrier)

        assert (
            body["pattern_key"]
            == f"dispatch:rate-confirmation:route:user:{assignee.id}"
        )
        assert body["status"] == AutopilotRuleStatus.learning.value
        assert body["occurrence_count"] == 1
        assert body["prompt_text"] is None


# ──────────────────────────────────────────────
# Cold start (PRD §7.7)
# ──────────────────────────────────────────────


class TestStarterTemplates:
    async def test_templates_are_offered_with_tier_and_destination_needs(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770060")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"{_base(carrier.id)}/templates", headers=_auth(admin_token)
        )
        assert response.status_code == 200
        templates = response.json()
        assert len(templates) > 0
        # Every starter is Tier A — a template is a shortcut past the counting,
        # and nothing irreversible gets a shortcut.
        assert {t["tier"] for t in templates} == {"a"}
        assert all(t["already_present"] is False for t in templates)
        # No template carries a destination: that mapping is the carrier's own.
        assert all("destination" not in t for t in templates)

    async def test_applying_a_template_seeds_a_suggestion_not_an_active_rule(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770061")
        await give_carrier_access(db, admin_user, carrier)

        assignee = await _assignee(db, carrier)
        response = await client.post(
            f"{_base(carrier.id)}/templates/rate-cons-to-dispatch/apply",
            headers=_auth(admin_token),
            json={"assignee_id": assignee.id},
        )
        assert response.status_code == 201, response.text
        rule = response.json()
        # Suggested, never active — a human still clicks.
        assert rule["status"] == "suggested"
        assert (
            rule["pattern_key"]
            == f"dispatch:rate-confirmation:route:user:{assignee.id}"
        )
        # The count stays honest: this pattern has genuinely never happened here.
        assert rule["occurrence_count"] == 0

    async def test_a_template_needing_a_destination_rejects_a_bare_apply(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770062")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base(carrier.id)}/templates/rate-cons-to-dispatch/apply",
            headers=_auth(admin_token),
            json={},
        )
        assert response.status_code == 422

    async def test_a_destination_free_template_applies_bare(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770063")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base(carrier.id)}/templates/mvr-results-to-dq-file/apply",
            headers=_auth(admin_token),
            json={},
        )
        assert response.status_code == 201, response.text
        assert response.json()["destination"] == "none"

    async def test_re_applying_does_not_reset_a_declined_pattern(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        # Re-running onboarding must not undo a decision somebody already made.
        carrier = await _carrier(db, "7770064")
        await give_carrier_access(db, admin_user, carrier)
        first = await client.post(
            f"{_base(carrier.id)}/templates/mvr-results-to-dq-file/apply",
            headers=_auth(admin_token),
            json={},
        )
        rule_id = first.json()["id"]
        await client.post(
            f"{_base(carrier.id)}/rules/{rule_id}/decline", headers=_auth(admin_token)
        )

        again = await client.post(
            f"{_base(carrier.id)}/templates/mvr-results-to-dq-file/apply",
            headers=_auth(admin_token),
            json={},
        )
        assert again.status_code == 201
        assert again.json()["id"] == rule_id
        assert again.json()["status"] == "declined"

    async def test_applied_template_is_flagged_already_present(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770065")
        await give_carrier_access(db, admin_user, carrier)
        await client.post(
            f"{_base(carrier.id)}/templates/mvr-results-to-dq-file/apply",
            headers=_auth(admin_token),
            json={},
        )

        listing = await client.get(
            f"{_base(carrier.id)}/templates", headers=_auth(admin_token)
        )
        by_key = {t["key"]: t for t in listing.json()}
        assert by_key["mvr-results-to-dq-file"]["already_present"] is True
        assert by_key["rate-cons-to-dispatch"]["already_present"] is False

    async def test_an_applied_template_stays_flagged_behind_busier_rules(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The flag was read off the first 500 rows of the Rule Manager listing,
        which is ordered by activity — and a template nothing has counted since
        it was applied sorts last. Behind 500 busier rules it fell out of that
        window, and onboarding offered it again."""
        carrier = await _carrier(db, "7770092")
        await give_carrier_access(db, admin_user, carrier)
        applied = await client.post(
            f"{_base(carrier.id)}/templates/mvr-results-to-dq-file/apply",
            headers=_auth(admin_token),
            json={},
        )
        assert applied.status_code == 201, applied.text

        # As many recently seen rules as the window the flag used to read.
        seen = datetime.now(UTC)
        db.add_all(
            [
                AutopilotPatternRule(
                    carrier_id=carrier.id,
                    pattern_key=f"dispatch:busy-{n}:route:none",
                    category=MessageCategory.dispatch,
                    subtype=f"busy-{n}",
                    action_type=AutopilotActionType.route,
                    last_seen_at=seen,
                )
                for n in range(500)
            ]
        )
        await db.commit()

        listing = await client.get(
            f"{_base(carrier.id)}/templates", headers=_auth(admin_token)
        )

        assert listing.status_code == 200
        by_key = {t["key"]: t for t in listing.json()}
        assert by_key["mvr-results-to-dq-file"]["already_present"] is True

    async def test_unknown_template_is_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, "7770066")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base(carrier.id)}/templates/not-a-template/apply",
            headers=_auth(admin_token),
            json={},
        )
        assert response.status_code == 404

    async def test_applying_requires_manage(
        self, client: AsyncClient, db: AsyncSession, super_admin_user: User
    ):
        carrier = await _carrier(db, "7770067")
        operator = await _user(db, "ops-tpl@example.com")
        await assign_carrier_role(
            db,
            user=operator,
            carrier_id=carrier.id,
            role_name="driver_ops",
            actor=super_admin_user,
        )

        # Viewing the offer is fine…
        assert (
            await client.get(
                f"{_base(carrier.id)}/templates", headers=_auth(_token(operator))
            )
        ).status_code == 200
        # …but seeding a rule is an admin's call.
        response = await client.post(
            f"{_base(carrier.id)}/templates/mvr-results-to-dq-file/apply",
            headers=_auth(_token(operator)),
            json={},
        )
        assert response.status_code == 403
