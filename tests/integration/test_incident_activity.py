"""Integration tests for incident actor attribution and the activity feed.

Covers the two things the case-matter list and the incident detail page now
promise: that ``created_by_*`` / ``updated_by_*`` name a real actor (and say
whether it was a person or Molly), and that
``GET /incidents/{id}/activity`` returns one merged chronology over the audit
trail and the case-matter timeline.
"""

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.incident import (
    ClaimEvent,
    ClaimEventType,
    Incident,
    IncidentActorKind,
    IncidentClaim,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.services import incident_activity

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    c = Client(name="Activity Test Carrier", usdot_number=usdot)
    await c.save(db)
    return c


async def _grant_owner(db: AsyncSession, user: User, carrier: Client) -> None:
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _grant_membership_only(db: AsyncSession, user: User, carrier: Client) -> None:
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _base(carrier_id: int) -> str:
    return f"/api/v1/carriers/{carrier_id}/compliance/incidents"


@pytest.fixture(autouse=True)
def _mock_s3():
    """Keep detail serialization away from AWS — see test_incidents_update."""
    s3 = MagicMock()
    s3.get_presigned_download_url.return_value = None
    with patch(
        "src.api.v1.endpoints.incidents.get_s3_service",
        return_value=s3,
    ):
        yield s3


async def _create_incident(
    client: AsyncClient, carrier: Client, token: str, number: str = "ACT-1"
) -> dict:
    resp = await client.post(
        _base(carrier.id),
        json={
            "incident_number": number,
            "incident_datetime": "2026-03-01T10:00:00Z",
        },
        headers=_auth(token),
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


# ---------------------------------------------------------------------------
# Attribution
# ---------------------------------------------------------------------------


class TestIncidentAttribution:
    @pytest.mark.asyncio
    async def test_create_stamps_the_creating_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "ACTATTR1")
        await _grant_owner(db, admin_user, carrier)

        body = await _create_incident(client, carrier, admin_token)

        assert body["created_by_id"] == admin_user.id
        assert body["created_by_kind"] == IncidentActorKind.user.value
        assert body["created_by_name"] == incident_activity.actor_display_name(
            admin_user
        )
        # Nothing has touched it yet — an "updated by" here would be a lie.
        assert body["updated_by_id"] is None
        assert body["updated_by_kind"] is None

    @pytest.mark.asyncio
    async def test_patch_stamps_the_updating_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "ACTATTR2")
        await _grant_owner(db, admin_user, carrier)
        created = await _create_incident(client, carrier, admin_token, "ACT-2")

        resp = await client.patch(
            f"{_base(carrier.id)}/{created['id']}",
            json={"city": "Dallas"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["updated_by_id"] == admin_user.id
        assert body["updated_by_kind"] == IncidentActorKind.user.value

    @pytest.mark.asyncio
    async def test_adding_a_note_refreshes_last_touched_by(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A child-entity write is a touch: the column answers "who last worked
        this file", not "who last edited the header row"."""
        carrier = await _carrier(db, "ACTATTR3")
        await _grant_owner(db, admin_user, carrier)
        created = await _create_incident(client, carrier, admin_token, "ACT-3")

        resp = await client.post(
            f"{_base(carrier.id)}/{created['id']}/notes",
            json={"body": "Called the adjuster.", "category": "communication"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 201, resp.text

        inc = await Incident.find(db, created["id"])
        await db.refresh(inc)
        assert inc.updated_by_id == admin_user.id
        assert inc.updated_by_kind == IncidentActorKind.user

    @pytest.mark.asyncio
    async def test_molly_is_stamped_as_molly_not_as_a_missing_user(
        self,
        db: AsyncSession,
    ):
        """``actor=None`` must read as Molly, never as an empty attribution."""
        carrier = await _carrier(db, "ACTATTR4")
        inc = Incident(
            client_id=carrier.id,
            incident_number="ACT-4",
            incident_datetime=datetime(2026, 3, 1, tzinfo=UTC),
        )
        incident_activity.stamp_created(inc, None)

        assert inc.created_by_id is None
        assert inc.created_by_kind == IncidentActorKind.molly
        assert inc.created_by_name == incident_activity.AI_ACTOR_NAME


# ---------------------------------------------------------------------------
# Activity feed
# ---------------------------------------------------------------------------


class TestIncidentActivityFeed:
    @pytest.mark.asyncio
    async def test_feed_records_create_update_and_note(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "ACTFEED1")
        await _grant_owner(db, admin_user, carrier)
        created = await _create_incident(client, carrier, admin_token, "ACT-10")
        incident_id = created["id"]

        await client.patch(
            f"{_base(carrier.id)}/{incident_id}",
            json={"severity": "major"},
            headers=_auth(admin_token),
        )
        await client.post(
            f"{_base(carrier.id)}/{incident_id}/notes",
            json={"body": "Photos received.", "category": "investigation"},
            headers=_auth(admin_token),
        )

        resp = await client.get(
            f"{_base(carrier.id)}/{incident_id}/activity",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        actions = [item["action"] for item in body["items"]]

        assert "incident.created" in actions
        assert "incident.updated" in actions
        assert "incident.note_added" in actions
        assert body["total"] == len(body["items"])
        # Newest first.
        stamps = [item["occurred_at"] for item in body["items"]]
        assert stamps == sorted(stamps, reverse=True)

    @pytest.mark.asyncio
    async def test_update_entry_carries_the_field_diff(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "ACTFEED2")
        await _grant_owner(db, admin_user, carrier)
        created = await _create_incident(client, carrier, admin_token, "ACT-11")

        await client.patch(
            f"{_base(carrier.id)}/{created['id']}",
            json={"city": "Reno"},
            headers=_auth(admin_token),
        )

        resp = await client.get(
            f"{_base(carrier.id)}/{created['id']}/activity",
            headers=_auth(admin_token),
        )
        entry = next(
            i for i in resp.json()["items"] if i["action"] == "incident.updated"
        )
        assert entry["changes"]["city"] == {"from": None, "to": "Reno"}
        assert entry["actor_kind"] == IncidentActorKind.user.value
        assert entry["actor_id"] == admin_user.id

    @pytest.mark.asyncio
    async def test_resaving_unchanged_child_collections_logs_nothing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The drawer posts `vehicles` and `other_participants` on every save.
        Re-saving identical content must not manufacture an activity entry."""
        carrier = await _carrier(db, "ACTFEED10")
        await _grant_owner(db, admin_user, carrier)
        created = await _create_incident(client, carrier, admin_token, "ACT-18")
        payload = {
            "vehicles": [{"role": "tractor", "condition": "repairable"}],
            "other_participants": [{"asset_description": "Blue sedan"}],
        }

        first = await client.patch(
            f"{_base(carrier.id)}/{created['id']}",
            json=payload,
            headers=_auth(admin_token),
        )
        assert first.status_code == 200, first.text

        second = await client.patch(
            f"{_base(carrier.id)}/{created['id']}",
            json=payload,
            headers=_auth(admin_token),
        )
        assert second.status_code == 200, second.text

        resp = await client.get(
            f"{_base(carrier.id)}/{created['id']}/activity",
            headers=_auth(admin_token),
        )
        updates = [i for i in resp.json()["items"] if i["action"] == "incident.updated"]
        assert len(updates) == 1
        assert set(updates[0]["changes"]) == {"vehicles", "other_participants"}

    @pytest.mark.asyncio
    async def test_status_change_gets_its_own_verb(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "ACTFEED3")
        await _grant_owner(db, admin_user, carrier)
        created = await _create_incident(client, carrier, admin_token, "ACT-12")

        await client.patch(
            f"{_base(carrier.id)}/{created['id']}",
            json={"status": "resolved"},
            headers=_auth(admin_token),
        )
        await client.patch(
            f"{_base(carrier.id)}/{created['id']}",
            json={"status": "open"},
            headers=_auth(admin_token),
        )

        resp = await client.get(
            f"{_base(carrier.id)}/{created['id']}/activity",
            headers=_auth(admin_token),
        )
        actions = [i["action"] for i in resp.json()["items"]]
        assert "incident.resolved" in actions
        assert "incident.reopened" in actions

    @pytest.mark.asyncio
    async def test_case_matter_timeline_is_merged_in_and_molly_is_labelled(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A ClaimEvent written by Molly must surface on the incident's feed
        badged as Molly — that timeline is where the autopilot's work lives."""
        carrier = await _carrier(db, "ACTFEED4")
        await _grant_owner(db, admin_user, carrier)
        created = await _create_incident(client, carrier, admin_token, "ACT-13")

        claim = IncidentClaim(incident_id=created["id"], claim_type="Cargo")
        await claim.save(db)
        event = ClaimEvent(
            claim_id=claim.id,
            event_type=ClaimEventType.email_received,
            occurred_at=datetime(2026, 3, 2, tzinfo=UTC),
            actor_id=None,
            actor_name=incident_activity.AI_ACTOR_NAME,
            body="Adjuster acknowledged the notice.",
        )
        await event.save(db)

        resp = await client.get(
            f"{_base(carrier.id)}/{created['id']}/activity",
            headers=_auth(admin_token),
        )
        entry = next(i for i in resp.json()["items"] if i["source"] == "claim_event")
        assert entry["action"] == "claim.email_received"
        assert entry["actor_kind"] == IncidentActorKind.molly.value
        assert entry["claim_id"] == claim.id
        assert entry["claim_label"] == "Cargo"

    @pytest.mark.asyncio
    async def test_case_matter_writes_roll_up_to_the_incident(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Adding a stakeholder is work on the incident: it must both show on
        the feed and refresh the incident's "last touched by"."""
        carrier = await _carrier(db, "ACTFEED8")
        await _grant_owner(db, admin_user, carrier)
        created = await _create_incident(client, carrier, admin_token, "ACT-16")
        claim = IncidentClaim(incident_id=created["id"], claim_type="Auto")
        await claim.save(db)

        resp = await client.post(
            f"{_base(carrier.id)}/{created['id']}/claims/{claim.id}/stakeholders",
            json={"role": "adjuster", "name": "Pat Rivera"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 201, resp.text

        feed = await client.get(
            f"{_base(carrier.id)}/{created['id']}/activity",
            headers=_auth(admin_token),
        )
        entry = next(
            i
            for i in feed.json()["items"]
            if i["action"] == "incident.stakeholder_added"
        )
        assert entry["summary"] == "Added a stakeholder — Pat Rivera"
        assert entry["claim_id"] == claim.id

        inc = await Incident.find(db, created["id"])
        await db.refresh(inc)
        assert inc.updated_by_id == admin_user.id

    @pytest.mark.asyncio
    async def test_stage_move_is_reported_once_not_twice(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The stage move has its own ClaimEvent; the pipeline PATCH must not
        also file an ``incident.claim_updated`` for the same move."""
        carrier = await _carrier(db, "ACTFEED9")
        await _grant_owner(db, admin_user, carrier)
        created = await _create_incident(client, carrier, admin_token, "ACT-17")
        claim = IncidentClaim(incident_id=created["id"], claim_type="Cargo")
        await claim.save(db)

        resp = await client.patch(
            f"{_base(carrier.id)}/{created['id']}/claims/{claim.id}",
            json={"stage": "investigation"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200, resp.text

        feed = await client.get(
            f"{_base(carrier.id)}/{created['id']}/activity",
            headers=_auth(admin_token),
        )
        actions = [i["action"] for i in feed.json()["items"]]
        assert "claim.stage_advanced" in actions
        assert "incident.claim_updated" not in actions

    @pytest.mark.asyncio
    async def test_activity_of_another_carrier_incident_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "ACTFEED5")
        other = await _carrier(db, "ACTFEED6")
        await _grant_owner(db, admin_user, carrier)
        await _grant_owner(db, admin_user, other)
        created = await _create_incident(client, other, admin_token, "ACT-14")

        resp = await client.get(
            f"{_base(carrier.id)}/{created['id']}/activity",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_activity_without_view_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "ACTFEED7")
        await _grant_owner(db, admin_user, carrier)
        created = await _create_incident(client, carrier, admin_token, "ACT-15")
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.get(
            f"{_base(carrier.id)}/{created['id']}/activity",
            headers=_auth(test_token),
        )
        assert resp.status_code == 403
