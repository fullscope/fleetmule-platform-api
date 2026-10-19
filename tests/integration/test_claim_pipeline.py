"""Integration tests for claim pipeline endpoints.

Covers the 15 routes in ``src/api/v1/endpoints/claim_pipeline.py`` plus
the single ``POST /incidents/{id}/claims`` creator on ``incidents.py``.

Three cases per endpoint:
- happy path
- 404 when the targeted resource doesn't exist (or belongs to another carrier)
- 403 when the user lacks the required carrier permission

For ``PATCH`` / ``DELETE`` on a ``ClaimEvent`` the 403 case covers the
in-handler authorship guard (a non-admin user can't edit/delete someone
else's event) rather than repeating the carrier-perm gate that the route
shares with every other route in this file.
"""

from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.incident import (
    ClaimEstimate,
    ClaimEvent,
    ClaimEventAttachment,
    ClaimEventType,
    ClaimStage,
    ClaimStakeholder,
    EstimateKind,
    EstimateStatus,
    Incident,
    IncidentClaim,
    StakeholderRole,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _carrier(db: AsyncSession, usdot: str = "CLM00001") -> Client:
    c = Client(name="Claims Test Carrier", usdot_number=usdot)
    await c.save(db)
    return c


async def _grant_owner(db: AsyncSession, user: User, carrier: Client) -> None:
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _grant_membership_only(db: AsyncSession, user: User, carrier: Client) -> None:
    """Membership row without a carrier role — passes ClientDep, fails the
    require_carrier_permission gate. Used to assert 403 on perm-gated routes."""
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)


async def _incident(db: AsyncSession, carrier: Client) -> Incident:
    inc = Incident(
        client_id=carrier.id,
        incident_number=f"INC-{carrier.id}",
        incident_datetime=datetime(2025, 1, 1, tzinfo=UTC),
    )
    await inc.save(db)
    return inc


async def _claim(db: AsyncSession, incident: Incident, **kw) -> IncidentClaim:
    claim = IncidentClaim(incident_id=incident.id, **kw)
    await claim.save(db)
    return claim


async def _event(
    db: AsyncSession,
    claim: IncidentClaim,
    actor: User,
    *,
    event_type: ClaimEventType = ClaimEventType.internal_note,
    body: str = "note",
    payload: dict | None = None,
) -> ClaimEvent:
    ev = ClaimEvent(
        claim_id=claim.id,
        event_type=event_type,
        occurred_at=datetime.now(UTC),
        actor_id=actor.id,
        actor_name=f"{actor.first_name} {actor.last_name}".strip() or actor.email,
        body=body,
        payload=payload or {},
    )
    await ev.save(db)
    return ev


async def _stakeholder(
    db: AsyncSession, claim: IncidentClaim, **kw
) -> ClaimStakeholder:
    defaults = {
        "claim_id": claim.id,
        "role": StakeholderRole.adjuster,
        "name": "Jane Adjuster",
    }
    defaults.update(kw)
    s = ClaimStakeholder(**defaults)
    await s.save(db)
    return s


async def _estimate(db: AsyncSession, claim: IncidentClaim, **kw) -> ClaimEstimate:
    defaults = {
        "claim_id": claim.id,
        "kind": EstimateKind.our_repair,
        "amount": Decimal("1000.00"),
        "status": EstimateStatus.received,
    }
    defaults.update(kw)
    e = ClaimEstimate(**defaults)
    await e.save(db)
    return e


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _base(carrier_id: int, incident_id: int, claim_id: int) -> str:
    return (
        f"/api/v1/carriers/{carrier_id}/compliance/incidents/{incident_id}"
        f"/claims/{claim_id}"
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _mock_s3():
    """Patch claim_pipeline.get_s3_service so event serialization never reaches AWS.

    Why: ``_serialize_event`` calls ``get_s3_service()`` which instantiates an
    ``S3Service`` whose ``__init__`` runs ``head_bucket`` and raises
    ``NoCredentialsError`` in test envs.  A stub presigner that returns
    ``None`` is enough; the attachment-key tests read what it was asked for.
    """
    s3 = MagicMock()
    s3.get_presigned_download_url.return_value = None
    with patch(
        "src.api.v1.endpoints.claim_pipeline.get_s3_service",
        return_value=s3,
    ):
        yield s3


# ---------------------------------------------------------------------------
# GET/PATCH /incidents/{iid}/claims/{cid}/pipeline
# ---------------------------------------------------------------------------


class TestClaimPipelineRead:
    @pytest.mark.asyncio
    async def test_get_pipeline_aggregates_events_stakeholders_estimates(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "CLMPIPE1")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc, claim_type="cargo")
        await _event(db, claim, admin_user, body="initial note")
        await _stakeholder(db, claim, name="Adj A")
        await _estimate(db, claim, amount=Decimal("2500.00"))

        resp = await client.get(
            f"{_base(carrier.id, inc.id, claim.id)}/pipeline",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["claim"]["id"] == claim.id
        assert body["claim"]["claim_type"] == "cargo"
        assert len(body["events"]) == 1
        assert len(body["stakeholders"]) == 1
        assert len(body["estimates"]) == 1

    @pytest.mark.asyncio
    async def test_get_pipeline_unknown_claim_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "CLMPIPE2")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)

        resp = await client.get(
            f"{_base(carrier.id, inc.id, 99999)}/pipeline",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_get_pipeline_without_view_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "CLMPIPE3")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.get(
            f"{_base(carrier.id, inc.id, claim.id)}/pipeline",
            headers=_auth(test_token),
        )
        assert resp.status_code == 403


class TestClaimPipelineUpdate:
    @pytest.mark.asyncio
    async def test_patch_claim_stage_logs_stage_advanced_event(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Advancing the stage must persist the new value AND insert an
        auto-generated stage_advanced event — the timeline derives the
        claim's progression from that event."""
        carrier = await _carrier(db, "CLMUPD1")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc, stage=ClaimStage.intake)

        resp = await client.patch(
            _base(carrier.id, inc.id, claim.id),
            json={"stage": "investigation"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["stage"] == "investigation"

        events = (
            await db.exec(select(ClaimEvent).where(ClaimEvent.claim_id == claim.id))
        ).all()
        assert len(events) == 1
        assert events[0].event_type == ClaimEventType.stage_advanced
        assert events[0].payload["from"] == "intake"
        assert events[0].payload["to"] == "investigation"

    @pytest.mark.asyncio
    async def test_patch_claim_unknown_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "CLMUPD2")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)

        resp = await client.patch(
            _base(carrier.id, inc.id, 99999),
            json={"stage": "investigation"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_patch_claim_without_manage_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "CLMUPD3")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.patch(
            _base(carrier.id, inc.id, claim.id),
            json={"stage": "investigation"},
            headers=_auth(test_token),
        )
        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# Events CRUD
# ---------------------------------------------------------------------------


class TestClaimEventsList:
    @pytest.mark.asyncio
    async def test_list_events_returns_events_for_claim(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EVLIST01")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        await _event(db, claim, admin_user, body="one")
        await _event(db, claim, admin_user, body="two")

        resp = await client.get(
            f"{_base(carrier.id, inc.id, claim.id)}/events",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200
        assert len(resp.json()) == 2

    @pytest.mark.asyncio
    async def test_list_events_unknown_claim_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EVLIST02")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)

        resp = await client.get(
            f"{_base(carrier.id, inc.id, 99999)}/events",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_list_events_without_view_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "EVLIST03")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.get(
            f"{_base(carrier.id, inc.id, claim.id)}/events",
            headers=_auth(test_token),
        )
        assert resp.status_code == 403


class TestClaimEventsCreate:
    @pytest.mark.asyncio
    async def test_create_payment_event_recomputes_coverage_limit(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """payment_received and payment_made events trigger
        _recompute_claim_coverage — verify the new total reflects the event
        amount (this is the key business logic on POST events)."""
        carrier = await _carrier(db, "EVCRE01")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc, coverage_limit=Decimal("0"))

        resp = await client.post(
            f"{_base(carrier.id, inc.id, claim.id)}/events",
            json={
                "event_type": "payment_received",
                "body": "wire from insurance",
                "payload": {"amount": "5000.00"},
            },
            headers=_auth(admin_token),
        )
        assert resp.status_code == 201, resp.text
        assert resp.json()["event_type"] == "payment_received"

        await db.refresh(claim)
        assert claim.coverage_limit == Decimal("5000.00")

    @pytest.mark.asyncio
    async def test_create_event_unknown_claim_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EVCRE02")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)

        resp = await client.post(
            f"{_base(carrier.id, inc.id, 99999)}/events",
            json={"event_type": "internal_note", "body": "x"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_create_event_without_manage_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "EVCRE03")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.post(
            f"{_base(carrier.id, inc.id, claim.id)}/events",
            json={"event_type": "internal_note", "body": "x"},
            headers=_auth(test_token),
        )
        assert resp.status_code == 403


class TestClaimEventsUpdate:
    @pytest.mark.asyncio
    async def test_update_event_by_author_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EVUPD01")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        event = await _event(db, claim, admin_user, body="old")

        resp = await client.patch(
            f"{_base(carrier.id, inc.id, claim.id)}/events/{event.id}",
            json={"body": "edited"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200
        assert resp.json()["body"] == "edited"

    @pytest.mark.asyncio
    async def test_update_unknown_event_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EVUPD02")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)

        resp = await client.patch(
            f"{_base(carrier.id, inc.id, claim.id)}/events/99999",
            json={"body": "edited"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_update_event_by_non_author_non_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        """Authorship guard — even with carrier_owner perms, a regular
        user can't rewrite someone else's event. Only the actor (or a
        system admin) may edit."""
        carrier = await _carrier(db, "EVUPD03")
        await _grant_owner(db, admin_user, carrier)
        # test_user is a regular system user (role=manager — not admin),
        # given carrier-owner role for perm-gate pass-through.
        await _grant_owner(db, test_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        # Event authored by admin_user, NOT test_user.
        event = await _event(db, claim, admin_user, body="admin's note")

        resp = await client.patch(
            f"{_base(carrier.id, inc.id, claim.id)}/events/{event.id}",
            json={"body": "tampered"},
            headers=_auth(test_token),
        )
        assert resp.status_code == 403
        assert "author" in resp.json()["detail"].lower()


class TestClaimEventsDelete:
    @pytest.mark.asyncio
    async def test_delete_event_by_author_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EVDEL01")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        event = await _event(db, claim, admin_user)

        resp = await client.delete(
            f"{_base(carrier.id, inc.id, claim.id)}/events/{event.id}",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 204

        remaining = (
            await db.exec(select(ClaimEvent).where(ClaimEvent.claim_id == claim.id))
        ).all()
        assert remaining == []

    @pytest.mark.asyncio
    async def test_delete_unknown_event_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EVDEL02")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)

        resp = await client.delete(
            f"{_base(carrier.id, inc.id, claim.id)}/events/99999",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_event_by_non_author_non_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "EVDEL03")
        await _grant_owner(db, admin_user, carrier)
        await _grant_owner(db, test_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        event = await _event(db, claim, admin_user)

        resp = await client.delete(
            f"{_base(carrier.id, inc.id, claim.id)}/events/{event.id}",
            headers=_auth(test_token),
        )
        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# Stakeholders CRUD
# ---------------------------------------------------------------------------


class TestClaimStakeholders:
    @pytest.mark.asyncio
    async def test_list_returns_stakeholders(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "STK01")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        await _stakeholder(db, claim, name="A")
        await _stakeholder(db, claim, name="B", role=StakeholderRole.attorney)

        resp = await client.get(
            f"{_base(carrier.id, inc.id, claim.id)}/stakeholders",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200
        assert len(resp.json()) == 2

    @pytest.mark.asyncio
    async def test_list_unknown_claim_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "STK02")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)

        resp = await client.get(
            f"{_base(carrier.id, inc.id, 99999)}/stakeholders",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_list_without_view_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "STK03")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.get(
            f"{_base(carrier.id, inc.id, claim.id)}/stakeholders",
            headers=_auth(test_token),
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_create_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "STK04")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)

        resp = await client.post(
            f"{_base(carrier.id, inc.id, claim.id)}/stakeholders",
            json={"role": "adjuster", "name": "Joe Adjuster", "company": "Allstate"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["name"] == "Joe Adjuster"
        assert body["claim_id"] == claim.id

    @pytest.mark.asyncio
    async def test_create_unknown_claim_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "STK05")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)

        resp = await client.post(
            f"{_base(carrier.id, inc.id, 99999)}/stakeholders",
            json={"role": "adjuster", "name": "Joe"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_create_without_manage_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "STK06")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.post(
            f"{_base(carrier.id, inc.id, claim.id)}/stakeholders",
            json={"role": "adjuster", "name": "Joe"},
            headers=_auth(test_token),
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_update_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "STK07")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        stk = await _stakeholder(db, claim, name="Old Name")

        resp = await client.patch(
            f"{_base(carrier.id, inc.id, claim.id)}/stakeholders/{stk.id}",
            json={"name": "New Name"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200
        assert resp.json()["name"] == "New Name"

    @pytest.mark.asyncio
    async def test_update_unknown_stakeholder_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "STK08")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)

        resp = await client.patch(
            f"{_base(carrier.id, inc.id, claim.id)}/stakeholders/99999",
            json={"name": "x"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_update_without_manage_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "STK09")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        stk = await _stakeholder(db, claim)
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.patch(
            f"{_base(carrier.id, inc.id, claim.id)}/stakeholders/{stk.id}",
            json={"name": "x"},
            headers=_auth(test_token),
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_delete_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "STK10")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        stk = await _stakeholder(db, claim)

        resp = await client.delete(
            f"{_base(carrier.id, inc.id, claim.id)}/stakeholders/{stk.id}",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 204
        rows = (
            await db.exec(
                select(ClaimStakeholder).where(ClaimStakeholder.claim_id == claim.id)
            )
        ).all()
        assert rows == []

    @pytest.mark.asyncio
    async def test_delete_unknown_stakeholder_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "STK11")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)

        resp = await client.delete(
            f"{_base(carrier.id, inc.id, claim.id)}/stakeholders/99999",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_without_manage_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "STK12")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        stk = await _stakeholder(db, claim)
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.delete(
            f"{_base(carrier.id, inc.id, claim.id)}/stakeholders/{stk.id}",
            headers=_auth(test_token),
        )
        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# Estimates CRUD
# ---------------------------------------------------------------------------


class TestClaimEstimates:
    @pytest.mark.asyncio
    async def test_list_returns_estimates(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EST01")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        await _estimate(db, claim, amount=Decimal("500.00"))
        await _estimate(db, claim, amount=Decimal("1500.00"))

        resp = await client.get(
            f"{_base(carrier.id, inc.id, claim.id)}/estimates",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200
        assert len(resp.json()) == 2

    @pytest.mark.asyncio
    async def test_list_unknown_claim_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EST02")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)

        resp = await client.get(
            f"{_base(carrier.id, inc.id, 99999)}/estimates",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_list_without_view_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "EST03")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.get(
            f"{_base(carrier.id, inc.id, claim.id)}/estimates",
            headers=_auth(test_token),
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_create_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EST04")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)

        resp = await client.post(
            f"{_base(carrier.id, inc.id, claim.id)}/estimates",
            json={
                "kind": "our_repair",
                "amount": "3500.00",
                "status": "received",
                "party": "Local Body Shop",
            },
            headers=_auth(admin_token),
        )
        assert resp.status_code == 201, resp.text
        assert resp.json()["amount"] == "3500.00"
        assert resp.json()["kind"] == "our_repair"

    @pytest.mark.asyncio
    async def test_create_unknown_claim_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EST05")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)

        resp = await client.post(
            f"{_base(carrier.id, inc.id, 99999)}/estimates",
            json={"kind": "our_repair", "amount": "1.00"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_create_without_manage_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "EST06")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.post(
            f"{_base(carrier.id, inc.id, claim.id)}/estimates",
            json={"kind": "our_repair", "amount": "1.00"},
            headers=_auth(test_token),
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_update_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EST07")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        est = await _estimate(db, claim, amount=Decimal("100.00"))

        resp = await client.patch(
            f"{_base(carrier.id, inc.id, claim.id)}/estimates/{est.id}",
            json={"status": "approved", "amount": "250.00"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "approved"
        assert resp.json()["amount"] == "250.00"

    @pytest.mark.asyncio
    async def test_update_unknown_estimate_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EST08")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)

        resp = await client.patch(
            f"{_base(carrier.id, inc.id, claim.id)}/estimates/99999",
            json={"status": "approved"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_update_without_manage_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "EST09")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        est = await _estimate(db, claim)
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.patch(
            f"{_base(carrier.id, inc.id, claim.id)}/estimates/{est.id}",
            json={"status": "approved"},
            headers=_auth(test_token),
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_delete_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EST10")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        est = await _estimate(db, claim)

        resp = await client.delete(
            f"{_base(carrier.id, inc.id, claim.id)}/estimates/{est.id}",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 204
        rows = (
            await db.exec(
                select(ClaimEstimate).where(ClaimEstimate.claim_id == claim.id)
            )
        ).all()
        assert rows == []

    @pytest.mark.asyncio
    async def test_delete_unknown_estimate_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "EST11")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)

        resp = await client.delete(
            f"{_base(carrier.id, inc.id, claim.id)}/estimates/99999",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_without_manage_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "EST12")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        est = await _estimate(db, claim)
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.delete(
            f"{_base(carrier.id, inc.id, claim.id)}/estimates/{est.id}",
            headers=_auth(test_token),
        )
        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# POST /analyze (LLM)
# ---------------------------------------------------------------------------


_FAKE_ANALYSIS = {
    "summary": "Claim is in investigation. Adjuster engaged.",
    "key_points": ["Insurance notified", "Estimate pending"],
    "next_steps": [
        {
            "action": "Schedule inspection",
            "rationale": "Confirm damage extent",
            "priority": "high",
        }
    ],
    "model_spec": "gemini-test",
    "generated_at": "2026-05-25T12:00:00+00:00",
}


class TestClaimAnalyze:
    @pytest.mark.asyncio
    async def test_analyze_returns_summary(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Happy path mocks the LLM service — the test verifies the route
        builds context from claim/events/stakeholders/estimates and passes
        the LLM's structured response through to the client unchanged."""
        carrier = await _carrier(db, "ANL01")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc, claim_type="cargo")
        await _event(db, claim, admin_user, body="opened")
        await _stakeholder(db, claim, name="Adjuster A")
        await _estimate(db, claim, amount=Decimal("1000.00"))

        with patch(
            "src.api.v1.endpoints.claim_pipeline.analyze_claim_timeline",
            new=AsyncMock(return_value=_FAKE_ANALYSIS),
        ) as mock_analyze:
            resp = await client.post(
                f"{_base(carrier.id, inc.id, claim.id)}/analyze",
                headers=_auth(admin_token),
            )

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["summary"] == _FAKE_ANALYSIS["summary"]
        assert body["model_spec"] == "gemini-test"
        assert body["next_steps"][0]["action"] == "Schedule inspection"
        # The service got the full timeline / context.
        assert mock_analyze.await_count == 1
        kwargs = mock_analyze.await_args.kwargs
        assert len(kwargs["events"]) == 1
        assert len(kwargs["stakeholders"]) == 1
        assert len(kwargs["estimates"]) == 1
        assert kwargs["claim"]["claim_type"] == "cargo"

    @pytest.mark.asyncio
    async def test_analyze_unknown_claim_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "ANL02")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)

        # Must not call the LLM when the claim doesn't exist.
        with patch(
            "src.api.v1.endpoints.claim_pipeline.analyze_claim_timeline",
            new=AsyncMock(return_value=_FAKE_ANALYSIS),
        ) as mock_analyze:
            resp = await client.post(
                f"{_base(carrier.id, inc.id, 99999)}/analyze",
                headers=_auth(admin_token),
            )

        assert resp.status_code == 404
        mock_analyze.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_analyze_without_view_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "ANL03")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        await _grant_membership_only(db, test_user, carrier)

        with patch(
            "src.api.v1.endpoints.claim_pipeline.analyze_claim_timeline",
            new=AsyncMock(return_value=_FAKE_ANALYSIS),
        ) as mock_analyze:
            resp = await client.post(
                f"{_base(carrier.id, inc.id, claim.id)}/analyze",
                headers=_auth(test_token),
            )

        assert resp.status_code == 403
        mock_analyze.assert_not_awaited()


# ---------------------------------------------------------------------------
# Case matters — matter types, seeded workflows, stage-plan editing
# ---------------------------------------------------------------------------


def _matter_types_url(carrier_id: int) -> str:
    return f"/api/v1/carriers/{carrier_id}/compliance/claims/matter-types"


def _claims_url(carrier_id: int, incident_id: int) -> str:
    return f"/api/v1/carriers/{carrier_id}/compliance/incidents/{incident_id}/claims"


class TestMatterTypes:
    @pytest.mark.asyncio
    async def test_list_returns_every_predefined_matter_type_with_its_workflow(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "MTR001")
        await _grant_owner(db, admin_user, carrier)

        resp = await client.get(
            _matter_types_url(carrier.id), headers=_auth(admin_token)
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert {t["value"] for t in body} == {
            "auto_liability",
            "cargo_damage",
            "physical_damage",
            "criminal_charges",
            "driver_injury",
            "insurance_claim",
        }
        # Every type suggests a workflow, and each workflow ends at "closed".
        for template in body:
            assert template["steps"], template["value"]
            assert template["steps"][-1]["stage"] == "closed"

    @pytest.mark.asyncio
    async def test_criminal_charges_is_tagged_legal_not_insurance(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "MTR002")
        await _grant_owner(db, admin_user, carrier)

        resp = await client.get(
            _matter_types_url(carrier.id), headers=_auth(admin_token)
        )
        by_value = {t["value"]: t for t in resp.json()}
        assert by_value["criminal_charges"]["handling"] == "legal"
        assert by_value["auto_liability"]["handling"] == "insurance"

    @pytest.mark.asyncio
    async def test_matter_workflows_differ_per_type(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Each matter type gets its own suggested workflow — criminal charges
        go through counsel and court, not an adjuster."""
        carrier = await _carrier(db, "MTR003")
        await _grant_owner(db, admin_user, carrier)

        resp = await client.get(
            _matter_types_url(carrier.id), headers=_auth(admin_token)
        )
        by_value = {t["value"]: t for t in resp.json()}
        criminal = [s["stage"] for s in by_value["criminal_charges"]["steps"]]
        auto = [s["stage"] for s in by_value["auto_liability"]["steps"]]
        assert "legal_counsel" in criminal
        assert "court_proceedings" in criminal
        assert "adjuster_engagement" not in criminal
        assert "adjuster_engagement" in auto
        assert criminal != auto

    @pytest.mark.asyncio
    async def test_list_without_view_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "MTR004")
        await _grant_owner(db, admin_user, carrier)
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.get(
            _matter_types_url(carrier.id), headers=_auth(test_token)
        )
        assert resp.status_code == 403


class TestCreateCaseMatter:
    @pytest.mark.asyncio
    async def test_create_seeds_the_matter_type_workflow(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "MTC001")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)

        resp = await client.post(
            _claims_url(carrier.id, inc.id),
            json={"claim_type": "Trailer rollover", "matter_type": "physical_damage"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["matter_type"] == "physical_damage"
        assert [s["stage"] for s in body["stage_plan"]] == [
            "intake",
            "assessment",
            "adjuster_engagement",
            "estimating",
            "repair",
            "resolution",
            "closed",
        ]
        # Starts on the first step, with `stage` mirroring it.
        assert body["current_step_id"] == body["stage_plan"][0]["id"]
        assert body["stage"] == "intake"
        assert all(s["state"] == "pending" for s in body["stage_plan"])

    @pytest.mark.asyncio
    async def test_create_criminal_charges_defaults_handling_to_legal(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "MTC002")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)

        resp = await client.post(
            _claims_url(carrier.id, inc.id),
            json={"claim_type": "Reckless driving", "matter_type": "criminal_charges"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 201, resp.text
        assert resp.json()["handling"] == "legal"

    @pytest.mark.asyncio
    async def test_create_without_matter_type_falls_back_to_generic_workflow(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "MTC003")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)

        resp = await client.post(
            _claims_url(carrier.id, inc.id),
            json={"claim_type": "Untyped"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["matter_type"] is None
        assert body["handling"] == "insurance"
        assert [s["stage"] for s in body["stage_plan"]] == [
            "intake",
            "investigation",
            "adjuster_engagement",
            "estimating",
            "negotiation",
            "resolution",
            "closed",
        ]


class TestStagePlanEditing:
    async def _matter(
        self, client: AsyncClient, carrier_id: int, incident_id: int, token: str, **kw
    ) -> dict:
        resp = await client.post(
            _claims_url(carrier_id, incident_id),
            json={"claim_type": "Test matter", **kw},
            headers=_auth(token),
        )
        assert resp.status_code == 201, resp.text
        return resp.json()

    @pytest.mark.asyncio
    async def test_rename_skip_and_mark_not_applicable_persist(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "MTP001")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        matter = await self._matter(
            client, carrier.id, inc.id, admin_token, matter_type="cargo_damage"
        )

        plan = matter["stage_plan"]
        plan[1]["label"] = "Warehouse inspection"
        plan[2]["state"] = "skipped"
        plan[3]["state"] = "not_applicable"

        resp = await client.patch(
            _base(carrier.id, inc.id, matter["id"]),
            json={"stage_plan": plan},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200, resp.text
        saved = resp.json()["stage_plan"]
        assert saved[1]["label"] == "Warehouse inspection"
        assert saved[2]["state"] == "skipped"
        assert saved[3]["state"] == "not_applicable"

    @pytest.mark.asyncio
    async def test_custom_stage_can_be_added(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "MTP002")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        matter = await self._matter(
            client, carrier.id, inc.id, admin_token, matter_type="auto_liability"
        )

        plan = list(matter["stage_plan"])
        plan.insert(
            2,
            {
                "id": "custom-1",
                "stage": "investigation",
                "label": "Subpoena dashcam footage",
                "state": "pending",
                "custom": True,
            },
        )

        resp = await client.patch(
            _base(carrier.id, inc.id, matter["id"]),
            json={"stage_plan": plan},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200, resp.text
        saved = resp.json()["stage_plan"]
        assert saved[2]["label"] == "Subpoena dashcam footage"
        assert saved[2]["custom"] is True
        assert len(saved) == len(matter["stage_plan"]) + 1

    @pytest.mark.asyncio
    async def test_moving_back_a_step_logs_stage_reverted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """New information mid-matter means stepping back — that has to be
        recorded as a revert, not an advance."""
        carrier = await _carrier(db, "MTP003")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        matter = await self._matter(
            client, carrier.id, inc.id, admin_token, matter_type="driver_injury"
        )
        plan = matter["stage_plan"]

        forward = await client.patch(
            _base(carrier.id, inc.id, matter["id"]),
            json={"current_step_id": plan[3]["id"]},
            headers=_auth(admin_token),
        )
        assert forward.status_code == 200, forward.text
        assert forward.json()["stage"] == plan[3]["stage"]

        back = await client.patch(
            _base(carrier.id, inc.id, matter["id"]),
            json={"current_step_id": plan[1]["id"]},
            headers=_auth(admin_token),
        )
        assert back.status_code == 200, back.text
        assert back.json()["current_step_id"] == plan[1]["id"]
        assert back.json()["stage"] == plan[1]["stage"]

        events = (
            await db.exec(
                select(ClaimEvent)
                .where(ClaimEvent.claim_id == matter["id"])
                .order_by(ClaimEvent.id)
            )
        ).all()
        assert [e.event_type for e in events] == [
            ClaimEventType.stage_advanced,
            ClaimEventType.stage_reverted,
        ]
        assert events[1].payload["to_label"] == plan[1]["label"]

    @pytest.mark.asyncio
    async def test_legacy_claim_without_a_plan_gets_one_on_first_edit(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Claims created before case matters have an empty plan; editing one
        materializes the generic workflow at its current stage."""
        carrier = await _carrier(db, "MTP004")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc, stage=ClaimStage.negotiation)
        assert claim.stage_plan == []

        resp = await client.patch(
            _base(carrier.id, inc.id, claim.id),
            json={"liability": "disputed"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert [s["stage"] for s in body["stage_plan"]] == [
            "intake",
            "investigation",
            "adjuster_engagement",
            "estimating",
            "negotiation",
            "resolution",
            "closed",
        ]
        # Materializing a plan must not move the claim or log a stage event.
        assert body["stage"] == "negotiation"
        events = (
            await db.exec(select(ClaimEvent).where(ClaimEvent.claim_id == claim.id))
        ).all()
        assert events == []

    @pytest.mark.asyncio
    async def test_pipeline_read_materializes_a_plan_for_legacy_claims(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "MTP005")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc, stage=ClaimStage.estimating)

        resp = await client.get(
            f"{_base(carrier.id, inc.id, claim.id)}/pipeline",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200, resp.text
        read = resp.json()["claim"]
        assert len(read["stage_plan"]) == 7
        current = next(
            s for s in read["stage_plan"] if s["id"] == read["current_step_id"]
        )
        assert current["stage"] == "estimating"
        # Read-only: nothing was written back to the row.
        await db.refresh(claim)
        assert claim.stage_plan == []

    @pytest.mark.asyncio
    async def test_invalid_plan_entries_are_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "MTP006")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        matter = await self._matter(
            client, carrier.id, inc.id, admin_token, matter_type="auto_liability"
        )

        resp = await client.patch(
            _base(carrier.id, inc.id, matter["id"]),
            json={
                "stage_plan": [
                    {
                        "id": "s1",
                        "stage": "not_a_real_stage",
                        "label": "Nope",
                        "state": "pending",
                        "custom": True,
                    }
                ]
            },
            headers=_auth(admin_token),
        )
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Case matters — rename & delete
# ---------------------------------------------------------------------------


class TestRenameCaseMatter:
    @pytest.mark.asyncio
    async def test_rename_updates_the_title_and_leaves_the_workflow_alone(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "MTREN1")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        created = (
            await client.post(
                _claims_url(carrier.id, inc.id),
                json={"claim_type": "Cargo claim", "matter_type": "cargo_damage"},
                headers=_auth(admin_token),
            )
        ).json()

        resp = await client.patch(
            _base(carrier.id, inc.id, created["id"]),
            json={"claim_type": "  Spoiled reefer load #88213  "},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["claim_type"] == "Spoiled reefer load #88213"
        # The rename says nothing about the kind of matter this is.
        assert body["matter_type"] == "cargo_damage"
        assert body["stage_plan"] == created["stage_plan"]
        assert body["current_step_id"] == created["current_step_id"]

        # A rename is not a stage move — no timeline event is filed for it.
        events = (
            await db.exec(
                select(ClaimEvent).where(ClaimEvent.claim_id == created["id"])
            )
        ).all()
        assert events == []

    @pytest.mark.asyncio
    async def test_rename_shows_on_the_incident_activity_feed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "MTREN2")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc, claim_type="Old title")

        resp = await client.patch(
            _base(carrier.id, inc.id, claim.id),
            json={"claim_type": "New title"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200, resp.text

        feed = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/incidents/{inc.id}/activity",
            headers=_auth(admin_token),
        )
        entry = next(
            i for i in feed.json()["items"] if i["action"] == "incident.claim_updated"
        )
        assert entry["changes"]["claim_type"] == {
            "from": "Old title",
            "to": "New title",
        }

    @pytest.mark.asyncio
    async def test_rename_to_blank_clears_the_title(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "MTREN3")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc, claim_type="Titled")

        resp = await client.patch(
            _base(carrier.id, inc.id, claim.id),
            json={"claim_type": "   "},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["claim_type"] is None

    @pytest.mark.asyncio
    async def test_rename_without_manage_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "MTREN4")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc, claim_type="Old title")
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.patch(
            _base(carrier.id, inc.id, claim.id),
            json={"claim_type": "New title"},
            headers=_auth(test_token),
        )
        assert resp.status_code == 403


class TestDeleteCaseMatter:
    @pytest.mark.asyncio
    async def test_delete_removes_the_matter_and_leaves_the_incident(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "MTDEL1")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc, claim_type="Rear-end on I-40")
        other = await _claim(db, inc, claim_type="Cargo")

        resp = await client.delete(
            _base(carrier.id, inc.id, claim.id), headers=_auth(admin_token)
        )
        assert resp.status_code == 204, resp.text

        remaining = (
            await db.exec(
                select(IncidentClaim).where(IncidentClaim.incident_id == inc.id)
            )
        ).all()
        assert [c.id for c in remaining] == [other.id]
        assert await Incident.find(db, inc.id) is not None

    @pytest.mark.asyncio
    async def test_deleted_matter_still_named_on_the_activity_feed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The entry outlives the row it describes, so the title has to be
        written into the log rather than looked up when the feed is read."""
        carrier = await _carrier(db, "MTDEL2")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc, claim_type="Rear-end on I-40")

        resp = await client.delete(
            _base(carrier.id, inc.id, claim.id), headers=_auth(admin_token)
        )
        assert resp.status_code == 204, resp.text

        feed = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/incidents/{inc.id}/activity",
            headers=_auth(admin_token),
        )
        entry = next(
            i for i in feed.json()["items"] if i["action"] == "incident.claim_deleted"
        )
        assert entry["summary"] == "Deleted a case matter — Rear-end on I-40"

    @pytest.mark.asyncio
    async def test_delete_unknown_claim_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "MTDEL3")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)

        resp = await client.delete(
            _base(carrier.id, inc.id, 99999), headers=_auth(admin_token)
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_claim_of_another_incident_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "MTDEL4")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        other_inc = Incident(
            client_id=carrier.id,
            incident_number=f"INC-{carrier.id}-B",
            incident_datetime=datetime(2025, 2, 1, tzinfo=UTC),
        )
        await other_inc.save(db)
        claim = await _claim(db, other_inc, claim_type="Elsewhere")

        resp = await client.delete(
            _base(carrier.id, inc.id, claim.id), headers=_auth(admin_token)
        )
        assert resp.status_code == 404
        assert await IncidentClaim.find(db, claim.id) is not None

    @pytest.mark.asyncio
    async def test_delete_without_manage_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "MTDEL5")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc, claim_type="Keep me")
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.delete(
            _base(carrier.id, inc.id, claim.id), headers=_auth(test_token)
        )
        assert resp.status_code == 403
        assert await IncidentClaim.find(db, claim.id) is not None


# ---------------------------------------------------------------------------
# Attachment keys stay inside the carrier (ENG-1000)
# ---------------------------------------------------------------------------


class TestClaimAttachmentKeys:
    """An attachment's ``s3_key`` comes from the client and is presigned on read,
    so a key from another carrier's prefix was a read of that carrier's file."""

    @pytest.mark.asyncio
    async def test_create_with_another_carriers_key_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        carrier = await _carrier(db, "KEYCL01")
        other = await _carrier(db, "KEYCL02")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)

        resp = await client.post(
            f"{_base(carrier.id, inc.id, claim.id)}/events",
            json={
                "event_type": "internal_note",
                "body": "photos",
                "attachments": [
                    {
                        "filename": "a.jpg",
                        "mime_type": "image/jpeg",
                        "size_bytes": 1,
                        "s3_key": f"clients/{other.id}/incidents/9/attachments/a.jpg",
                    }
                ],
            },
            headers=_auth(admin_token),
        )

        assert resp.status_code == 400, resp.text
        events = (
            await db.exec(select(ClaimEvent).where(ClaimEvent.claim_id == claim.id))
        ).all()
        assert events == []

    @pytest.mark.asyncio
    async def test_create_with_the_carriers_own_key_is_signed(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token, _mock_s3
    ):
        carrier = await _carrier(db, "KEYCL03")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        key = f"clients/{carrier.id}/incidents/{inc.id}/attachments/a.jpg"

        resp = await client.post(
            f"{_base(carrier.id, inc.id, claim.id)}/events",
            json={
                "event_type": "internal_note",
                "body": "photos",
                "attachments": [
                    {
                        "filename": "a.jpg",
                        "mime_type": "image/jpeg",
                        "size_bytes": 1,
                        "s3_key": key,
                    }
                ],
            },
            headers=_auth(admin_token),
        )

        assert resp.status_code == 201, resp.text
        assert _mock_s3.get_presigned_download_url.call_args.args[0] == key

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "key",
        [
            "esign/agreements/0b8e/signed.pdf",
            "clients/{own}/../{other}/cdl.pdf",
            "pev/consent-docs/9/x.pdf",
        ],
    )
    async def test_create_with_a_key_outside_the_carriers_uploads_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token, key
    ):
        carrier = await _carrier(db, "KEYCL08")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)

        resp = await client.post(
            f"{_base(carrier.id, inc.id, claim.id)}/events",
            json={
                "event_type": "internal_note",
                "body": "photos",
                "attachments": [
                    {
                        "filename": "a.pdf",
                        "mime_type": "application/pdf",
                        "size_bytes": 1,
                        "s3_key": key.format(own=carrier.id, other=carrier.id + 1),
                    }
                ],
            },
            headers=_auth(admin_token),
        )

        assert resp.status_code == 400, resp.text

    @pytest.mark.asyncio
    async def test_a_stored_foreign_key_is_listed_without_a_link(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token, _mock_s3
    ):
        from fleetmule_core.models.incident import ClaimEventAttachment

        carrier = await _carrier(db, "KEYCL04")
        other = await _carrier(db, "KEYCL05")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        event = await _event(db, claim, admin_user)
        db.add(
            ClaimEventAttachment(
                event_id=event.id,
                filename="a.jpg",
                mime_type="image/jpeg",
                size_bytes=1,
                s3_key=f"clients/{other.id}/incidents/9/attachments/a.jpg",
            )
        )
        await db.flush()
        _mock_s3.get_presigned_download_url.return_value = "https://signed/x"

        resp = await client.get(
            f"{_base(carrier.id, inc.id, claim.id)}/events",
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        (listed,) = [e for e in resp.json() if e["id"] == event.id]
        (attachment,) = listed["attachments"]
        assert attachment["download_url"] is None
        _mock_s3.get_presigned_download_url.assert_not_called()

    @pytest.mark.asyncio
    async def test_update_with_another_carriers_key_keeps_the_old_attachments(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token
    ):
        from fleetmule_core.models.incident import ClaimEventAttachment

        carrier = await _carrier(db, "KEYCL06")
        other = await _carrier(db, "KEYCL07")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier)
        claim = await _claim(db, inc)
        event = await _event(db, claim, admin_user)
        own = f"clients/{carrier.id}/incidents/{inc.id}/attachments/a.jpg"
        db.add(
            ClaimEventAttachment(
                event_id=event.id,
                filename="a.jpg",
                mime_type="image/jpeg",
                size_bytes=1,
                s3_key=own,
            )
        )
        await db.flush()

        resp = await client.patch(
            f"{_base(carrier.id, inc.id, claim.id)}/events/{event.id}",
            json={
                "attachments": [
                    {
                        "filename": "b.jpg",
                        "mime_type": "image/jpeg",
                        "size_bytes": 1,
                        "s3_key": f"clients/{other.id}/incidents/9/attachments/b.jpg",
                    }
                ]
            },
            headers=_auth(admin_token),
        )

        assert resp.status_code == 400, resp.text
        rows = (
            await db.exec(
                select(ClaimEventAttachment).where(
                    ClaimEventAttachment.event_id == event.id
                )
            )
        ).all()
        assert [r.s3_key for r in rows] == [own]
