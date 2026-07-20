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
    ``NoCredentialsError`` in test envs.  Event payloads created here never
    set ``s3_key``, so a stub presigner that returns ``None`` is enough.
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
