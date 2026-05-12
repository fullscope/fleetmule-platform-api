"""Integration tests for the compliance dispute + lawyer endpoints.

Covers the happy path (open → escalate → resolve), permission gates,
cross-tenant isolation, and the auto-task creation on escalation. The
escalation endpoint dispatches a UnifiedInbox notification via
``notify_lawyer_after_escalation``; in tests we stub the UC dispatcher
and stub the notify call itself so we don't need a full UnifiedInbox
setup (inbox provisioning, SMTP, Twilio) just to verify the escalate
state change.
"""

from datetime import date
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.dispute import Dispute, DisputeStatus, Lawyer
from fleetmule_core.models.fmcsa import (
    FmcsaInspection,
    FmcsaViolation,
    ViolationType,
)
from fleetmule_core.models.task import Task
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.api.deps import get_uc_dispatcher
from src.main import app

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _override_uc_dispatcher():
    """Stub the UC dispatcher so escalate endpoints don't fail on app.state lookup.

    The real dispatcher is wired in the FastAPI lifespan; tests don't run that.
    """
    mock_dispatcher = AsyncMock()
    mock_dispatcher.dispatch = AsyncMock()

    async def _override(request=None):
        return mock_dispatcher

    app.dependency_overrides[get_uc_dispatcher] = _override
    yield
    app.dependency_overrides.pop(get_uc_dispatcher, None)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _carrier(db: AsyncSession, usdot: str = "1234567") -> Client:
    c = Client(name="Test Carrier", usdot_number=usdot)
    await c.save(db)
    return c


async def _grant_owner(db: AsyncSession, user: User, carrier: Client) -> None:
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _grant_membership_only(db: AsyncSession, user: User, carrier: Client) -> None:
    """Carrier membership without carrier_owner role — gets 403 at perm check."""
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)


async def _violation(db: AsyncSession, carrier: Client) -> FmcsaViolation:
    insp = FmcsaInspection(
        client_id=carrier.id,
        carrier_usdot=carrier.usdot_number,
        report_number=f"RPT-{carrier.id}",
        inspection_date=date(2025, 1, 1),
    )
    await insp.save(db)
    v = FmcsaViolation(
        inspection_id=insp.id,
        violation_code="393.9A",
        violation_type=ViolationType.vehicle,
    )
    await v.save(db)
    return v


async def _lawyer(db: AsyncSession, carrier: Client, **kw) -> Lawyer:
    defaults = {
        "client_id": carrier.id,
        "name": "Jane Lawyer",
        "email": "jane@example.com",
        "phone": "+15555550100",
    }
    defaults.update(kw)
    lawyer = Lawyer(**defaults)
    await lawyer.save(db)
    return lawyer


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------------------
# Lawyers
# ---------------------------------------------------------------------------


class TestLawyersEndpoints:
    @pytest.mark.asyncio
    async def test_create_and_list_lawyer(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/lawyers",
            json={"name": "Sam Counsel", "email": "sam@firm.com"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 201, resp.text
        lawyer_id = resp.json()["id"]

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/lawyers",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200
        items = resp.json()["items"]
        assert any(item["id"] == lawyer_id for item in items)

    @pytest.mark.asyncio
    async def test_delete_lawyer_soft_deactivates(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)
        lawyer = await _lawyer(db, carrier)

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/compliance/lawyers/{lawyer.id}",
            headers=_auth(admin_token),
        )
        assert resp.status_code == 204

        await db.refresh(lawyer)
        assert lawyer.is_active is False


# ---------------------------------------------------------------------------
# Disputes lifecycle
# ---------------------------------------------------------------------------


class TestDisputeLifecycle:
    @pytest.mark.asyncio
    async def test_open_dispute_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={
                "summary": "Vehicle was not OOS at time of inspection.",
                "initial_note": "Need to pull dashcam footage.",
            },
            headers=_auth(admin_token),
        )
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["status"] == "open"
        assert body["violation_id"] == violation.id
        assert body["opened_by_user_id"] == admin_user.id

    @pytest.mark.asyncio
    async def test_open_dispute_rejects_cross_tenant_violation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        my_carrier = await _carrier(db, usdot="1111111")
        other_carrier = await _carrier(db, usdot="2222222")
        await _grant_owner(db, admin_user, my_carrier)
        other_violation = await _violation(db, other_carrier)

        resp = await client.post(
            f"/api/v1/carriers/{my_carrier.id}/compliance/violations/{other_violation.id}/disputes",
            json={"summary": "should fail"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_update_dispute_status_records_event(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}",
            json={"status": "under_review", "note": "Pulled records."},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "under_review"

        detail = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}",
            headers=_auth(admin_token),
        )
        events = detail.json()["events"]
        # opened + status_changed
        assert len(events) == 2
        assert events[-1]["event_type"] == "status_changed"

    @pytest.mark.asyncio
    async def test_escalate_creates_task_and_links_lawyer(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)
        lawyer = await _lawyer(db, carrier)

        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        # The notification path goes through UnifiedInbox and tries to
        # resolve a carrier inbox that doesn't exist in this test setup —
        # stub the notify call so the endpoint focuses on the state change.
        with patch(
            "src.api.v1.endpoints.compliance_disputes.notify_lawyer_after_escalation",
            new=AsyncMock(),
        ) as mock_notify:
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}/escalate",
                json={
                    "lawyer_id": lawyer.id,
                    "message_to_lawyer": "Please advise.",
                },
                headers=_auth(admin_token),
            )
            assert mock_notify.await_count == 1

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["status"] == "escalated"
        assert body["lawyer_id"] == lawyer.id
        assert body["escalated_by_user_id"] == admin_user.id

        # An auto-task should have been created and linked.
        task_result = await db.exec(
            select(Task).where(
                Task.client_id == carrier.id,
                Task.linked_entity_type == "dispute",
                Task.linked_entity_id == dispute_id,
            )
        )
        tasks = list(task_result.all())
        assert len(tasks) == 1
        assert tasks[0].assignee_id == admin_user.id
        assert tasks[0].module == "compliance"

    @pytest.mark.asyncio
    async def test_escalate_rejects_other_carriers_lawyer(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        my_carrier = await _carrier(db, usdot="1111111")
        other_carrier = await _carrier(db, usdot="2222222")
        await _grant_owner(db, admin_user, my_carrier)
        violation = await _violation(db, my_carrier)
        other_lawyer = await _lawyer(db, other_carrier, email="other@x.com")

        open_resp = await client.post(
            f"/api/v1/carriers/{my_carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        resp = await client.post(
            f"/api/v1/carriers/{my_carrier.id}/compliance/disputes/{dispute_id}/escalate",
            json={"lawyer_id": other_lawyer.id},
            headers=_auth(admin_token),
        )
        # Cross-tenant lawyer lookup → 404 at _get_lawyer_or_404
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_resolve_dispute_is_terminal(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}/resolve",
            json={"resolution": "removed", "notes": "FMCSA agreed."},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "resolved"
        assert resp.json()["resolution"] == "removed"

        # Subsequent resolve should 409.
        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}/resolve",
            json={"resolution": "upheld"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 409


# ---------------------------------------------------------------------------
# Permission gates
# ---------------------------------------------------------------------------


class TestDisputePermissions:
    @pytest.mark.asyncio
    async def test_list_disputes_requires_view_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """A user with only membership (no carrier role) should get 403."""
        carrier = await _carrier(db)
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes",
            headers=_auth(test_token),
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_escalate_requires_escalate_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        """Anonymous/no-role user cannot escalate even if dispute exists."""
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)
        lawyer = await _lawyer(db, carrier)

        # Admin opens the dispute.
        open_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )
        dispute_id = open_resp.json()["id"]

        # test_user has membership but no role.
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes/{dispute_id}/escalate",
            json={"lawyer_id": lawyer.id},
            headers=_auth(test_token),
        )
        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# DB sanity
# ---------------------------------------------------------------------------


class TestDisputeDbSanity:
    @pytest.mark.asyncio
    async def test_dispute_row_persists_with_expected_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db)
        await _grant_owner(db, admin_user, carrier)
        violation = await _violation(db, carrier)

        await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/violations/{violation.id}/disputes",
            json={"summary": "x"},
            headers=_auth(admin_token),
        )

        result = await db.exec(select(Dispute).where(Dispute.client_id == carrier.id))
        disputes = list(result.all())
        assert len(disputes) == 1
        assert disputes[0].status == DisputeStatus.open
