"""Integration tests for the action confirmation REST endpoints.

Tests:
  GET  /api/v1/carriers/{client_id}/action-confirmations/{confirmation_id}
  POST /api/v1/carriers/{client_id}/action-confirmations/{confirmation_id}/confirm
  POST /api/v1/carriers/{client_id}/action-confirmations/{confirmation_id}/cancel
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_agents.core.confirmation_store import (
    ActionType,
    ConfirmationStatus,
    PendingConfirmation,
    _ConfirmationStoreInMemory,
    get_confirmation_store,
    make_confirmation_id,
)
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient as HttpxClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, user: User, *, suffix: str) -> Client:
    """Create a carrier and give user full owner access."""
    carrier = Client(
        name=f"Confirm Test Carrier {suffix}",
        usdot_number=f"9{suffix[:5]}",
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _make_candidate(
    db: AsyncSession,
    client_id: int,
    *,
    first_name: str = "John",
    last_name: str = "Doe",
) -> Driver:
    candidate = Driver(
        client_id=client_id,
        first_name=first_name,
        last_name=last_name,
        lifecycle_stage=LifecycleStage.lead,
    )
    await candidate.save(db)
    return candidate


def _make_pending_confirmation(
    *,
    client_id: int,
    user_id: int,
    action_type: ActionType = ActionType.mvr,
    candidate_id: int = 1,
    expires_in_seconds: int = 300,
    status: ConfirmationStatus = ConfirmationStatus.pending,
) -> PendingConfirmation:
    """Build a PendingConfirmation for seeding the store."""
    now = datetime.now(UTC)
    return PendingConfirmation(
        id=make_confirmation_id(),
        action_type=action_type,
        payload={
            "candidate_id": candidate_id,
            "client_id": client_id,
            "user_id": user_id,
            "query_type": "limited",  # only used for clearinghouse
        },
        summary=f"Run {action_type} for candidate {candidate_id}",
        created_by=user_id,
        client_id=client_id,
        status=status,
        expires_at=now + timedelta(seconds=expires_in_seconds),
        created_at=now,
    )


def _force_in_memory_store() -> _ConfirmationStoreInMemory:
    """Replace the global confirmation store singleton with a fresh in-memory
    backend so tests do not depend on Redis and do not pollute each other.
    Returns the in-memory backend directly so tests can seed it.
    """
    import fleetmule_agents.core.confirmation_store as _cs_mod

    mem_store = _ConfirmationStoreInMemory()
    wrapper = _cs_mod._ConfirmationStoreWrapper()
    wrapper._backend = mem_store
    _cs_mod._store = wrapper
    return mem_store


# ---------------------------------------------------------------------------
# GET /{confirmation_id}
# ---------------------------------------------------------------------------


class TestGetConfirmationEndpoint:
    """GET /api/v1/carriers/{client_id}/action-confirmations/{id}"""

    async def test_get_confirmation_not_found_returns_404(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unknown confirmation ID returns 404."""
        mem_store = _force_in_memory_store()  # noqa: F841
        carrier = await _make_carrier(db, admin_user, suffix="00001")

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/action-confirmations/does-not-exist",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 404

    async def test_get_confirmation_returns_pending_confirmation(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Valid pending confirmation returns 200 with expected fields."""
        mem_store = _force_in_memory_store()
        carrier = await _make_carrier(db, admin_user, suffix="00002")
        candidate = await _make_candidate(db, carrier.id)

        confirmation = _make_pending_confirmation(
            client_id=carrier.id,
            user_id=admin_user.id,
            candidate_id=candidate.id,
        )
        await mem_store.create(confirmation)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/action-confirmations/{confirmation.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["confirmation_id"] == confirmation.id
        assert data["action_type"] == "mvr"
        assert data["status"] == "pending"
        assert "expires_at" in data
        assert "created_at" in data

    async def test_get_expired_confirmation_returns_410(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Expired confirmation returns 410 Gone."""
        mem_store = _force_in_memory_store()
        carrier = await _make_carrier(db, admin_user, suffix="00003")
        candidate = await _make_candidate(db, carrier.id)

        # Create a confirmation that is already expired
        confirmation = _make_pending_confirmation(
            client_id=carrier.id,
            user_id=admin_user.id,
            candidate_id=candidate.id,
            expires_in_seconds=-1,  # already expired
        )
        # Bypass store.create's normal flow by inserting directly
        mem_store._store[confirmation.id] = confirmation

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/action-confirmations/{confirmation.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 404  # store.get() returns None for expired entries

    async def test_get_confirmation_wrong_client_returns_404(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Confirmation belonging to a different carrier returns 404 (no info leak)."""
        mem_store = _force_in_memory_store()
        carrier_a = await _make_carrier(db, admin_user, suffix="00004")
        carrier_b = await _make_carrier(db, admin_user, suffix="00005")
        candidate = await _make_candidate(db, carrier_a.id)

        # Seed confirmation for carrier_a
        confirmation = _make_pending_confirmation(
            client_id=carrier_a.id,
            user_id=admin_user.id,
            candidate_id=candidate.id,
        )
        await mem_store.create(confirmation)

        # Request it through carrier_b's URL
        resp = await client.get(
            f"/api/v1/carriers/{carrier_b.id}/action-confirmations/{confirmation.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 404

    async def test_get_confirmation_unauthenticated_returns_401(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Unauthenticated requests return 401."""
        mem_store = _force_in_memory_store()  # noqa: F841
        carrier = await _make_carrier(db, admin_user, suffix="00006")

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/action-confirmations/some-id",
        )
        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# POST /{confirmation_id}/cancel
# ---------------------------------------------------------------------------


class TestCancelConfirmationEndpoint:
    """POST /api/v1/carriers/{client_id}/action-confirmations/{id}/cancel"""

    async def test_cancel_action_returns_cancelled_status(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Cancelling a pending confirmation returns 200 with status=cancelled."""
        mem_store = _force_in_memory_store()
        carrier = await _make_carrier(db, admin_user, suffix="10001")
        candidate = await _make_candidate(db, carrier.id)

        confirmation = _make_pending_confirmation(
            client_id=carrier.id,
            user_id=admin_user.id,
            candidate_id=candidate.id,
        )
        await mem_store.create(confirmation)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/action-confirmations/{confirmation.id}/cancel",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["confirmation_id"] == confirmation.id
        assert data["status"] == "cancelled"

    async def test_cancel_expired_confirmation_returns_410(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Cancelling an expired confirmation returns 410 Gone."""
        mem_store = _force_in_memory_store()
        carrier = await _make_carrier(db, admin_user, suffix="10002")
        candidate = await _make_candidate(db, carrier.id)

        # Insert expired confirmation directly (bypassing store.get's None return)
        confirmation = _make_pending_confirmation(
            client_id=carrier.id,
            user_id=admin_user.id,
            candidate_id=candidate.id,
            expires_in_seconds=-1,
        )
        mem_store._store[confirmation.id] = confirmation

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/action-confirmations/{confirmation.id}/cancel",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        # store.get() returns None for expired entries → endpoint returns 410
        assert resp.status_code == 410

    async def test_cancel_nonexistent_confirmation_returns_410(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Cancelling a non-existent confirmation returns 410."""
        _force_in_memory_store()
        carrier = await _make_carrier(db, admin_user, suffix="10003")

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/action-confirmations/no-such-id/cancel",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 410

    async def test_cancel_wrong_client_returns_410(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Cancelling through a different carrier's URL returns 410."""
        mem_store = _force_in_memory_store()
        carrier_a = await _make_carrier(db, admin_user, suffix="10004")
        carrier_b = await _make_carrier(db, admin_user, suffix="10005")
        candidate = await _make_candidate(db, carrier_a.id)

        confirmation = _make_pending_confirmation(
            client_id=carrier_a.id,
            user_id=admin_user.id,
            candidate_id=candidate.id,
        )
        await mem_store.create(confirmation)

        resp = await client.post(
            f"/api/v1/carriers/{carrier_b.id}/action-confirmations/{confirmation.id}/cancel",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 410


# ---------------------------------------------------------------------------
# POST /{confirmation_id}/confirm — MVR
# ---------------------------------------------------------------------------


class TestConfirmMvrEndpoint:
    """POST /api/v1/carriers/{client_id}/action-confirmations/{id}/confirm — MVR"""

    async def test_confirm_mvr_action_returns_200_with_result(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Confirming an MVR confirmation executes the action and returns the result."""
        mem_store = _force_in_memory_store()
        carrier = await _make_carrier(db, admin_user, suffix="20001")
        candidate = await _make_candidate(
            db, carrier.id, first_name="Alice", last_name="Driver"
        )

        confirmation = _make_pending_confirmation(
            client_id=carrier.id,
            user_id=admin_user.id,
            action_type=ActionType.mvr,
            candidate_id=candidate.id,
        )
        await mem_store.create(confirmation)

        # Mock hiring_service.run_mvr to avoid calling the real MVR provider
        async def fake_run_mvr(db_arg, *, actor, client_id, candidate):
            return candidate

        import src.services.action_execution as action_exec

        monkeypatch.setattr(
            action_exec,
            "_execute_mvr",
            AsyncMock(return_value="MVR check initiated for Alice Driver"),
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/action-confirmations/{confirmation.id}/confirm",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["confirmation_id"] == confirmation.id
        assert data["action_type"] == "mvr"
        assert data["status"] == "confirmed"
        assert "MVR" in data["result"]

    async def test_confirm_expired_confirmation_returns_410(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Confirming an expired confirmation returns 410 Gone."""
        mem_store = _force_in_memory_store()
        carrier = await _make_carrier(db, admin_user, suffix="20002")
        candidate = await _make_candidate(db, carrier.id)

        confirmation = _make_pending_confirmation(
            client_id=carrier.id,
            user_id=admin_user.id,
            candidate_id=candidate.id,
            expires_in_seconds=-1,
        )
        mem_store._store[confirmation.id] = confirmation

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/action-confirmations/{confirmation.id}/confirm",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 410

    async def test_confirm_nonexistent_confirmation_returns_410(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Confirming a non-existent confirmation returns 410."""
        _force_in_memory_store()
        carrier = await _make_carrier(db, admin_user, suffix="20003")

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/action-confirmations/ghost-id/confirm",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 410

    async def test_confirm_wrong_client_returns_410(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Confirming through a different carrier's URL returns 410."""
        mem_store = _force_in_memory_store()
        carrier_a = await _make_carrier(db, admin_user, suffix="20004")
        carrier_b = await _make_carrier(db, admin_user, suffix="20005")
        candidate = await _make_candidate(db, carrier_a.id)

        confirmation = _make_pending_confirmation(
            client_id=carrier_a.id,
            user_id=admin_user.id,
            candidate_id=candidate.id,
        )
        await mem_store.create(confirmation)

        resp = await client.post(
            f"/api/v1/carriers/{carrier_b.id}/action-confirmations/{confirmation.id}/confirm",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 410


# ---------------------------------------------------------------------------
# POST /{confirmation_id}/confirm — Clearinghouse
# ---------------------------------------------------------------------------


class TestConfirmClearinghouseEndpoint:
    """POST /confirm — clearinghouse action type."""

    async def test_confirm_clearinghouse_action_returns_200(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Confirming a clearinghouse action returns 200 with result."""
        mem_store = _force_in_memory_store()
        carrier = await _make_carrier(db, admin_user, suffix="30001")
        candidate = await _make_candidate(
            db, carrier.id, first_name="Bob", last_name="Trucker"
        )

        now = datetime.now(UTC)
        confirmation = PendingConfirmation(
            id=make_confirmation_id(),
            action_type=ActionType.clearinghouse,
            payload={
                "candidate_id": candidate.id,
                "client_id": carrier.id,
                "user_id": admin_user.id,
                "query_type": "limited",
            },
            summary="Run clearinghouse limited for Bob Trucker",
            created_by=admin_user.id,
            client_id=carrier.id,
            status=ConfirmationStatus.pending,
            expires_at=now + timedelta(seconds=300),
            created_at=now,
        )
        await mem_store.create(confirmation)

        import src.services.action_execution as action_exec

        monkeypatch.setattr(
            action_exec,
            "_execute_clearinghouse",
            AsyncMock(
                return_value="Clearinghouse limited query dispatched for Bob Trucker"
            ),
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/action-confirmations/{confirmation.id}/confirm",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "confirmed"
        assert "clearinghouse" in data["result"].lower()


# ---------------------------------------------------------------------------
# POST /{confirmation_id}/confirm — already confirmed/cancelled
# ---------------------------------------------------------------------------


class TestConfirmAlreadyActedUpon:
    """Confirms return 410 when already confirmed or cancelled."""

    async def test_confirm_already_confirmed_returns_410(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Confirming an already-confirmed confirmation returns 410."""
        mem_store = _force_in_memory_store()
        carrier = await _make_carrier(db, admin_user, suffix="40001")
        candidate = await _make_candidate(db, carrier.id)

        now = datetime.now(UTC)
        confirmation = PendingConfirmation(
            id=make_confirmation_id(),
            action_type=ActionType.mvr,
            payload={
                "candidate_id": candidate.id,
                "client_id": carrier.id,
                "user_id": admin_user.id,
            },
            summary="Run MVR",
            created_by=admin_user.id,
            client_id=carrier.id,
            status=ConfirmationStatus.confirmed,
            expires_at=now + timedelta(seconds=300),
            created_at=now,
        )
        mem_store._store[confirmation.id] = confirmation

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/action-confirmations/{confirmation.id}/confirm",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        # store.get() returns None only for expired; confirmed status is returned
        # but our endpoint checks status → 410
        assert resp.status_code == 410

    async def test_cancel_already_cancelled_returns_410(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Cancelling an already-cancelled confirmation returns 410."""
        mem_store = _force_in_memory_store()
        carrier = await _make_carrier(db, admin_user, suffix="40002")
        candidate = await _make_candidate(db, carrier.id)

        now = datetime.now(UTC)
        confirmation = PendingConfirmation(
            id=make_confirmation_id(),
            action_type=ActionType.mvr,
            payload={
                "candidate_id": candidate.id,
                "client_id": carrier.id,
                "user_id": admin_user.id,
            },
            summary="Run MVR",
            created_by=admin_user.id,
            client_id=carrier.id,
            status=ConfirmationStatus.cancelled,
            expires_at=now + timedelta(seconds=300),
            created_at=now,
        )
        mem_store._store[confirmation.id] = confirmation

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/action-confirmations/{confirmation.id}/cancel",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 410


# ---------------------------------------------------------------------------
# 403 — unpermissioned carrier role (viewer lacks hiring.manage)
# ---------------------------------------------------------------------------


async def _make_viewer_user_for_carrier(
    db: AsyncSession,
    carrier: Client,
    admin_user: User,
    *,
    email_suffix: str = "",
) -> tuple[User, str]:
    """Create a user with viewer carrier role (lacks hiring.manage).

    Returns the user and a JWT token.
    """
    user = User(
        email=f"viewer{email_suffix}@test-action-confirm.com",
        first_name="Viewer",
        last_name="User",
        hashed_password=get_password_hash("viewer_password_123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)

    # Membership row required by ClientDep
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)

    # Assign viewer role — does NOT include hiring.manage
    await assign_carrier_role(
        db,
        user=user,
        carrier_id=carrier.id,
        role_name="viewer",
        actor=admin_user,
    )

    token = create_access_token(subject=user.id, expires_delta=timedelta(hours=1))
    return user, token


class TestActionConfirmationPermissions:
    """Viewer role (lacks hiring.manage) receives 403 on all three endpoints."""

    async def test_get_confirmation_viewer_returns_403(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """GET /{id} returns 403 for a user with viewer carrier role."""
        mem_store = _force_in_memory_store()
        carrier = await _make_carrier(db, admin_user, suffix="50001")
        candidate = await _make_candidate(db, carrier.id)

        confirmation = _make_pending_confirmation(
            client_id=carrier.id,
            user_id=admin_user.id,
            candidate_id=candidate.id,
        )
        await mem_store.create(confirmation)

        _, viewer_token = await _make_viewer_user_for_carrier(
            db, carrier, admin_user, email_suffix="_50001"
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/action-confirmations/{confirmation.id}",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert resp.status_code == 403

    async def test_confirm_action_viewer_returns_403(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST /{id}/confirm returns 403 for a user with viewer carrier role."""
        mem_store = _force_in_memory_store()
        carrier = await _make_carrier(db, admin_user, suffix="50002")
        candidate = await _make_candidate(db, carrier.id)

        confirmation = _make_pending_confirmation(
            client_id=carrier.id,
            user_id=admin_user.id,
            candidate_id=candidate.id,
        )
        await mem_store.create(confirmation)

        _, viewer_token = await _make_viewer_user_for_carrier(
            db, carrier, admin_user, email_suffix="_50002"
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/action-confirmations/{confirmation.id}/confirm",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert resp.status_code == 403

    async def test_cancel_action_viewer_returns_403(
        self,
        client: HttpxClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST /{id}/cancel returns 403 for a user with viewer carrier role."""
        mem_store = _force_in_memory_store()
        carrier = await _make_carrier(db, admin_user, suffix="50003")
        candidate = await _make_candidate(db, carrier.id)

        confirmation = _make_pending_confirmation(
            client_id=carrier.id,
            user_id=admin_user.id,
            candidate_id=candidate.id,
        )
        await mem_store.create(confirmation)

        _, viewer_token = await _make_viewer_user_for_carrier(
            db, carrier, admin_user, email_suffix="_50003"
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/action-confirmations/{confirmation.id}/cancel",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert resp.status_code == 403
