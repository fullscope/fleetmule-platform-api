"""
Integration tests for the carrier onboarding state endpoints.

Covers:
  GET  /api/v1/carriers/{client_id}/onboarding
  POST /api/v1/carriers/{client_id}/onboarding/complete-step
  POST /api/v1/carriers/{client_id}/onboarding/skip-step

Also covers Bug #6 fix: activity log entries for onboarding steps record the
actual step name (e.g. "connect_carrier") not the row ID of the state record.
"""

import pytest
from fleetmule_core.models.audit_log import AuditLog
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.onboarding import CarrierOnboardingState, OnboardingStep
from fleetmule_core.models.subscription import CarrierSubscription, SubscriptionStatus
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from tests.conftest import give_carrier_access

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def carrier(db: AsyncSession) -> Client:
    c = Client(name="Test Carrier", usdot_number="1234567", mc_number="MC-12345")
    await c.save(db)
    return c


@pytest.fixture
async def carrier_token(test_user: User, carrier: Client, db: AsyncSession) -> str:
    """Token for test_user who has carrier_owner role on the test carrier."""
    await give_carrier_access(db, test_user, carrier)
    from datetime import timedelta

    from src.core.security import create_access_token

    return create_access_token(
        token_version=0, subject=test_user.id, expires_delta=timedelta(hours=24)
    )


# ---------------------------------------------------------------------------
# TestGetOnboardingState
# ---------------------------------------------------------------------------


class TestGetOnboardingState:
    """Tests for GET /api/v1/carriers/{client_id}/onboarding"""

    @pytest.mark.asyncio
    async def test_get_creates_state_if_not_exists(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
    ):
        """First GET creates a new onboarding state record."""
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/onboarding",
            headers={"Authorization": f"Bearer {carrier_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["client_id"] == carrier.id
        assert data["completed_steps"] == []
        assert data["skipped_steps"] == []
        assert data["is_complete"] is False
        assert len(data["remaining_steps"]) == 8  # all 8 steps pending

    @pytest.mark.asyncio
    async def test_get_idempotent(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
    ):
        """Two consecutive GETs return the same state without creating duplicates."""
        r1 = await client.get(
            f"/api/v1/carriers/{carrier.id}/onboarding",
            headers={"Authorization": f"Bearer {carrier_token}"},
        )
        r2 = await client.get(
            f"/api/v1/carriers/{carrier.id}/onboarding",
            headers={"Authorization": f"Bearer {carrier_token}"},
        )

        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r1.json()["id"] == r2.json()["id"]

    @pytest.mark.asyncio
    async def test_get_requires_auth(
        self,
        client: AsyncClient,
        carrier: Client,
    ):
        """No token → 401."""
        response = await client.get(f"/api/v1/carriers/{carrier.id}/onboarding")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_get_requires_carrier_access(
        self,
        client: AsyncClient,
        carrier: Client,
        test_token: str,
    ):
        """User without carrier access → 403 or 404."""
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/onboarding",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code in (403, 404)

    @pytest.mark.asyncio
    async def test_select_plan_dropped_when_subscription_disabled(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
        monkeypatch,
    ):
        """With APP_SUBSCRIPTION_ENABLED off, select_plan is not a required step.

        The subscription checkout that drives ``select_plan`` 404s when the
        feature is disabled, so onboarding must not list it as remaining (which
        would deadlock completion).
        """
        import src.settings as settings_module

        real_settings = settings_module.get_settings()
        monkeypatch.setattr(real_settings, "SUBSCRIPTION_ENABLED", False)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/onboarding",
            headers={"Authorization": f"Bearer {carrier_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "select_plan" not in data["remaining_steps"]
        assert len(data["remaining_steps"]) == 7  # 8 steps minus select_plan


# ---------------------------------------------------------------------------
# TestSelectPlanReconcile
# ---------------------------------------------------------------------------


class TestSelectPlanReconcile:
    """GET self-heals a ``select_plan`` step completed without subscribing.

    A since-fixed UI bug let the onboarding "Choose plan" button mark
    ``select_plan`` complete without ever running Checkout.  On read, the step is
    reopened for this carrier's billing owner when they have no live
    subscription, and left completed when they do.
    """

    @pytest.mark.asyncio
    async def test_reopens_when_owner_not_subscribed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        carrier: Client,
        carrier_token: str,
    ):
        """select_plan marked done + no subscription → reopened on read."""
        state = CarrierOnboardingState(
            client_id=carrier.id,
            completed_steps=["connect_carrier", "select_plan"],
            skipped_steps=[],
            current_step="setup_paperwork",
        )
        await state.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/onboarding",
            headers={"Authorization": f"Bearer {carrier_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "select_plan" not in data["completed_steps"]
        assert "select_plan" in data["remaining_steps"]
        # Reopened step is the next one to act on.
        assert data["current_step"] == "select_plan"

    @pytest.mark.asyncio
    async def test_keeps_completed_when_owner_subscribed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        carrier: Client,
        carrier_token: str,
        test_user: User,
    ):
        """An active subscription keeps select_plan legitimately completed."""
        sub = CarrierSubscription(
            user_id=test_user.id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_active",
        )
        await sub.save(db)
        state = CarrierOnboardingState(
            client_id=carrier.id,
            completed_steps=["connect_carrier", "select_plan"],
            skipped_steps=[],
            current_step="setup_paperwork",
        )
        await state.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/onboarding",
            headers={"Authorization": f"Bearer {carrier_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "select_plan" in data["completed_steps"]
        assert "select_plan" not in data["remaining_steps"]

    @pytest.mark.asyncio
    async def test_reopen_marks_onboarding_incomplete_again(
        self,
        client: AsyncClient,
        db: AsyncSession,
        carrier: Client,
        carrier_token: str,
    ):
        """Reopening a step on a fully-'complete' record clears completed_at."""
        from datetime import UTC, datetime

        all_steps = [s.value for s in OnboardingStep]
        state = CarrierOnboardingState(
            client_id=carrier.id,
            completed_steps=all_steps,
            skipped_steps=[],
            current_step=None,
            completed_at=datetime.now(UTC),
        )
        await state.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/onboarding",
            headers={"Authorization": f"Bearer {carrier_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_complete"] is False
        assert data["current_step"] == "select_plan"
        assert "select_plan" in data["remaining_steps"]


# ---------------------------------------------------------------------------
# TestCompleteOnboardingStep
# ---------------------------------------------------------------------------


class TestCompleteOnboardingStep:
    """Tests for POST /api/v1/carriers/{client_id}/onboarding/complete-step"""

    @pytest.mark.asyncio
    async def test_complete_step(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
    ):
        """Completing a step adds it to completed_steps."""
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/onboarding/complete-step",
            json={"step": "connect_carrier"},
            headers={"Authorization": f"Bearer {carrier_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "connect_carrier" in data["completed_steps"]
        assert "connect_carrier" not in data["remaining_steps"]

    @pytest.mark.asyncio
    async def test_complete_step_advances_current_step(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
    ):
        """After completing the first step, current_step advances to the second."""
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/onboarding/complete-step",
            json={"step": "connect_carrier"},
            headers={"Authorization": f"Bearer {carrier_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["current_step"] == "select_plan"

    @pytest.mark.asyncio
    async def test_complete_step_idempotent(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
    ):
        """Completing the same step twice is a no-op."""
        for _ in range(2):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/onboarding/complete-step",
                json={"step": "connect_carrier"},
                headers={"Authorization": f"Bearer {carrier_token}"},
            )
            assert response.status_code == 200

        data = response.json()
        assert data["completed_steps"].count("connect_carrier") == 1

    @pytest.mark.asyncio
    async def test_complete_step_removes_from_skipped(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
    ):
        """Completing a previously skipped step removes it from skipped_steps."""
        # First skip it
        await client.post(
            f"/api/v1/carriers/{carrier.id}/onboarding/skip-step",
            json={"step": "add_payment"},
            headers={"Authorization": f"Bearer {carrier_token}"},
        )

        # Then complete it
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/onboarding/complete-step",
            json={"step": "add_payment"},
            headers={"Authorization": f"Bearer {carrier_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "add_payment" in data["completed_steps"]
        assert "add_payment" not in data["skipped_steps"]

    @pytest.mark.asyncio
    async def test_complete_invalid_step_returns_400(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
    ):
        """Invalid step name → 400."""
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/onboarding/complete-step",
            json={"step": "nonexistent_step"},
            headers={"Authorization": f"Bearer {carrier_token}"},
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_all_steps_complete_sets_completed_at(
        self,
        client: AsyncClient,
        db: AsyncSession,
        carrier: Client,
        carrier_token: str,
        test_user: User,
    ):
        """Completing all steps sets completed_at and is_complete=True."""
        # A completed select_plan is only honored on read when the owner is
        # actually subscribed (GET reopens it otherwise), so give them a live
        # subscription — the realistic "fully onboarded" state.
        sub = CarrierSubscription(
            user_id=test_user.id,
            status=SubscriptionStatus.active,
            stripe_subscription_id="sub_active",
        )
        await sub.save(db)
        steps = [
            "connect_carrier",
            "select_plan",
            "setup_paperwork",
            "connect_messaging",
            "enable_screening",
            "invite_team",
            "add_payment",
            "add_drivers",
        ]
        for step in steps:
            await client.post(
                f"/api/v1/carriers/{carrier.id}/onboarding/complete-step",
                json={"step": step},
                headers={"Authorization": f"Bearer {carrier_token}"},
            )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/onboarding",
            headers={"Authorization": f"Bearer {carrier_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_complete"] is True
        assert data["completed_at"] is not None
        assert data["remaining_steps"] == []


# ---------------------------------------------------------------------------
# TestSkipOnboardingStep
# ---------------------------------------------------------------------------


class TestSkipOnboardingStep:
    """Tests for POST /api/v1/carriers/{client_id}/onboarding/skip-step"""

    @pytest.mark.asyncio
    async def test_skip_step(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
    ):
        """Skipping a step adds it to skipped_steps."""
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/onboarding/skip-step",
            json={"step": "add_payment"},
            headers={"Authorization": f"Bearer {carrier_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "add_payment" in data["skipped_steps"]
        assert "add_payment" not in data["remaining_steps"]

    @pytest.mark.asyncio
    async def test_skip_step_idempotent(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
    ):
        """Skipping the same step twice is a no-op."""
        for _ in range(2):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/onboarding/skip-step",
                json={"step": "add_payment"},
                headers={"Authorization": f"Bearer {carrier_token}"},
            )
            assert response.status_code == 200

        data = response.json()
        assert data["skipped_steps"].count("add_payment") == 1

    @pytest.mark.asyncio
    async def test_skip_invalid_step_returns_400(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
    ):
        """Invalid step name → 400."""
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/onboarding/skip-step",
            json={"step": "bogus"},
            headers={"Authorization": f"Bearer {carrier_token}"},
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_skip_all_sets_completed_at(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
    ):
        """Skipping all steps also sets completed_at and is_complete=True."""
        steps = [
            "connect_carrier",
            "select_plan",
            "setup_paperwork",
            "connect_messaging",
            "enable_screening",
            "invite_team",
            "add_payment",
            "add_drivers",
        ]
        for step in steps:
            await client.post(
                f"/api/v1/carriers/{carrier.id}/onboarding/skip-step",
                json={"step": step},
                headers={"Authorization": f"Bearer {carrier_token}"},
            )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/onboarding",
            headers={"Authorization": f"Bearer {carrier_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_complete"] is True
        assert data["completed_at"] is not None

    @pytest.mark.asyncio
    async def test_skip_step_requires_auth(
        self,
        client: AsyncClient,
        carrier: Client,
    ):
        """No JWT → 401 Unauthorized."""
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/onboarding/skip-step",
            json={"step": "add_payment"},
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_skip_step_requires_carrier_access(
        self,
        client: AsyncClient,
        carrier: Client,
        test_token: str,
    ):
        """User without carrier membership → 403 or 404 (no permission bypass)."""
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/onboarding/skip-step",
            json={"step": "add_payment"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code in (403, 404)

    @pytest.mark.asyncio
    async def test_skip_step_advances_current_step(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
    ):
        """After skipping the first step, current_step advances to the second."""
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/onboarding/skip-step",
            json={"step": "connect_carrier"},
            headers={"Authorization": f"Bearer {carrier_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        # connect_carrier is skipped, so current_step should advance
        assert data["current_step"] == "select_plan"
        assert "connect_carrier" in data["skipped_steps"]
        assert "connect_carrier" not in data["remaining_steps"]

    @pytest.mark.asyncio
    async def test_skip_step_returns_onboarding_state_shape(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
    ):
        """skip-step returns the same OnboardingStateRead shape as other endpoints."""
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/onboarding/skip-step",
            json={"step": "add_payment"},
            headers={"Authorization": f"Bearer {carrier_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        # Verify all OnboardingStateRead fields present
        required_fields = [
            "id",
            "client_id",
            "completed_steps",
            "skipped_steps",
            "current_step",
            "is_complete",
            "remaining_steps",
        ]
        for field in required_fields:
            assert field in data, f"Missing field: {field}"
        assert data["client_id"] == carrier.id


# ---------------------------------------------------------------------------
# TestOnboardingActivityLog — Bug #6 regression tests
# ---------------------------------------------------------------------------


class TestOnboardingActivityLog:
    """Verify that complete-step and skip-step write audit entries with the
    actual step name (not the onboarding state row ID) — Bug #6 fix."""

    @pytest.mark.asyncio
    async def test_complete_step_audit_records_step_name(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
        db: AsyncSession,
    ):
        """complete-step writes an AuditLog entry whose target_id is the step name."""
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/onboarding/complete-step",
            json={"step": "connect_carrier"},
            headers={"Authorization": f"Bearer {carrier_token}"},
        )
        assert response.status_code == 200

        result = await db.execute(
            select(AuditLog).where(
                AuditLog.action == "onboarding_step.completed",
                AuditLog.client_id == carrier.id,
            )
        )
        entry = result.scalars().first()
        assert entry is not None, "Expected an AuditLog entry for the completed step"
        assert entry.target_type == "onboarding_step"
        assert entry.target_id == "connect_carrier", (
            f"target_id should be the step name 'connect_carrier', got '{entry.target_id}'"
        )

    @pytest.mark.asyncio
    async def test_skip_step_audit_records_step_name(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
        db: AsyncSession,
    ):
        """skip-step writes an AuditLog entry whose target_id is the step name."""
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/onboarding/skip-step",
            json={"step": "add_payment"},
            headers={"Authorization": f"Bearer {carrier_token}"},
        )
        assert response.status_code == 200

        result = await db.execute(
            select(AuditLog).where(
                AuditLog.action == "onboarding_step.skipped",
                AuditLog.client_id == carrier.id,
            )
        )
        entry = result.scalars().first()
        assert entry is not None, "Expected an AuditLog entry for the skipped step"
        assert entry.target_type == "onboarding_step"
        assert entry.target_id == "add_payment", (
            f"target_id should be the step name 'add_payment', got '{entry.target_id}'"
        )

    @pytest.mark.asyncio
    async def test_each_step_gets_distinct_audit_entry(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
        db: AsyncSession,
    ):
        """Different steps produce audit entries with distinct target_ids (not all step #5)."""
        steps_to_complete = ["connect_carrier", "setup_paperwork"]
        for step in steps_to_complete:
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/onboarding/complete-step",
                json={"step": step},
                headers={"Authorization": f"Bearer {carrier_token}"},
            )
            assert resp.status_code == 200

        result = await db.execute(
            select(AuditLog).where(
                AuditLog.action == "onboarding_step.completed",
                AuditLog.client_id == carrier.id,
            )
        )
        entries = list(result.scalars().all())
        assert len(entries) == 2
        recorded_ids = {e.target_id for e in entries}
        assert recorded_ids == {"connect_carrier", "setup_paperwork"}, (
            f"Expected step names as target_ids, got: {recorded_ids}"
        )
