"""
Integration tests for the carrier onboarding state endpoints.

Covers:
  GET  /api/v1/carriers/{client_id}/onboarding
  POST /api/v1/carriers/{client_id}/onboarding/complete-step
  POST /api/v1/carriers/{client_id}/onboarding/skip-step

Also covers Bug #6 fix: activity log entries for onboarding steps record the
actual step name (e.g. "connect_carrier") not the row ID of the state record.
"""

from unittest.mock import patch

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


# ---------------------------------------------------------------------------
# ENG-1033: who may write steps, collisions, and one commit per change
# ---------------------------------------------------------------------------


async def _member_token(db: AsyncSession, carrier: Client, role_name: str) -> str:
    """A token for a new user holding only *role_name* at *carrier*."""
    from datetime import timedelta

    from fleetmule_core.models.carrier_role import CarrierRole
    from fleetmule_core.models.user_carrier_role import UserCarrierRole

    from src.core.security import create_access_token

    user = User(email=f"{role_name}-onboarding@example.com", first_name="M")
    db.add(user)
    await db.flush()
    role = (
        await db.exec(
            select(CarrierRole).where(
                CarrierRole.name == role_name, CarrierRole.carrier_id.is_(None)
            )
        )
    ).one()
    db.add(
        UserCarrierRole(user_id=user.id, carrier_id=carrier.id, carrier_role_id=role.id)
    )
    await db.commit()
    return create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
    )


class TestOnlyManagersRecordSteps:
    """Onboarding steps are the carrier's setup; recording one takes
    ``settings.manage``, which viewer and recruiter do not hold."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("role_name", ["viewer", "recruiter"])
    @pytest.mark.parametrize("action", ["complete-step", "skip-step"])
    async def test_a_member_without_settings_manage_is_refused(
        self,
        client: AsyncClient,
        carrier: Client,
        db: AsyncSession,
        role_name: str,
        action: str,
    ):
        token = await _member_token(db, carrier, role_name)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/onboarding/{action}",
            json={"step": "connect_carrier"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 403, response.text
        rows = (
            await db.exec(
                select(CarrierOnboardingState).where(
                    CarrierOnboardingState.client_id == carrier.id
                )
            )
        ).all()
        assert rows == []


class TestTwoFirstReadsAtOnce:
    @pytest.mark.asyncio
    async def test_the_second_reads_the_row_the_first_wrote(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
        db: AsyncSession,
    ):
        """The other request's row exists by the time this one inserts: the
        insert collides, and the answer is that row rather than a 500."""
        from src.services import onboarding_state as endpoint

        db.add(
            CarrierOnboardingState(
                client_id=carrier.id,
                completed_steps=["connect_carrier"],
                skipped_steps=[],
            )
        )
        await db.commit()
        real = endpoint.find_state
        calls: list[bool] = []

        async def first_misses(session, client_id, *, lock):
            calls.append(lock)
            if len(calls) == 1:
                return None
            return await real(session, client_id, lock=lock)

        with patch.object(endpoint, "find_state", first_misses):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/onboarding",
                headers={"Authorization": f"Bearer {carrier_token}"},
            )

        assert response.status_code == 200, response.text
        assert response.json()["completed_steps"] == ["connect_carrier"]
        assert len(calls) == 2


class TestAStepAndItsAuditCommitTogether:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["complete-step", "skip-step"])
    async def test_one_commit_carries_both(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
        db: AsyncSession,
        action: str,
    ):
        """A step committed before its audit row reached the caller as a 500
        over a saved change when the audit write failed."""
        await client.get(
            f"/api/v1/carriers/{carrier.id}/onboarding",
            headers={"Authorization": f"Bearer {carrier_token}"},
        )
        real_commit = db.commit
        commits = 0

        async def counting_commit():
            nonlocal commits
            commits += 1
            await real_commit()

        with patch.object(db, "commit", counting_commit):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/onboarding/{action}",
                json={"step": "connect_carrier"},
                headers={"Authorization": f"Bearer {carrier_token}"},
            )

        assert response.status_code == 200, response.text
        assert commits == 1
        audit = (
            await db.exec(select(AuditLog).where(AuditLog.client_id == carrier.id))
        ).all()
        assert len(audit) == 1


class TestStepWritesHoldTheRow:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("action", ["complete-step", "skip-step"])
    async def test_the_lists_are_read_under_the_row_lock(
        self,
        client: AsyncClient,
        carrier: Client,
        carrier_token: str,
        action: str,
    ):
        """Two steps recorded at once each read the lists and wrote them back;
        the second write dropped the first step. SQLite cannot show the race,
        so this pins that the read the write is built on is the locked one."""
        from src.services import onboarding_state as endpoint

        real = endpoint.find_state
        locks: list[bool] = []

        async def spy(session, client_id, *, lock):
            locks.append(lock)
            return await real(session, client_id, lock=lock)

        with patch.object(endpoint, "find_state", spy):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/onboarding/{action}",
                json={"step": "connect_carrier"},
                headers={"Authorization": f"Bearer {carrier_token}"},
            )

        assert response.status_code == 200, response.text
        assert locks and all(locks)


class TestWebhookStepWriteHoldsTheRow:
    @pytest.mark.asyncio
    async def test_the_lists_are_read_under_the_row_lock(
        self, db: AsyncSession, carrier: Client
    ):
        """Same pin as the endpoints: the webhook's read is the locked one."""
        from src.services import onboarding_state
        from src.services.subscription_webhook import _complete_onboarding_step

        real = onboarding_state.find_state
        locks: list[bool] = []

        async def spy(session, client_id, *, lock):
            locks.append(lock)
            return await real(session, client_id, lock=lock)

        with patch.object(onboarding_state, "find_state", spy):
            await _complete_onboarding_step(db, carrier.id, OnboardingStep.select_plan)

        assert locks and all(locks)

    @pytest.mark.asyncio
    async def test_a_step_recorded_after_the_first_read_is_kept(
        self, db: AsyncSession, carrier: Client
    ):
        """The webhook's session had read the row; another request then committed
        connect_carrier. The write is built from the row as it stands, not from
        the copy read earlier, so the step survives."""
        from sqlalchemy import update

        from src.services.subscription_webhook import _complete_onboarding_step

        carrier_id = carrier.id
        db.add(
            CarrierOnboardingState(
                client_id=carrier_id, completed_steps=[], skipped_steps=[]
            )
        )
        await db.commit()
        stale = (
            await db.exec(
                select(CarrierOnboardingState).where(
                    CarrierOnboardingState.client_id == carrier_id
                )
            )
        ).one()
        assert stale.completed_steps == []
        # The other request's committed write, behind this session's back.
        await db.execute(
            update(CarrierOnboardingState)
            .where(CarrierOnboardingState.client_id == carrier_id)
            .values(completed_steps=["connect_carrier"])
            .execution_options(synchronize_session=False)
        )

        await _complete_onboarding_step(db, carrier_id, OnboardingStep.select_plan)

        state = (
            await db.exec(
                select(CarrierOnboardingState).where(
                    CarrierOnboardingState.client_id == carrier_id
                )
            )
        ).one()
        assert sorted(state.completed_steps) == ["connect_carrier", "select_plan"]

    @pytest.mark.asyncio
    async def test_the_first_insert_losing_the_race_reads_the_winners_row(
        self, db: AsyncSession, carrier: Client
    ):
        """The other request's row exists by the time the webhook inserts: the
        collision is absorbed, the winner's step is kept, and the session is
        still usable."""
        from src.services import onboarding_state
        from src.services.subscription_webhook import _complete_onboarding_step

        db.add(
            CarrierOnboardingState(
                client_id=carrier.id,
                completed_steps=["connect_carrier"],
                skipped_steps=[],
            )
        )
        await db.commit()
        real = onboarding_state.find_state
        calls = 0

        async def first_misses(session, client_id, *, lock):
            nonlocal calls
            calls += 1
            if calls == 1:
                return None
            return await real(session, client_id, lock=lock)

        with patch.object(onboarding_state, "find_state", first_misses):
            await _complete_onboarding_step(db, carrier.id, OnboardingStep.select_plan)

        assert calls == 2
        state = (
            await db.exec(
                select(CarrierOnboardingState).where(
                    CarrierOnboardingState.client_id == carrier.id
                )
            )
        ).one()
        assert sorted(state.completed_steps) == ["connect_carrier", "select_plan"]

    @pytest.mark.asyncio
    async def test_no_row_yet_creates_one_with_the_step(
        self, db: AsyncSession, carrier: Client
    ):
        from src.services.subscription_webhook import _complete_onboarding_step

        await _complete_onboarding_step(db, carrier.id, OnboardingStep.select_plan)

        state = (
            await db.exec(
                select(CarrierOnboardingState).where(
                    CarrierOnboardingState.client_id == carrier.id
                )
            )
        ).one()
        assert state.completed_steps == ["select_plan"]


class TestCancellationReopensThePlanStep:
    @pytest.mark.asyncio
    async def test_reopens_select_plan_and_keeps_the_other_steps(
        self, db: AsyncSession, test_user: User, carrier: Client
    ):
        from src.services.subscription_billing import _reopen_select_plan_onboarding

        await give_carrier_access(db, test_user, carrier)
        db.add(
            CarrierOnboardingState(
                client_id=carrier.id,
                completed_steps=["connect_carrier", "select_plan"],
                skipped_steps=[],
            )
        )
        await db.commit()

        await _reopen_select_plan_onboarding(db, test_user.id)

        state = (
            await db.exec(
                select(CarrierOnboardingState).where(
                    CarrierOnboardingState.client_id == carrier.id
                )
            )
        ).one()
        assert state.completed_steps == ["connect_carrier"]
        assert state.completed_at is None

    @pytest.mark.asyncio
    async def test_a_failed_reopen_leaves_the_cancellation_whole(
        self, db: AsyncSession, test_user: User, carrier: Client
    ):
        """A database error in the reopen used to poison the session: the
        refund row after it failed, and both admin cancel routes read the
        subscription after the cancel. Now only the reopen is undone."""
        from unittest.mock import MagicMock

        from src.services import subscription_billing

        await give_carrier_access(db, test_user, carrier)
        sub = CarrierSubscription(
            user_id=test_user.id, status=SubscriptionStatus.active
        )
        db.add(sub)
        db.add(
            CarrierOnboardingState(
                client_id=carrier.id, completed_steps=["select_plan"], skipped_steps=[]
            )
        )
        await db.commit()

        async def owner_lookup_fails(session, user_id):
            # A statement failing in the database, not a Python error: a second
            # onboarding row for the same carrier breaks its unique key.
            session.add(
                CarrierOnboardingState(
                    client_id=carrier.id, completed_steps=[], skipped_steps=[]
                )
            )
            await session.flush()

        with (
            patch.object(subscription_billing, "get_stripe_service", MagicMock()),
            patch.object(
                subscription_billing.balance_service,
                "list_owned_carrier_ids",
                owner_lookup_fails,
            ),
        ):
            result = await subscription_billing.cancel_immediately(
                db, sub, refund=False
            )

        assert result["refund_issued"] is False
        assert sub.status == SubscriptionStatus.canceled
        assert sub.is_custom_price is False
        state = (
            await db.exec(
                select(CarrierOnboardingState).where(
                    CarrierOnboardingState.client_id == carrier.id
                )
            )
        ).one()
        assert state.completed_steps == ["select_plan"]
