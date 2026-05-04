"""Integration tests for GET /api/v1/carriers/{client_id}/activity-log/.

Note: These tests mock ``fleetmule_core.services.audit_service.list_for_carrier``
because the function is defined in the core-activity-log worktree but the
currently-installed fleetmule-core git tag (v0.4.36) does not yet include it.
Once core v0.4.37+ is tagged and the dependency updated, the mock can be
replaced with real DB-backed assertions.  The permission seeding helper
(_seed_activity_log_permission) also exists for the same reason.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_permission import CarrierPermission
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.carrier_role_permission import CarrierRolePermission
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from tests.conftest import give_carrier_access

_ACTIVITY_LOG_VIEW = "activity_log.view"

# A minimal fake AuditLog-like object that ActivityLogRead.model_validate can read.
_NOW = datetime.now(UTC)


class _FakeAuditLog:
    """Stand-in for AuditLog when the installed core doesn't have audit_log rows."""

    def __init__(
        self,
        id: int = 1,
        actor_user_id: int | None = 7,
        actor_name: str = "alice@example.com",
        action: str = "driver.created",
        target_type: str = "driver",
        target_id: str = "10",
        metadata_: dict | None = None,
        created_at: datetime = _NOW,
    ) -> None:
        self.id = id
        self.actor_user_id = actor_user_id
        self.actor_name = actor_name
        self.action = action
        self.target_type = target_type
        self.target_id = target_id
        self.metadata_ = metadata_
        self.created_at = created_at


_PERMITTED_ROLES = frozenset({"carrier_owner", "carrier_admin", "viewer"})


async def _seed_activity_log_permission(
    db: AsyncSession,
    *,
    roles: frozenset[str] = _PERMITTED_ROLES,
) -> None:
    """Ensure activity_log.view exists and is assigned to specified carrier roles.

    Backfills the permission rows that the core-activity-log seed adds but
    the currently-installed tag does not yet include.  Only grants to
    carrier_owner, carrier_admin, and viewer (matching the real seed).
    """
    result = await db.execute(
        select(CarrierPermission).where(CarrierPermission.key == _ACTIVITY_LOG_VIEW)
    )
    perm = result.scalars().first()
    if perm is None:
        perm = CarrierPermission(
            key=_ACTIVITY_LOG_VIEW, description="View activity log"
        )
        db.add(perm)
        await db.flush()

    roles_result = await db.execute(select(CarrierRole))
    all_roles = list(roles_result.scalars().all())
    for role in all_roles:
        if role.name not in roles:
            continue
        existing = await db.execute(
            select(CarrierRolePermission).where(
                CarrierRolePermission.carrier_role_id == role.id,
                CarrierRolePermission.carrier_permission_id == perm.id,
            )
        )
        if existing.scalars().first() is None:
            db.add(
                CarrierRolePermission(
                    carrier_role_id=role.id,
                    carrier_permission_id=perm.id,
                )
            )
    await db.flush()


async def _make_carrier(
    db: AsyncSession, name: str = "Test Carrier", usdot: str = "1234567"
) -> Client:
    carrier = Client(name=name, usdot_number=usdot, driver_count=0, vehicle_count=0)
    await carrier.save(db)
    return carrier


_AUDIT_SVC_PATH = "fleetmule_core.services.audit_service"


class TestActivityLogListEndpoint:
    """Tests for GET /api/v1/carriers/{client_id}/activity-log/."""

    @pytest.mark.asyncio
    async def test_returns_empty_list_when_no_entries(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user,
        admin_token: str,
    ):
        """Returns an empty page when no audit entries exist for the carrier."""
        await _seed_activity_log_permission(db)
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)

        with patch(
            f"{_AUDIT_SVC_PATH}.list_for_carrier",
            new=AsyncMock(return_value=([], 0)),
            create=True,
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/activity-log/",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["items"] == []
        assert data["total"] == 0
        assert data["page"] == 1
        assert data["pages"] == 0

    @pytest.mark.asyncio
    async def test_returns_entries_for_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user,
        admin_token: str,
    ):
        """Returns audit entries mapped to ActivityLogRead response items."""
        await _seed_activity_log_permission(db)
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)

        fake_entry = _FakeAuditLog(
            id=1,
            action="driver.created",
            target_type="driver",
            target_id="10",
            actor_user_id=5,
            actor_name="bob@example.com",
        )

        with patch(
            f"{_AUDIT_SVC_PATH}.list_for_carrier",
            new=AsyncMock(return_value=([fake_entry], 1)),
            create=True,
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/activity-log/",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert len(data["items"]) == 1
        item = data["items"][0]
        assert item["action"] == "driver.created"
        assert item["target_id"] == "10"
        assert item["actor_user_id"] == 5
        assert item["actor_name"] == "bob@example.com"

    @pytest.mark.asyncio
    async def test_passes_filters_to_service(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user,
        admin_token: str,
    ):
        """Query params are forwarded correctly to audit_service.list_for_carrier."""
        await _seed_activity_log_permission(db)
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)

        mock_svc = AsyncMock(return_value=([], 0))
        with patch(f"{_AUDIT_SVC_PATH}.list_for_carrier", new=mock_svc, create=True):
            await client.get(
                f"/api/v1/carriers/{carrier.id}/activity-log/"
                "?action=driver.created&target_type=driver&actor_user_id=7&page=2&size=10",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        mock_svc.assert_awaited_once()
        _, kwargs = mock_svc.call_args
        assert kwargs["client_id"] == carrier.id
        assert kwargs["action_filter"] == "driver.created"
        assert kwargs["target_type_filter"] == "driver"
        assert kwargs["actor_user_id_filter"] == 7
        assert kwargs["limit"] == 10
        assert kwargs["offset"] == 10  # (page-1) * size = 1 * 10

    @pytest.mark.asyncio
    async def test_pagination_calculates_pages_correctly(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user,
        admin_token: str,
    ):
        """pages = ceil(total / size), verified for non-divisible totals."""
        await _seed_activity_log_permission(db)
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)

        fake_entries = [_FakeAuditLog(id=i) for i in range(1, 3)]

        with patch(
            f"{_AUDIT_SVC_PATH}.list_for_carrier",
            new=AsyncMock(return_value=(fake_entries, 5)),
            create=True,
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/activity-log/?page=1&size=2",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        data = response.json()
        assert data["total"] == 5
        assert data["pages"] == 3  # ceil(5/2)
        assert len(data["items"]) == 2

    @pytest.mark.asyncio
    async def test_pagination_pages_zero_when_total_zero(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user,
        admin_token: str,
    ):
        """pages is 0 when total is 0."""
        await _seed_activity_log_permission(db)
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)

        with patch(
            f"{_AUDIT_SVC_PATH}.list_for_carrier",
            new=AsyncMock(return_value=([], 0)),
            create=True,
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/activity-log/",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.json()["pages"] == 0

    @pytest.mark.asyncio
    async def test_requires_authentication(self, client: AsyncClient, db: AsyncSession):
        """Unauthenticated requests receive 401."""
        carrier = await _make_carrier(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/activity-log/",
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_requires_carrier_membership(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user,
        test_token: str,
    ):
        """Users without carrier membership receive 403."""
        carrier = await _make_carrier(db)
        # test_user has no carrier role assignment

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/activity-log/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_requires_activity_log_view_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user,
        admin_token: str,
    ):
        """Users with carrier membership but without activity_log.view get 403."""
        from fleetmule_core.rbac.carrier_role_service import assign_carrier_role

        await _seed_activity_log_permission(db)
        carrier = await _make_carrier(db)

        # Give admin_user carrier membership with carrier_owner first (for
        # actor requirement) then create a recruiter user who lacks the perm.
        await give_carrier_access(db, admin_user, carrier)

        # Create a user with the 'recruiter' role (not in _PERMITTED_ROLES)
        recruiter_user = User(
            email="recruiter-test@example.com",
            first_name="Rec",
            last_name="Ruiter",
            hashed_password="fakehash",
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await recruiter_user.save(db)

        # Assign recruiter role (no activity_log.view permission)
        membership = UserClientMembership(
            user_id=recruiter_user.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await membership.save(db)
        await assign_carrier_role(
            db,
            user=recruiter_user,
            carrier_id=carrier.id,
            role_name="recruiter",
            actor=admin_user,
        )

        # Generate a token for the recruiter user
        from src.core.security import create_access_token

        recruiter_token = create_access_token(
            subject=recruiter_user.id,
            expires_delta=timedelta(hours=1),
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/activity-log/",
            headers={"Authorization": f"Bearer {recruiter_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_response_schema_fields_present(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user,
        admin_token: str,
    ):
        """Response items include all ActivityLogRead fields."""
        await _seed_activity_log_permission(db)
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)

        fake_entry = _FakeAuditLog(
            id=42,
            actor_user_id=7,
            actor_name="dispatcher@example.com",
            action="driver.terminated",
            target_type="driver",
            target_id="99",
            metadata_={"source": "middleware"},
        )

        with patch(
            f"{_AUDIT_SVC_PATH}.list_for_carrier",
            new=AsyncMock(return_value=([fake_entry], 1)),
            create=True,
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/activity-log/",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        item = response.json()["items"][0]
        assert item["id"] == 42
        assert item["actor_user_id"] == 7
        assert item["actor_name"] == "dispatcher@example.com"
        assert item["action"] == "driver.terminated"
        assert item["target_type"] == "driver"
        assert item["target_id"] == "99"
        assert "created_at" in item
