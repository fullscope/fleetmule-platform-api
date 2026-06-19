"""Integration tests for GET /incidents/summary.

Covers the four existing count fields and the two new computed fields:
  - total_exposure   — sum of coverage_limit across claims on open incidents
  - avg_days_to_close — avg(resolved_at - incident_datetime) in days for
                        resolved incidents that have resolved_at set
"""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.incident import Incident, IncidentClaim, IncidentStatus
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    c = Client(name="Summary Test Carrier", usdot_number=usdot)
    await c.save(db)
    return c


async def _grant_owner(db: AsyncSession, user: User, carrier: Client) -> None:
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _incident(
    db: AsyncSession,
    carrier: Client,
    *,
    number: str,
    status: IncidentStatus = IncidentStatus.open,
    incident_datetime: datetime | None = None,
    resolved_at: datetime | None = None,
) -> Incident:
    inc = Incident(
        client_id=carrier.id,
        incident_number=number,
        incident_datetime=incident_datetime or datetime(2025, 1, 1, tzinfo=UTC),
        status=status,
        resolved_at=resolved_at,
    )
    await inc.save(db)
    return inc


async def _claim(
    db: AsyncSession,
    incident: Incident,
    coverage_limit: Decimal | None = None,
) -> IncidentClaim:
    c = IncidentClaim(
        incident_id=incident.id,
        coverage_limit=coverage_limit,
    )
    await c.save(db)
    return c


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _url(carrier_id: int) -> str:
    return f"/api/v1/carriers/{carrier_id}/compliance/incidents/summary"


# ─────────────────────────────────────────────────────────────────
# Module-level S3 mock (summary never touches S3, but incidents
# detail serializers do — keep it patched to avoid AWS hits)
# ─────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _mock_s3():
    s3 = MagicMock()
    s3.get_presigned_download_url.return_value = None
    with patch(
        "src.api.v1.endpoints.incidents.get_s3_service",
        return_value=s3,
    ):
        yield s3


# ─────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────


class TestIncidentSummaryEndpoint:
    @pytest.mark.asyncio
    async def test_summary_empty_carrier_returns_zeros(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A carrier with no incidents returns all-zero counts and None metrics."""
        carrier = await _carrier(db, "SUM001")
        await _grant_owner(db, admin_user, carrier)

        resp = await client.get(_url(carrier.id), headers=_auth(admin_token))

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["total_incidents"] == 0
        assert body["open_incidents"] == 0
        assert body["resolved_incidents"] == 0
        assert body["total_claims"] == 0
        assert body["total_exposure"] is None
        assert body["avg_days_to_close"] is None

    @pytest.mark.asyncio
    async def test_summary_counts_open_and_resolved(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Basic count fields reflect the correct open/resolved split."""
        carrier = await _carrier(db, "SUM002")
        await _grant_owner(db, admin_user, carrier)

        await _incident(db, carrier, number="INC-001", status=IncidentStatus.open)
        await _incident(db, carrier, number="INC-002", status=IncidentStatus.open)
        await _incident(
            db,
            carrier,
            number="INC-003",
            status=IncidentStatus.resolved,
            resolved_at=datetime(2025, 2, 1, tzinfo=UTC),
        )

        resp = await client.get(_url(carrier.id), headers=_auth(admin_token))

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["total_incidents"] == 3
        assert body["open_incidents"] == 2
        assert body["resolved_incidents"] == 1
        assert body["total_claims"] == 0

    @pytest.mark.asyncio
    async def test_summary_total_exposure_sums_open_claim_coverage_limits(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """total_exposure sums coverage_limit across claims on OPEN incidents only."""
        carrier = await _carrier(db, "SUM003")
        await _grant_owner(db, admin_user, carrier)

        open_inc = await _incident(
            db, carrier, number="INC-O1", status=IncidentStatus.open
        )
        resolved_inc = await _incident(
            db,
            carrier,
            number="INC-R1",
            status=IncidentStatus.resolved,
            resolved_at=datetime(2025, 3, 1, tzinfo=UTC),
        )

        # Two claims on the open incident
        await _claim(db, open_inc, coverage_limit=Decimal("10000.00"))
        await _claim(db, open_inc, coverage_limit=Decimal("5000.00"))
        # One claim on the resolved incident — must NOT be included in exposure
        await _claim(db, resolved_inc, coverage_limit=Decimal("99999.00"))

        resp = await client.get(_url(carrier.id), headers=_auth(admin_token))

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["total_claims"] == 3  # all claims counted
        assert body["total_exposure"] == pytest.approx(15000.0)

    @pytest.mark.asyncio
    async def test_summary_total_exposure_none_when_no_coverage_limits_set(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """total_exposure is None when claims exist but coverage_limit is NULL."""
        carrier = await _carrier(db, "SUM004")
        await _grant_owner(db, admin_user, carrier)

        open_inc = await _incident(
            db, carrier, number="INC-O2", status=IncidentStatus.open
        )
        await _claim(db, open_inc, coverage_limit=None)

        resp = await client.get(_url(carrier.id), headers=_auth(admin_token))

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["total_exposure"] is None

    @pytest.mark.asyncio
    async def test_summary_avg_days_to_close_computes_correctly(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """avg_days_to_close = avg(resolved_at - incident_datetime) for resolved
        incidents that have resolved_at set."""
        carrier = await _carrier(db, "SUM005")
        await _grant_owner(db, admin_user, carrier)

        base = datetime(2025, 1, 1, tzinfo=UTC)

        # Resolved in 10 days
        await _incident(
            db,
            carrier,
            number="INC-R2",
            status=IncidentStatus.resolved,
            incident_datetime=base,
            resolved_at=base + timedelta(days=10),
        )
        # Resolved in 30 days
        await _incident(
            db,
            carrier,
            number="INC-R3",
            status=IncidentStatus.resolved,
            incident_datetime=base,
            resolved_at=base + timedelta(days=30),
        )

        resp = await client.get(_url(carrier.id), headers=_auth(admin_token))

        assert resp.status_code == 200, resp.text
        body = resp.json()
        # Average of 10 and 30 = 20
        assert body["avg_days_to_close"] == pytest.approx(20.0, abs=0.01)

    @pytest.mark.asyncio
    async def test_summary_avg_days_to_close_none_when_no_resolved_incidents(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """avg_days_to_close is None when there are no resolved incidents."""
        carrier = await _carrier(db, "SUM006")
        await _grant_owner(db, admin_user, carrier)

        await _incident(db, carrier, number="INC-O3", status=IncidentStatus.open)

        resp = await client.get(_url(carrier.id), headers=_auth(admin_token))

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["avg_days_to_close"] is None

    @pytest.mark.asyncio
    async def test_summary_avg_days_to_close_excludes_resolved_without_resolved_at(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Resolved incidents missing resolved_at are excluded from avg calculation."""
        carrier = await _carrier(db, "SUM007")
        await _grant_owner(db, admin_user, carrier)

        base = datetime(2025, 1, 1, tzinfo=UTC)

        # Resolved with resolved_at set — 20 days
        await _incident(
            db,
            carrier,
            number="INC-RA1",
            status=IncidentStatus.resolved,
            incident_datetime=base,
            resolved_at=base + timedelta(days=20),
        )
        # Resolved but resolved_at is None — must be excluded
        await _incident(
            db,
            carrier,
            number="INC-RA2",
            status=IncidentStatus.resolved,
            incident_datetime=base,
            resolved_at=None,
        )

        resp = await client.get(_url(carrier.id), headers=_auth(admin_token))

        assert resp.status_code == 200, resp.text
        body = resp.json()
        # Only the incident with resolved_at counts
        assert body["avg_days_to_close"] == pytest.approx(20.0, abs=0.01)

    @pytest.mark.asyncio
    async def test_summary_scoped_to_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Summary results are isolated per carrier — other carriers' data is invisible."""
        carrier_a = await _carrier(db, "SUM008A")
        carrier_b = await _carrier(db, "SUM008B")
        await _grant_owner(db, admin_user, carrier_a)
        await _grant_owner(db, admin_user, carrier_b)

        await _incident(db, carrier_a, number="A-001", status=IncidentStatus.open)
        await _incident(db, carrier_a, number="A-002", status=IncidentStatus.open)
        await _incident(db, carrier_b, number="B-001", status=IncidentStatus.open)

        resp = await client.get(_url(carrier_a.id), headers=_auth(admin_token))
        assert resp.status_code == 200, resp.text
        assert resp.json()["total_incidents"] == 2

        resp = await client.get(_url(carrier_b.id), headers=_auth(admin_token))
        assert resp.status_code == 200, resp.text
        assert resp.json()["total_incidents"] == 1

    @pytest.mark.asyncio
    async def test_summary_requires_authentication(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated requests are rejected with 401."""
        carrier = await _carrier(db, "SUM009")
        await _grant_owner(db, admin_user, carrier)

        resp = await client.get(_url(carrier.id))
        assert resp.status_code == 401
