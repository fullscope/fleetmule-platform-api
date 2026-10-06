"""Integration tests for ``PATCH /incidents/{id}`` field updates.

Focused on the ``incident_number`` regression: the ``IncidentUpdate`` schema
sets ``extra="ignore"``, so a missing field declaration meant the client's
``incident_number`` was silently dropped and the Claim/Report # never changed
on edit. These tests lock in that it now persists, and that omitting it leaves
the existing value untouched (the column is ``nullable=False``).
"""

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.incident import Incident
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    c = Client(name="Incident Test Carrier", usdot_number=usdot)
    await c.save(db)
    return c


async def _grant_owner(db: AsyncSession, user: User, carrier: Client) -> None:
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _grant_membership_only(db: AsyncSession, user: User, carrier: Client) -> None:
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)


async def _incident(db: AsyncSession, carrier: Client, number: str) -> Incident:
    inc = Incident(
        client_id=carrier.id,
        incident_number=number,
        incident_datetime=datetime(2025, 1, 1, tzinfo=UTC),
    )
    await inc.save(db)
    return inc


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _url(carrier_id: int, incident_id: int) -> str:
    return f"/api/v1/carriers/{carrier_id}/compliance/incidents/{incident_id}"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _mock_s3():
    """Patch incidents.get_s3_service so detail serialization never reaches AWS.

    ``_load_incident_detail`` calls ``get_s3_service()`` (to presign attachment
    download URLs); ``S3Service.__init__`` runs ``head_bucket`` and raises
    ``NoCredentialsError`` in credential-less test envs. A stub presigner that
    returns ``None`` is enough — these incidents have no attachments.
    """
    s3 = MagicMock()
    s3.get_presigned_download_url.return_value = None
    with patch(
        "src.api.v1.endpoints.incidents.get_s3_service",
        return_value=s3,
    ):
        yield s3


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestIncidentNumberUpdate:
    @pytest.mark.asyncio
    async def test_patch_updates_incident_number(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Editing the Claim/Report # must persist the new value."""
        carrier = await _carrier(db, "INCUPD1")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier, "File 1")

        resp = await client.patch(
            _url(carrier.id, inc.id),
            json={"incident_number": "File 42"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["incident_number"] == "File 42"

        await db.refresh(inc)
        assert inc.incident_number == "File 42"

    @pytest.mark.asyncio
    async def test_patch_without_incident_number_preserves_existing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Omitting incident_number (exclude_unset) must not wipe the existing
        value — the column is non-nullable, so a stray None would break."""
        carrier = await _carrier(db, "INCUPD2")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier, "File 7")

        resp = await client.patch(
            _url(carrier.id, inc.id),
            json={"city": "Dallas"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["incident_number"] == "File 7"
        assert resp.json()["city"] == "Dallas"

        await db.refresh(inc)
        assert inc.incident_number == "File 7"

    @pytest.mark.asyncio
    async def test_patch_incident_unknown_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _carrier(db, "INCUPD3")
        await _grant_owner(db, admin_user, carrier)

        resp = await client.patch(
            _url(carrier.id, 99999),
            json={"incident_number": "File 99"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_patch_without_manage_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "INCUPD4")
        await _grant_owner(db, admin_user, carrier)
        inc = await _incident(db, carrier, "File 3")
        await _grant_membership_only(db, test_user, carrier)

        resp = await client.patch(
            _url(carrier.id, inc.id),
            json={"incident_number": "File 100"},
            headers=_auth(test_token),
        )
        assert resp.status_code == 403


class TestIncidentNumberCollisions:
    """The update set incident_number unchecked; the unique, NOT NULL column
    answered a collision or a cleared number with a 500 (ENG-993)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("number", "expected"),
        [("INC-TAKEN", 409), ("", 422), (None, 422), ("INC-SELF", 200)],
    )
    async def test_patch_refuses_a_taken_or_empty_number(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        number: str | None,
        expected: int,
    ):
        carrier = await _carrier(db, "INCN0001")
        await _grant_owner(db, admin_user, carrier)
        await _incident(db, carrier, "INC-TAKEN")
        inc = await _incident(db, carrier, "INC-SELF")

        resp = await client.patch(
            _url(carrier.id, inc.id),
            json={"incident_number": number},
            headers=_auth(admin_token),
        )

        assert resp.status_code == expected, resp.text
        await db.refresh(inc)
        assert inc.incident_number == "INC-SELF"
