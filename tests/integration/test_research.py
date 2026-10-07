"""Integration tests for the FMCSA research endpoints.

Covers all 5 routes under /api/v1/research/:
- GET /carrier        (lookup by DOT or MC)
- GET /carriers/name/{name}  (search by name)
- GET /carrier/{dot}/inspections  (stub — returns [])
- GET /carrier/{dot}/crashes      (stub — returns [])
- GET /carrier/{dot}/basics       (BASIC scores)

Auth and permission rules:
- No token → 401
- Any authenticated, active user (regardless of system role/permissions) → 200

These endpoints are intentionally open to any authenticated user (no
system-permission gate) so that carrier users can use the "Quick Lookup
from FMCSA" feature when creating a new carrier.
"""

from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import pytest_asyncio
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Shared test data
# ---------------------------------------------------------------------------

_CARRIER_DOSSIER = {
    "dot_number": "1234567",
    "legal_name": "Test Trucking LLC",
    "entity_status": "ACTIVE",
    "total_drivers": 10,
    "total_power_units": 15,
    "address": "123 Main St",
    "city": "Dallas",
    "state": "TX",
    "zip": "75201",
    "cargo_carried": ["General Freight"],
    "basics": {},
}

_BASICS_RESPONSE = {
    "unsafe_driving": {"percentile": 42, "alert": False},
    "hos_compliance": {"percentile": 10, "alert": False},
}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def unpermissioned_user(db: AsyncSession) -> User:
    """Create a user with the `user` system role.

    The `user` role only has system.carriers.create — it does NOT have
    system.audit.view. Research endpoints have no system-permission gate,
    so this user should still get 200s (as long as they're authenticated
    and active).
    """
    user = User(
        email="plain_user@example.com",
        first_name="Plain",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    return user


@pytest.fixture
def unpermissioned_token(unpermissioned_user: User) -> str:
    """Generate a JWT for the unpermissioned (user-role) user."""
    return create_access_token(
        token_version=0,
        subject=unpermissioned_user.id,
        expires_delta=timedelta(hours=24),
    )


# ---------------------------------------------------------------------------
# TestResearchCarrierLookup
# ---------------------------------------------------------------------------


class TestResearchCarrierLookup:
    """Tests for GET /api/v1/research/carrier."""

    @pytest.mark.asyncio
    @patch("src.api.v1.endpoints.research.get_fmcsa_service")
    async def test_lookup_by_dot_as_admin(
        self, mock_fmcsa_factory, client: AsyncClient, admin_token: str
    ):
        """Admin can look up a carrier by DOT number and gets carrier data."""
        mock_instance = MagicMock()
        mock_instance.get_carrier_by_dot = AsyncMock(return_value=_CARRIER_DOSSIER)
        mock_fmcsa_factory.return_value = mock_instance

        response = await client.get(
            "/api/v1/research/carrier",
            params={"dot": "1234567"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["dot_number"] == "1234567"
        assert data["legal_name"] == "Test Trucking LLC"
        mock_instance.get_carrier_by_dot.assert_awaited_once_with("1234567")

    @pytest.mark.asyncio
    @patch("src.api.v1.endpoints.research.get_fmcsa_service")
    async def test_lookup_by_mc_as_admin(
        self, mock_fmcsa_factory, client: AsyncClient, admin_token: str
    ):
        """Admin can look up a carrier by MC number and gets carrier data."""
        mc_dossier = {**_CARRIER_DOSSIER, "mc_number": "MC-999888"}
        mock_instance = MagicMock()
        mock_instance.get_carrier_by_mc = AsyncMock(return_value=mc_dossier)
        mock_fmcsa_factory.return_value = mock_instance

        response = await client.get(
            "/api/v1/research/carrier",
            params={"mc": "MC-999888"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["mc_number"] == "MC-999888"
        mock_instance.get_carrier_by_mc.assert_awaited_once_with("MC-999888")

    @pytest.mark.asyncio
    @patch("src.api.v1.endpoints.research.get_fmcsa_service")
    async def test_lookup_by_dot_fmcsa_timeout_returns_502(
        self, mock_fmcsa_factory, client: AsyncClient, admin_token: str
    ):
        """FMCSA timeout/504 during DOT lookup is caught and returns a clean 502."""
        mock_instance = MagicMock()
        mock_instance.get_carrier_by_dot = AsyncMock(
            side_effect=httpx.HTTPStatusError(
                "Server error '504 Gateway Timeout'",
                request=MagicMock(),
                response=MagicMock(status_code=504),
            )
        )
        mock_fmcsa_factory.return_value = mock_instance

        response = await client.get(
            "/api/v1/research/carrier",
            params={"dot": "1234567"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 502
        assert response.json()["detail"] == "Failed to fetch data from FMCSA"

    @pytest.mark.asyncio
    @patch("src.api.v1.endpoints.research.get_fmcsa_service")
    async def test_lookup_by_mc_generic_exception_returns_502(
        self, mock_fmcsa_factory, client: AsyncClient, admin_token: str
    ):
        """A non-HTTP exception during MC lookup is caught and returns a clean 502."""
        mock_instance = MagicMock()
        mock_instance.get_carrier_by_mc = AsyncMock(side_effect=RuntimeError("boom"))
        mock_fmcsa_factory.return_value = mock_instance

        response = await client.get(
            "/api/v1/research/carrier",
            params={"mc": "MC-999888"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 502
        assert response.json()["detail"] == "Failed to fetch data from FMCSA"

    @pytest.mark.asyncio
    async def test_lookup_no_params_returns_400(
        self, client: AsyncClient, admin_token: str
    ):
        """Request with neither dot nor mc returns 400."""
        response = await client.get(
            "/api/v1/research/carrier",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400
        assert (
            "dot" in response.json()["detail"].lower()
            or "mc" in response.json()["detail"].lower()
        )

    @pytest.mark.asyncio
    async def test_lookup_unauthenticated_returns_401(self, client: AsyncClient):
        """Request without auth token returns 401."""
        response = await client.get(
            "/api/v1/research/carrier",
            params={"dot": "1234567"},
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    @patch("src.api.v1.endpoints.research.get_fmcsa_service")
    async def test_lookup_unpermissioned_user_returns_200(
        self, mock_fmcsa_factory, client: AsyncClient, unpermissioned_token: str
    ):
        """Any authenticated user (no system.audit.view needed) can look up a carrier."""
        mock_instance = MagicMock()
        mock_instance.get_carrier_by_dot = AsyncMock(return_value=_CARRIER_DOSSIER)
        mock_fmcsa_factory.return_value = mock_instance

        response = await client.get(
            "/api/v1/research/carrier",
            params={"dot": "1234567"},
            headers={"Authorization": f"Bearer {unpermissioned_token}"},
        )

        assert response.status_code == 200
        assert response.json()["dot_number"] == "1234567"


# ---------------------------------------------------------------------------
# TestResearchCarriersByName
# ---------------------------------------------------------------------------


class TestResearchCarriersByName:
    """Tests for GET /api/v1/research/carriers/name/{name}."""

    @pytest.mark.asyncio
    @patch("src.api.v1.endpoints.research.get_fmcsa_service")
    async def test_search_by_name_as_admin(
        self, mock_fmcsa_factory, client: AsyncClient, admin_token: str
    ):
        """Admin can search carriers by name and gets a list of dossiers."""
        mock_instance = MagicMock()
        mock_instance.get_carriers_by_name = AsyncMock(
            return_value=[
                _CARRIER_DOSSIER,
                {**_CARRIER_DOSSIER, "legal_name": "Best Freight Inc"},
            ]
        )
        mock_fmcsa_factory.return_value = mock_instance

        response = await client.get(
            "/api/v1/research/carriers/name/Test%20Trucking",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 2
        assert data[0]["legal_name"] == "Test Trucking LLC"
        assert data[1]["legal_name"] == "Best Freight Inc"
        mock_instance.get_carriers_by_name.assert_awaited_once_with("Test Trucking")

    @pytest.mark.asyncio
    @patch("src.api.v1.endpoints.research.get_fmcsa_service")
    async def test_search_by_name_fmcsa_error_returns_502(
        self, mock_fmcsa_factory, client: AsyncClient, admin_token: str
    ):
        """FMCSA error during name search is caught and returns a clean 502."""
        mock_instance = MagicMock()
        mock_instance.get_carriers_by_name = AsyncMock(
            side_effect=httpx.HTTPStatusError(
                "Server error '504 Gateway Timeout'",
                request=MagicMock(),
                response=MagicMock(status_code=504),
            )
        )
        mock_fmcsa_factory.return_value = mock_instance

        response = await client.get(
            "/api/v1/research/carriers/name/TestCarrier",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 502
        assert response.json()["detail"] == "Failed to fetch data from FMCSA"

    @pytest.mark.asyncio
    async def test_search_unauthenticated_returns_401(self, client: AsyncClient):
        """Request without auth token returns 401."""
        response = await client.get(
            "/api/v1/research/carriers/name/TestCarrier",
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    @patch("src.api.v1.endpoints.research.get_fmcsa_service")
    async def test_search_unpermissioned_returns_200(
        self, mock_fmcsa_factory, client: AsyncClient, unpermissioned_token: str
    ):
        """Any authenticated user (no system.audit.view needed) can search by name."""
        mock_instance = MagicMock()
        mock_instance.get_carriers_by_name = AsyncMock(return_value=[_CARRIER_DOSSIER])
        mock_fmcsa_factory.return_value = mock_instance

        response = await client.get(
            "/api/v1/research/carriers/name/TestCarrier",
            headers={"Authorization": f"Bearer {unpermissioned_token}"},
        )

        assert response.status_code == 200
        assert isinstance(response.json(), list)


# ---------------------------------------------------------------------------
# TestResearchInspections
# ---------------------------------------------------------------------------


class TestResearchInspections:
    """Tests for GET /api/v1/research/carrier/{dot}/inspections."""

    @pytest.mark.asyncio
    async def test_inspections_returns_empty_list(
        self, client: AsyncClient, admin_token: str
    ):
        """Inspections endpoint returns an empty list (stub)."""
        response = await client.get(
            "/api/v1/research/carrier/1234567/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_inspections_unauthenticated_returns_401(self, client: AsyncClient):
        """Request without auth token returns 401."""
        response = await client.get(
            "/api/v1/research/carrier/1234567/inspections",
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_inspections_unpermissioned_returns_200(
        self, client: AsyncClient, unpermissioned_token: str
    ):
        """Any authenticated user (no system.audit.view needed) gets 200."""
        response = await client.get(
            "/api/v1/research/carrier/1234567/inspections",
            headers={"Authorization": f"Bearer {unpermissioned_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []


# ---------------------------------------------------------------------------
# TestResearchCrashes
# ---------------------------------------------------------------------------


class TestResearchCrashes:
    """Tests for GET /api/v1/research/carrier/{dot}/crashes."""

    @pytest.mark.asyncio
    async def test_crashes_returns_empty_list(
        self, client: AsyncClient, admin_token: str
    ):
        """Crashes endpoint returns an empty list (stub)."""
        response = await client.get(
            "/api/v1/research/carrier/1234567/crashes",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_crashes_unauthenticated_returns_401(self, client: AsyncClient):
        """Request without auth token returns 401."""
        response = await client.get(
            "/api/v1/research/carrier/1234567/crashes",
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_crashes_unpermissioned_returns_200(
        self, client: AsyncClient, unpermissioned_token: str
    ):
        """Any authenticated user (no system.audit.view needed) gets 200."""
        response = await client.get(
            "/api/v1/research/carrier/1234567/crashes",
            headers={"Authorization": f"Bearer {unpermissioned_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []


# ---------------------------------------------------------------------------
# TestResearchBasics
# ---------------------------------------------------------------------------


class TestResearchBasics:
    """Tests for GET /api/v1/research/carrier/{dot}/basics."""

    @pytest.mark.asyncio
    @patch("src.api.v1.endpoints.research.get_fmcsa_service")
    async def test_basics_as_admin(
        self, mock_fmcsa_factory, client: AsyncClient, admin_token: str
    ):
        """Admin can fetch BASIC scores for a carrier."""
        mock_instance = MagicMock()
        mock_instance.get_carrier_basics = AsyncMock(return_value=_BASICS_RESPONSE)
        mock_fmcsa_factory.return_value = mock_instance

        response = await client.get(
            "/api/v1/research/carrier/1234567/basics",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "unsafe_driving" in data
        assert data["unsafe_driving"]["percentile"] == 42
        mock_instance.get_carrier_basics.assert_awaited_once_with("1234567")

    @pytest.mark.asyncio
    @patch("src.api.v1.endpoints.research.get_fmcsa_service")
    async def test_basics_fmcsa_error_returns_502(
        self, mock_fmcsa_factory, client: AsyncClient, admin_token: str
    ):
        """FMCSA error while fetching BASIC scores is caught and returns a clean 502."""
        mock_instance = MagicMock()
        mock_instance.get_carrier_basics = AsyncMock(
            side_effect=httpx.HTTPStatusError(
                "Server error '504 Gateway Timeout'",
                request=MagicMock(),
                response=MagicMock(status_code=504),
            )
        )
        mock_fmcsa_factory.return_value = mock_instance

        response = await client.get(
            "/api/v1/research/carrier/1234567/basics",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 502
        assert response.json()["detail"] == "Failed to fetch data from FMCSA"

    @pytest.mark.asyncio
    async def test_basics_unauthenticated_returns_401(self, client: AsyncClient):
        """Request without auth token returns 401."""
        response = await client.get(
            "/api/v1/research/carrier/1234567/basics",
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    @patch("src.api.v1.endpoints.research.get_fmcsa_service")
    async def test_basics_unpermissioned_returns_200(
        self, mock_fmcsa_factory, client: AsyncClient, unpermissioned_token: str
    ):
        """Any authenticated user (no system.audit.view needed) can fetch BASIC scores."""
        mock_instance = MagicMock()
        mock_instance.get_carrier_basics = AsyncMock(return_value=_BASICS_RESPONSE)
        mock_fmcsa_factory.return_value = mock_instance

        response = await client.get(
            "/api/v1/research/carrier/1234567/basics",
            headers={"Authorization": f"Bearer {unpermissioned_token}"},
        )

        assert response.status_code == 200
        assert "unsafe_driving" in response.json()
