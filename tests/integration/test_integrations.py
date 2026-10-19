"""
Integration tests for Carrier Integration CRUD endpoints.

Routes: /api/v1/carriers/{client_id}/integrations/
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.integrations.samsara.samsara_service import SamsaraService
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationRegion,
    IntegrationStatus,
    TelematicsProvider,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.v1.endpoints.integrations import VALIDATION_FAILED


async def _make_carrier(
    db: AsyncSession, user: User, *, usdot: str = "1000001"
) -> Client:
    """Create a carrier and give the user carrier_owner access."""
    carrier = Client(
        name="Test Carrier",
        usdot_number=usdot,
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


async def _make_integration(
    db: AsyncSession,
    carrier: Client,
    *,
    provider: TelematicsProvider = TelematicsProvider.samsara,
    encrypted_token: str = "test-encrypted-token",
) -> CarrierIntegration:
    """Create a CarrierIntegration for the given carrier."""
    integration = CarrierIntegration(
        client_id=carrier.id,
        provider=provider,
        api_token_encrypted=encrypted_token,
        region=IntegrationRegion.us,
        status=IntegrationStatus.active,
        sync_interval_minutes=60,
    )
    await integration.save(db)
    return integration


def _make_valid_encrypted_token() -> str:
    """Return a token encrypted with the test Fernet key from conftest.py.

    The test encryption key is ``VuJ6W_LBvpPNDEKMirRiq2hjvj4bHsYEbToS-wIOOO4=``
    (set via APP_ENCRYPTION_KEY in test_settings). Endpoints that call
    ``encryption_svc.decrypt()`` will succeed for integrations created with
    this value, allowing the mocked provider call to be reached.
    """
    from cryptography.fernet import Fernet

    _TEST_KEY = b"VuJ6W_LBvpPNDEKMirRiq2hjvj4bHsYEbToS-wIOOO4="
    return Fernet(_TEST_KEY).encrypt(b"test-api-token").decode()


class TestIntegrationsListEndpoint:
    """Test GET /api/v1/carriers/{client_id}/integrations/"""

    @pytest.mark.asyncio
    async def test_list_integrations_as_carrier_owner_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier owner can list integrations for their carrier."""
        carrier = await _make_carrier(db, admin_user, usdot="1100001")
        await _make_integration(db, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["client_id"] == carrier.id
        assert data[0]["provider"] == TelematicsProvider.samsara.value

    @pytest.mark.asyncio
    async def test_list_integrations_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated request returns 401."""
        carrier = await _make_carrier(db, admin_user, usdot="1100002")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/",
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_list_integrations_without_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_user: User,
        admin_token: str,
    ):
        """User without carrier membership cannot list integrations (403 or 404)."""
        # Carrier is owned by admin_user; test_user has no membership.
        carrier = await _make_carrier(db, admin_user, usdot="1100003")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code in (403, 404)


class TestIntegrationsCreateEndpoint:
    """Test POST /api/v1/carriers/{client_id}/integrations/"""

    @pytest.mark.asyncio
    async def test_create_integration_returns_201(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier owner can create a new integration."""
        carrier = await _make_carrier(db, admin_user, usdot="1200001")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "provider": "samsara",
                "api_token": "plain-text-token-abc123",
                "region": "us",
                "sync_interval_minutes": 60,
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["client_id"] == carrier.id
        assert data["provider"] == "samsara"
        assert data["region"] == "us"
        assert data["sync_interval_minutes"] == 60
        assert "id" in data
        # Token must never be returned in plain text.
        assert "api_token" not in data
        assert "api_token_encrypted" not in data

    @pytest.mark.asyncio
    async def test_create_duplicate_integration_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creating a second integration for the same carrier + provider returns 409."""
        carrier = await _make_carrier(db, admin_user, usdot="1200002")
        # Pre-create one integration directly in DB.
        await _make_integration(db, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "provider": "samsara",
                "api_token": "another-token",
            },
        )

        assert response.status_code == 409

    @pytest.mark.asyncio
    async def test_create_integration_without_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_user: User,
        admin_token: str,
    ):
        """User without carrier membership cannot create integrations."""
        carrier = await _make_carrier(db, admin_user, usdot="1200003")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "provider": "samsara",
                "api_token": "some-token",
            },
        )

        assert response.status_code in (403, 404)

    @pytest.mark.asyncio
    async def test_create_integration_invalid_data_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Payload missing required fields returns 422."""
        carrier = await _make_carrier(db, admin_user, usdot="1200004")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                # Missing required 'provider' and 'api_token'
                "sync_interval_minutes": 60,
            },
        )

        assert response.status_code == 422


class TestIntegrationsGetEndpoint:
    """Test GET /api/v1/carriers/{client_id}/integrations/{integration_id}"""

    @pytest.mark.asyncio
    async def test_get_integration_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier owner can fetch a single integration by id."""
        carrier = await _make_carrier(db, admin_user, usdot="1300001")
        integration = await _make_integration(db, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == integration.id
        assert data["client_id"] == carrier.id
        assert data["provider"] == TelematicsProvider.samsara.value

    @pytest.mark.asyncio
    async def test_get_integration_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-existent integration id returns 404."""
        carrier = await _make_carrier(db, admin_user, usdot="1300002")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_integration_wrong_carrier_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Integration belonging to a different carrier returns 404 (tenant isolation)."""
        carrier_a = await _make_carrier(db, admin_user, usdot="1300003")
        carrier_b = await _make_carrier(db, admin_user, usdot="1300004")
        # Integration is under carrier_b.
        integration = await _make_integration(db, carrier_b)

        # Request uses carrier_a's id — must not expose carrier_b's data.
        response = await client.get(
            f"/api/v1/carriers/{carrier_a.id}/integrations/{integration.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


class TestIntegrationsUpdateEndpoint:
    """Test PATCH /api/v1/carriers/{client_id}/integrations/{integration_id}"""

    @pytest.mark.asyncio
    async def test_update_integration_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier owner can partially update an integration."""
        carrier = await _make_carrier(db, admin_user, usdot="1400001")
        integration = await _make_integration(db, carrier)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "sync_interval_minutes": 120,
                "region": "eu",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["sync_interval_minutes"] == 120
        assert data["region"] == "eu"
        assert data["id"] == integration.id

    @pytest.mark.asyncio
    async def test_update_with_new_token_clears_error_status_and_message(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Supplying a new ``api_token`` is how a carrier reconnects after a
        credential failure — it must clear ``status``/``last_sync_error``
        back to a working state, not leave the integration stuck in
        ``error``."""
        carrier = await _make_carrier(db, admin_user, usdot="1400002")
        integration = await _make_integration(db, carrier)
        integration.status = IntegrationStatus.error
        integration.last_sync_error = "Stored API token cannot be decrypted."
        await integration.save(db)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"api_token": "brand-new-token"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "active"
        assert data["last_sync_error"] is None

    @pytest.mark.asyncio
    async def test_update_with_new_token_and_explicit_status_respects_explicit_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """An explicit ``status`` in the same request must win over the
        automatic reconnect-clears-error behavior."""
        carrier = await _make_carrier(db, admin_user, usdot="1400003")
        integration = await _make_integration(db, carrier)
        integration.status = IntegrationStatus.error
        integration.last_sync_error = "Stored API token cannot be decrypted."
        await integration.save(db)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"api_token": "brand-new-token", "status": "inactive"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "inactive"


class TestIntegrationsDeleteEndpoint:
    """Test DELETE /api/v1/carriers/{client_id}/integrations/{integration_id}"""

    @pytest.mark.asyncio
    async def test_delete_integration_returns_204(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier owner can delete an integration; subsequent GET returns 404."""
        carrier = await _make_carrier(db, admin_user, usdot="1500001")
        integration = await _make_integration(db, carrier)
        integration_id = integration.id

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 204

        # Verify it is gone.
        verify_response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert verify_response.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_integration_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Deleting a non-existent integration returns 404."""
        carrier = await _make_carrier(db, admin_user, usdot="1500002")

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/integrations/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


class TestIntegrationsValidateEndpoint:
    """Test POST /api/v1/carriers/{client_id}/integrations/{integration_id}/validate"""

    @pytest.mark.asyncio
    async def test_validate_integration_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Validate on a non-existent integration returns 404 before touching Samsara."""
        carrier = await _make_carrier(db, admin_user, usdot="1600001")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/99999/validate",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_validate_integration_samsara_success_returns_200_valid_true(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Successful Samsara token validation returns 200 with valid=True."""
        carrier = await _make_carrier(db, admin_user, usdot="1600002")
        # Use a properly-encrypted token so decryption succeeds and the
        # mocked check_scopes call is actually reached.
        integration = await _make_integration(
            db, carrier, encrypted_token=_make_valid_encrypted_token()
        )

        with patch(
            "src.api.v1.endpoints.integrations.get_samsara_service"
        ) as mock_factory:
            mock_svc = MagicMock(spec=SamsaraService)
            mock_svc.check_scopes = AsyncMock(
                return_value={
                    "vehicles": True,
                    "drivers": True,
                    "safety_events": True,
                }
            )
            mock_factory.return_value = mock_svc

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/validate",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is True
        assert data.get("error") is None
        assert data["missing_scopes"] == []

    @pytest.mark.asyncio
    async def test_validate_integration_samsara_invalid_token_returns_200_valid_false(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Failed Samsara token validation returns 200 with valid=False (not a 500)."""
        carrier = await _make_carrier(db, admin_user, usdot="1600003")
        integration = await _make_integration(
            db, carrier, encrypted_token=_make_valid_encrypted_token()
        )

        with patch(
            "src.api.v1.endpoints.integrations.get_samsara_service"
        ) as mock_factory:
            mock_svc = MagicMock(spec=SamsaraService)
            mock_svc.check_scopes = AsyncMock(
                return_value={
                    "vehicles": False,
                    "drivers": False,
                    "safety_events": False,
                }
            )
            mock_factory.return_value = mock_svc

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/validate",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is False

    @pytest.mark.asyncio
    async def test_validate_integration_samsara_provider_error_returns_200_valid_false(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Samsara provider exception is caught and returns 200 valid=False — never a 500.

        This is the CORS bug scenario: an unhandled 500 response bypasses
        CORSMiddleware headers; this test confirms exceptions are absorbed.
        """
        carrier = await _make_carrier(db, admin_user, usdot="1600004")
        # Use a properly-encrypted token so decryption succeeds and the
        # mocked validate_token (which raises) is actually invoked.
        integration = await _make_integration(
            db, carrier, encrypted_token=_make_valid_encrypted_token()
        )

        with patch(
            "src.api.v1.endpoints.integrations.get_samsara_service"
        ) as mock_factory:
            mock_svc = MagicMock(spec=SamsaraService)
            mock_svc.check_scopes = AsyncMock(
                side_effect=RuntimeError("Connection refused")
            )
            mock_factory.return_value = mock_svc

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/validate",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        # Must NOT be 500 — that would strip CORS headers.
        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is False
        # The cause is logged; the result carries a fixed message (ENG-993).
        assert data["error"] == VALIDATION_FAILED
        assert "Connection refused" not in data["error"]

    @pytest.mark.asyncio
    async def test_validate_integration_decrypt_error_returns_200_valid_false(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Decrypt failure (e.g. corrupt token) is caught and returns 200 valid=False.

        The decrypt call was previously OUTSIDE the try/except block, so a
        corrupt api_token_encrypted would produce an unhandled 500 that strips
        CORS headers. This test confirms the fix: the entire operation including
        decryption is now guarded.
        """
        carrier = await _make_carrier(db, admin_user, usdot="1600005")
        integration = await _make_integration(
            db, carrier, encrypted_token="not-a-valid-fernet-token"
        )

        # No mock needed — decrypt will raise with an invalid token.
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/validate",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        # Must NOT be 500 — that would strip CORS headers.
        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is False
        assert data.get("error") is not None

    @pytest.mark.asyncio
    async def test_validate_integration_without_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_user: User,
        admin_token: str,
    ):
        """User without carrier membership cannot validate integrations."""
        carrier = await _make_carrier(db, admin_user, usdot="1600006")
        integration = await _make_integration(db, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/validate",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code in (403, 404)


class TestIntegrationsValidateSamsaraScopesEndpoint:
    """Scope-aware Samsara validation: POST .../{integration_id}/validate.

    Exercises the check_scopes() branch (mocked directly on the samsara
    service). fleetmule-core is pinned past v0.26.1, so check_scopes() is
    always available and the legacy validate_token() fallback has been
    removed from the endpoint.
    """

    @pytest.mark.asyncio
    async def test_all_scopes_valid_returns_valid_true_empty_missing_scopes(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="1610001")
        integration = await _make_integration(
            db, carrier, encrypted_token=_make_valid_encrypted_token()
        )

        with patch(
            "src.api.v1.endpoints.integrations.get_samsara_service"
        ) as mock_factory:
            mock_svc = MagicMock()
            mock_svc.check_scopes = AsyncMock(
                return_value={
                    "vehicles": True,
                    "drivers": True,
                    "safety_events": True,
                }
            )
            mock_factory.return_value = mock_svc

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/validate",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is True
        assert data.get("error") is None
        assert data["missing_scopes"] == []
        assert data["scopes"] == {
            "vehicles": True,
            "drivers": True,
            "safety_events": True,
        }

    @pytest.mark.asyncio
    async def test_safety_events_scope_missing_returns_valid_false_with_scope_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="1610002")
        integration = await _make_integration(
            db, carrier, encrypted_token=_make_valid_encrypted_token()
        )

        with patch(
            "src.api.v1.endpoints.integrations.get_samsara_service"
        ) as mock_factory:
            mock_svc = MagicMock()
            mock_svc.check_scopes = AsyncMock(
                return_value={
                    "vehicles": True,
                    "drivers": True,
                    "safety_events": False,
                }
            )
            mock_factory.return_value = mock_svc

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/validate",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is False
        assert data["missing_scopes"] == ["Read Safety Events & Scores"]
        assert "Read Safety Events & Scores" in data["error"]
        assert data["scopes"] == {
            "vehicles": True,
            "drivers": True,
            "safety_events": False,
        }

    @pytest.mark.asyncio
    async def test_all_scopes_fail_returns_invalid_token_error(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="1610003")
        integration = await _make_integration(
            db, carrier, encrypted_token=_make_valid_encrypted_token()
        )

        with patch(
            "src.api.v1.endpoints.integrations.get_samsara_service"
        ) as mock_factory:
            mock_svc = MagicMock()
            mock_svc.check_scopes = AsyncMock(
                return_value={
                    "vehicles": False,
                    "drivers": False,
                    "safety_events": False,
                }
            )
            mock_factory.return_value = mock_svc

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/validate",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is False
        assert set(data["missing_scopes"]) == {
            "Read Vehicles",
            "Read Drivers",
            "Read Safety Events & Scores",
        }
        assert "Invalid API token or wrong region" in data["error"]

    @pytest.mark.asyncio
    async def test_one_scope_indeterminate_returns_valid_false_temporary_error(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A None probe result (404/429/5xx or network error — not a
        confirmed 401/403 scope failure) must NOT be reported as a missing
        scope. It should surface as a distinct "try again later" error with
        an empty missing_scopes list."""
        carrier = await _make_carrier(db, admin_user, usdot="1610005")
        integration = await _make_integration(
            db, carrier, encrypted_token=_make_valid_encrypted_token()
        )

        with patch(
            "src.api.v1.endpoints.integrations.get_samsara_service"
        ) as mock_factory:
            mock_svc = MagicMock()
            mock_svc.check_scopes = AsyncMock(
                return_value={
                    "vehicles": True,
                    "drivers": True,
                    "safety_events": None,
                }
            )
            mock_factory.return_value = mock_svc

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/validate",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is False
        assert data["missing_scopes"] == []
        assert "temporary" in data["error"].lower()
        assert "try again" in data["error"].lower()
        assert data["scopes"] == {
            "vehicles": True,
            "drivers": True,
            "safety_events": None,
        }


class TestValidateDriverRosterEmpty:
    """POST .../validate — the `driver_roster_empty` passthrough.

    check_scopes() returns `driver_roster_empty` in the same dict as the scope
    probes, but it is NOT a probe result. The endpoint must pop it out before
    computing missing_scopes/indeterminate/valid, otherwise a healthy carrier
    (roster not empty -> False) reads as a failed scope, and an empty roster
    (-> True) passes as fully valid. These tests pin that behaviour down.
    """

    @pytest.mark.asyncio
    async def test_empty_roster_is_reported_but_connection_stays_valid(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """ASR GROUP case: token is fine, org has zero drivers.

        Must report valid=True with driver_roster_empty=True, and must NOT
        claim a missing scope — telling the carrier to fix token scopes here
        would send them down entirely the wrong path.
        """
        carrier = await _make_carrier(db, admin_user, usdot="1620001")
        integration = await _make_integration(
            db, carrier, encrypted_token=_make_valid_encrypted_token()
        )

        with patch(
            "src.api.v1.endpoints.integrations.get_samsara_service"
        ) as mock_factory:
            mock_svc = MagicMock()
            mock_svc.check_scopes = AsyncMock(
                return_value={
                    "vehicles": True,
                    "drivers": True,
                    "safety_events": True,
                    "driver_roster_empty": True,
                }
            )
            mock_factory.return_value = mock_svc

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/validate",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is True
        assert data.get("error") is None
        assert data["driver_roster_empty"] is True
        assert data["missing_scopes"] == []
        # the flag must not leak into the scope probe results
        assert data["scopes"] == {
            "vehicles": True,
            "drivers": True,
            "safety_events": True,
        }

    @pytest.mark.asyncio
    async def test_populated_roster_does_not_read_as_failed_scope(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Regression guard: driver_roster_empty=False must not be mistaken
        for a failed scope probe.

        This is the SOFIA LOGISTICS case (79 drivers in Samsara). If the flag
        is left in the scope dict, `ok is False` sweeps it into missing_scopes
        and `all(ok is True)` turns valid False — breaking Test Connection for
        every carrier whose integration actually works.
        """
        carrier = await _make_carrier(db, admin_user, usdot="1620002")
        integration = await _make_integration(
            db, carrier, encrypted_token=_make_valid_encrypted_token()
        )

        with patch(
            "src.api.v1.endpoints.integrations.get_samsara_service"
        ) as mock_factory:
            mock_svc = MagicMock()
            mock_svc.check_scopes = AsyncMock(
                return_value={
                    "vehicles": True,
                    "drivers": True,
                    "safety_events": True,
                    "driver_roster_empty": False,
                }
            )
            mock_factory.return_value = mock_svc

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/validate",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is True
        assert data.get("error") is None
        assert data["driver_roster_empty"] is False
        assert data["missing_scopes"] == []
        assert data["scopes"] == {
            "vehicles": True,
            "drivers": True,
            "safety_events": True,
        }

    @pytest.mark.asyncio
    async def test_genuine_scope_failure_still_reported_with_roster_unknown(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A real 401/403 on the drivers probe keeps its missing-scope
        reporting, with driver_roster_empty unknown (None)."""
        carrier = await _make_carrier(db, admin_user, usdot="1620003")
        integration = await _make_integration(
            db, carrier, encrypted_token=_make_valid_encrypted_token()
        )

        with patch(
            "src.api.v1.endpoints.integrations.get_samsara_service"
        ) as mock_factory:
            mock_svc = MagicMock()
            mock_svc.check_scopes = AsyncMock(
                return_value={
                    "vehicles": True,
                    "drivers": False,
                    "safety_events": True,
                    "driver_roster_empty": None,
                }
            )
            mock_factory.return_value = mock_svc

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/validate",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is False
        assert data["missing_scopes"] == ["Read Drivers"]
        assert data["driver_roster_empty"] is None

    @pytest.mark.asyncio
    async def test_stale_core_pin_without_flag_degrades_gracefully(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The fleetmule-core pin is not bumped in lockstep with this repo, so
        at runtime check_scopes() may return no `driver_roster_empty` key at
        all. That must degrade to None, never raise — a KeyError here would
        500 the Test Connection button, which is worse than the missing
        warning.
        """
        carrier = await _make_carrier(db, admin_user, usdot="1620004")
        integration = await _make_integration(
            db, carrier, encrypted_token=_make_valid_encrypted_token()
        )

        with patch(
            "src.api.v1.endpoints.integrations.get_samsara_service"
        ) as mock_factory:
            mock_svc = MagicMock()
            mock_svc.check_scopes = AsyncMock(
                return_value={
                    "vehicles": True,
                    "drivers": True,
                    "safety_events": True,
                }
            )
            mock_factory.return_value = mock_svc

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/validate",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is True
        assert data.get("driver_roster_empty") is None
        assert data["missing_scopes"] == []


class TestIntegrationsSyncEndpoint:
    """Test POST /api/v1/carriers/{client_id}/integrations/{integration_id}/sync"""

    @pytest.mark.asyncio
    async def test_sync_integration_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Trigger sync on a non-existent integration returns 404 before calling Samsara."""
        carrier = await _make_carrier(db, admin_user, usdot="1700001")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/99999/sync",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_sync_integration_samsara_success_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Successful Samsara sync returns 200 with fetched/created/updated counts."""
        carrier = await _make_carrier(db, admin_user, usdot="1700002")
        integration = await _make_integration(db, carrier)

        with (
            patch(
                "src.api.v1.endpoints.integrations.safety_event_service"
            ) as mock_svc_mod,
            patch(
                "src.api.v1.endpoints.integrations.get_samsara_service"
            ) as mock_factory,
        ):
            mock_factory.return_value = MagicMock()
            mock_svc_mod.sync_safety_events = AsyncMock(
                return_value={
                    "fetched": 5,
                    "created": 3,
                    "updated": 2,
                    "new_events": [],
                }
            )
            mock_svc_mod.auto_match_drivers = AsyncMock(
                return_value={"matched": 0, "unmatched": 0, "unmatched_names": []}
            )
            mock_svc_mod.sync_driver_safety_scores = AsyncMock(
                return_value={"updated": 0, "failed": 0}
            )

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/sync",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["fetched"] == 5
        assert data["created"] == 3
        assert data["updated"] == 2

    @pytest.mark.asyncio
    async def test_sync_integration_samsara_provider_error_returns_502(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Samsara provider exception becomes a 502 response — never an unhandled 500.

        This is the core CORS bug: an unhandled 500 bypasses CORSMiddleware
        and the browser reports "No Access-Control-Allow-Origin header". With
        the fix, the exception is caught and converted to an HTTPException(502)
        which FastAPI serialises through the normal middleware stack.
        """
        carrier = await _make_carrier(db, admin_user, usdot="1700003")
        integration = await _make_integration(db, carrier)

        with (
            patch(
                "src.api.v1.endpoints.integrations.safety_event_service"
            ) as mock_svc_mod,
            patch(
                "src.api.v1.endpoints.integrations.get_samsara_service"
            ) as mock_factory,
        ):
            mock_factory.return_value = MagicMock()
            mock_svc_mod.sync_safety_events = AsyncMock(
                side_effect=RuntimeError("Samsara API unreachable")
            )

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/sync",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        # Must be 502 (structured error), NOT 500 (unhandled exception).
        assert response.status_code == 502
        data = response.json()
        assert "detail" in data
        assert data["detail"] == "Sync failed"
        assert "unreachable" not in data["detail"]

    @pytest.mark.asyncio
    async def test_sync_integration_datatruck_missing_company_name_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A Datatruck integration with no company name answers a fixed, fixable 422.

        sync_fleet raises ValueError for it; the carrier can correct it, so the
        message says what to do and names no internal settings key.
        """
        carrier = await _make_carrier(db, admin_user, usdot="1700004")
        integration = await _make_integration(
            db, carrier, provider=TelematicsProvider.datatruck
        )
        # settings has no company_name, so sync_fleet will raise

        with patch(
            "src.api.v1.endpoints.integrations.datatruck_sync_service"
        ) as mock_svc_mod:
            mock_svc_mod.sync_fleet = AsyncMock(
                side_effect=ValueError("company_name missing from integration.settings")
            )

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/sync",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 422
        detail = response.json()["detail"]
        assert "company name" in detail
        assert "company_name" not in detail

    @pytest.mark.asyncio
    async def test_sync_integration_datatruck_other_value_error_stays_generic_502(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """With a company name set, a ValueError is not the fixable case."""
        carrier = await _make_carrier(db, admin_user, usdot="1700014")
        integration = await _make_integration(
            db, carrier, provider=TelematicsProvider.datatruck
        )
        integration.settings = {"company_name": "acme"}
        await integration.save(db)

        with patch(
            "src.api.v1.endpoints.integrations.datatruck_sync_service"
        ) as mock_svc_mod:
            mock_svc_mod.sync_fleet = AsyncMock(
                side_effect=ValueError("bad payload from upstream")
            )

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/sync",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 502
        assert response.json()["detail"] == "Sync failed"

    @pytest.mark.asyncio
    async def test_sync_integration_without_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_user: User,
        admin_token: str,
    ):
        """User without carrier membership cannot trigger sync."""
        carrier = await _make_carrier(db, admin_user, usdot="1700005")
        integration = await _make_integration(db, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/sync",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code in (403, 404)


class TestScreeningRowsAreNotTelematicsIntegrations:
    """``carrier_integrations`` holds two provider families; this router owns one.

    Screening providers (AccuSource, Quest, MedStop) moved onto this table, but
    every route here assumes the telematics shape — one opaque API token, a
    provider dispatch that falls through to Samsara, webhook management. These
    tests pin the boundary so a screening row can never be driven through it.
    """

    async def _connect_screening(
        self,
        client: AsyncClient,
        carrier_id: int,
        token: str,
        provider: str,
        values: dict,
    ) -> None:
        response = await client.put(
            f"/api/v1/carriers/{carrier_id}/integrations/screening/{provider}",
            headers={"Authorization": f"Bearer {token}"},
            json={"values": values},
        )
        assert response.status_code == 200, response.text

    async def _screening_row(self, db: AsyncSession, carrier_id: int):
        from sqlmodel import select

        return (
            await db.exec(
                select(CarrierIntegration).where(
                    CarrierIntegration.client_id == carrier_id,
                    CarrierIntegration.provider == "medstop",
                )
            )
        ).first()

    @pytest.mark.asyncio
    async def test_list_excludes_screening_rows(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """This route is agent:safety-tagged — screening rows must not appear."""
        carrier = await _make_carrier(db, admin_user, usdot="7010001")
        await self._connect_screening(
            client,
            carrier.id,
            admin_token,
            "accusource",
            {"client_id": "AS-ID", "client_secret": "AS-SECRET"},
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert [i["provider"] for i in response.json()] == []

    @pytest.mark.asyncio
    async def test_list_still_returns_telematics_rows(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The filter must not be so broad it hides real integrations."""
        carrier = await _make_carrier(db, admin_user, usdot="7010002")
        await _make_integration(db, carrier, provider=TelematicsProvider.samsara)
        await self._connect_screening(
            client,
            carrier.id,
            admin_token,
            "medstop",
            {"username": "a@b.com", "password": "pw"},
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert [i["provider"] for i in response.json()] == ["samsara"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("provider", ["accusource", "quest", "medstop"])
    async def test_create_rejects_a_screening_provider(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        provider: str,
    ):
        """This route writes none of the fields a screening provider needs."""
        carrier = await _make_carrier(db, admin_user, usdot=f"70103{provider[:2]}")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"provider": provider, "api_token": "would-never-resolve"},
        )

        assert response.status_code == 400
        assert "screening provider" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_by_id_routes_do_not_resolve_a_screening_row(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="7010004")
        await self._connect_screening(
            client,
            carrier.id,
            admin_token,
            "medstop",
            {"username": "a@b.com", "password": "pw"},
        )
        row = await self._screening_row(db, carrier.id)
        assert row is not None
        base = f"/api/v1/carriers/{carrier.id}/integrations/{row.id}"
        headers = {"Authorization": f"Bearer {admin_token}"}

        for method, url in (
            ("GET", base),
            ("PATCH", base),
            ("DELETE", base),
            ("POST", f"{base}/validate"),
            ("POST", f"{base}/sync"),
        ):
            response = await client.request(
                method, url, headers=headers, json={} if method == "PATCH" else None
            )
            assert response.status_code == 404, (
                f"{method} {url} -> {response.status_code}"
            )

    @pytest.mark.asyncio
    async def test_validate_never_hands_a_screening_secret_to_samsara(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """The regression this guard exists for.

        ``validate_integration`` dispatches motive → datatruck → quickmanage →
        *else Samsara*. Before the family check in ``_get_integration``, a
        screening id reached that ``else``, so the carrier's MedStop password
        was decrypted and sent to Samsara as a bearer token.
        """
        carrier = await _make_carrier(db, admin_user, usdot="7010005")
        await self._connect_screening(
            client,
            carrier.id,
            admin_token,
            "medstop",
            {"username": "a@b.com", "password": "MEDSTOP-PASSWORD"},
        )
        row = await self._screening_row(db, carrier.id)

        seen: dict = {}

        class _RecordingSamsara:
            async def check_scopes(self, token, *args, **kwargs):
                seen["token"] = token
                return {}

        import src.api.v1.endpoints.integrations as integrations_module

        monkeypatch.setattr(
            integrations_module, "get_samsara_service", lambda: _RecordingSamsara()
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/{row.id}/validate",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404
        assert "token" not in seen, "screening secret reached the Samsara client"
