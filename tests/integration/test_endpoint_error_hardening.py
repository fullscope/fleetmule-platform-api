"""Integration tests for handler-level try/except hardening (Batch B).

Verifies that GET handlers wrap their internals so an unexpected RuntimeError
from a service/DB call surfaces as a clean JSON 500 — NOT an unhandled
exception that would bypass CORSMiddleware.

Covered handlers: get_carrier, list_drivers, get_credential.
"""

from datetime import timedelta
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.credential import ClientCredential, CredentialStatus
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_usdot_seq = 80000000


async def _make_carrier(db: AsyncSession, name: str = "Hardening Carrier") -> Client:
    global _usdot_seq
    _usdot_seq += 1
    carrier = Client(
        name=name,
        usdot_number=str(_usdot_seq),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _make_user(
    db: AsyncSession,
    email: str,
    role: SystemRoleEnum = SystemRoleEnum.admin,
) -> User:
    user = User(
        email=email,
        first_name="Hardening",
        last_name="Test",
        hashed_password=get_password_hash("pw"),
        role=role,
        is_active=True,
    )
    await user.save(db)
    return user


def _token(user: User) -> str:
    return create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
    )


async def _give_access(db: AsyncSession, user: User, carrier: Client) -> None:
    """Give user full membership + carrier_owner role on carrier."""
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestGetCarrierErrorHardening:
    """get_carrier raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_get_carrier_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_get_carrier@example.com")
        carrier = await _make_carrier(db)
        await _give_access(db, user, carrier)
        token = _token(user)

        # Patch the internal helper that _build_carrier_read calls so it blows up.
        with patch(
            "src.api.v1.endpoints.carriers._build_carrier_read",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated DB failure"),
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}",
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        assert "Failed to load carrier" in body["detail"]


class TestListDriversErrorHardening:
    """list_drivers raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_list_drivers_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_list_drivers@example.com")
        carrier = await _make_carrier(db)
        await _give_access(db, user, carrier)
        token = _token(user)

        # Patch paginate so the error surfaces inside the try/except block.
        with patch(
            "src.api.v1.endpoints.drivers.paginate",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated pagination failure"),
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/drivers/",
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        # Equality, not ``in``: a handler that goes back to
        # ``detail=f"...: {exc}"`` still contains the prefix.
        assert body["detail"] == "Failed to load drivers"


class TestGetCredentialErrorHardening:
    """get_credential raises RuntimeError → should return 500 JSON, not crash."""

    @pytest.mark.asyncio
    async def test_get_credential_service_error_returns_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        user = await _make_user(db, "harden_get_credential@example.com")
        carrier = await _make_carrier(db)
        await _give_access(db, user, carrier)
        token = _token(user)

        # Create a real credential so the CredentialDep 404 doesn't fire first.
        cred = ClientCredential(
            client_id=carrier.id,
            submitted_by=user.id,
            portal_name="Test Portal",
            username="testuser",
            password="secret",
            status=CredentialStatus.missing,
        )
        await cred.save(db)

        # Patch model_validate so it blows up inside the handler body.
        with patch(
            "src.api.v1.endpoints.credentials.ClientCredentialDetailRead.model_validate",
            side_effect=RuntimeError("simulated schema failure"),
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/credentials/{cred.id}",
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        # Equality, not ``in``: a handler that goes back to
        # ``detail=f"...: {exc}"`` still contains the prefix.
        assert body["detail"] == "Failed to load credential"
