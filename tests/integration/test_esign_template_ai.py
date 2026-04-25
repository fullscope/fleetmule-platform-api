"""Integration tests for POST /api/v1/carriers/{client_id}/esign/templates/ai-generate.

Covers:
- 200 response with generated HTML for a valid prompt
- 401 for unauthenticated requests
- 403 for a carrier member without esign.manage (viewer role)
- 422 for prompts that fail Pydantic validation (too short / too long)
- 429 when the rate limit is exceeded (11th call within a minute)
- 503 when the AI service raises an exception (no detail leak)
"""

from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.v1.endpoints.auth import limiter
from src.core.security import create_access_token

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _give_carrier_access(
    db: AsyncSession,
    user: User,
    carrier: Client,
    role_name: str = "carrier_owner",
) -> None:
    """Give *user* legacy membership + a carrier-tier role on *carrier*.

    All users — including admins — must have explicit carrier membership under
    RBAC v2. ``carrier_owner`` has the ``esign.manage`` permission.
    """
    membership_result = await db.exec(
        select(UserClientMembership).where(
            UserClientMembership.user_id == user.id,
            UserClientMembership.client_id == carrier.id,
        )
    )
    if membership_result.one_or_none() is None:
        db.add(
            UserClientMembership(
                user_id=user.id,
                client_id=carrier.id,
                access_scope="full",
            )
        )

    role_result = await db.exec(
        select(CarrierRole).where(CarrierRole.name == role_name)
    )
    role = role_result.one()

    ucr_result = await db.exec(
        select(UserCarrierRole).where(
            UserCarrierRole.user_id == user.id,
            UserCarrierRole.carrier_id == carrier.id,
            UserCarrierRole.carrier_role_id == role.id,
        )
    )
    if ucr_result.one_or_none() is None:
        db.add(
            UserCarrierRole(
                user_id=user.id,
                carrier_id=carrier.id,
                carrier_role_id=role.id,
            )
        )
    await db.commit()


async def _create_carrier(db: AsyncSession, name: str = "Test Carrier") -> Client:
    carrier = Client(
        name=name,
        usdot_number="9988771",
        driver_count=5,
        vehicle_count=5,
    )
    await carrier.save(db)
    return carrier


def _token_for(user: User) -> str:
    from datetime import timedelta

    return create_access_token(subject=user.id, expires_delta=timedelta(hours=24))


_AI_GENERATE_PATH = "/api/v1/carriers/{client_id}/esign/templates/ai-generate"
_VALID_PROMPT = "Generate a driver employment contract for a Class A CDL driver."
_MOCK_HTML = "<div style='font-family: Arial'><h1>Driver Employment Contract</h1></div>"


# ---------------------------------------------------------------------------
# Test classes
# ---------------------------------------------------------------------------


class TestAIGenerateTemplateEndpoint:
    """POST /api/v1/carriers/{client_id}/esign/templates/ai-generate"""

    @pytest.fixture(autouse=True)
    def reset_limiter(self):
        """Reset rate-limit counters before and after every test."""
        limiter.reset()
        yield
        limiter.reset()

    async def test_generate_returns_html_for_valid_prompt(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ) -> None:
        """A valid prompt from a user with esign.manage permission returns 200 + html."""
        carrier = await _create_carrier(db)
        await _give_carrier_access(db, admin_user, carrier)

        with patch(
            "src.api.v1.endpoints.esign.generate_template_html",
            new=AsyncMock(return_value=_MOCK_HTML),
        ):
            response = await client.post(
                _AI_GENERATE_PATH.format(client_id=carrier.id),
                json={"prompt": _VALID_PROMPT},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        body = response.json()
        assert body["html"] == _MOCK_HTML
        assert "generated_at" in body

    async def test_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        """Requests without a Bearer token must be rejected with 401."""
        carrier = await _create_carrier(db)

        response = await client.post(
            _AI_GENERATE_PATH.format(client_id=carrier.id),
            json={"prompt": _VALID_PROMPT},
        )

        assert response.status_code == 401

    async def test_carrier_member_without_esign_manage_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        """A carrier member holding only the 'viewer' role must receive 403.

        Uses a regular (manager system role) user, not admin, because
        admin/super_admin bypass all carrier-tier permission checks per RBAC v2.
        """
        from fleetmule_core.models.user import SystemRoleEnum

        from src.core.security import get_password_hash

        viewer_user = User(
            email="viewer_esign@example.com",
            first_name="Viewer",
            last_name="User",
            hashed_password=get_password_hash("viewer_pass_123"),
            role=SystemRoleEnum.manager,
            is_active=True,
        )
        await viewer_user.save(db)

        carrier = await _create_carrier(db, name="Viewer Test Carrier")
        # Give the user the 'viewer' role — which does NOT have esign.manage.
        await _give_carrier_access(db, viewer_user, carrier, role_name="viewer")
        token = _token_for(viewer_user)

        response = await client.post(
            _AI_GENERATE_PATH.format(client_id=carrier.id),
            json={"prompt": _VALID_PROMPT},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 403

    async def test_short_prompt_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ) -> None:
        """A prompt of fewer than 10 characters must fail Pydantic validation (422)."""
        carrier = await _create_carrier(db)
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            _AI_GENERATE_PATH.format(client_id=carrier.id),
            json={"prompt": "short"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422

    async def test_long_prompt_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ) -> None:
        """A prompt exceeding 2000 characters must fail Pydantic validation (422)."""
        carrier = await _create_carrier(db)
        await _give_carrier_access(db, admin_user, carrier)

        too_long_prompt = "A" * 2001

        response = await client.post(
            _AI_GENERATE_PATH.format(client_id=carrier.id),
            json={"prompt": too_long_prompt},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422

    async def test_rate_limit_enforced(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ) -> None:
        """The 11th request within a minute must be rejected with 429."""
        carrier = await _create_carrier(db)
        await _give_carrier_access(db, admin_user, carrier)

        url = _AI_GENERATE_PATH.format(client_id=carrier.id)
        headers = {"Authorization": f"Bearer {admin_token}"}

        with patch(
            "src.api.v1.endpoints.esign.generate_template_html",
            new=AsyncMock(return_value=_MOCK_HTML),
        ):
            for i in range(10):
                r = await client.post(
                    url,
                    json={"prompt": _VALID_PROMPT},
                    headers=headers,
                )
                assert r.status_code != 429, (
                    f"Rate limit triggered too early at request {i + 1}"
                )

            # 11th request must be blocked
            response = await client.post(
                url,
                json={"prompt": _VALID_PROMPT},
                headers=headers,
            )

        assert response.status_code == 429

    async def test_agent_failure_returns_503_with_safe_message(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ) -> None:
        """When the AI service raises, the endpoint returns 503 without leaking exception details."""
        carrier = await _create_carrier(db)
        await _give_carrier_access(db, admin_user, carrier)

        internal_detail = "internal model details"

        with patch(
            "src.api.v1.endpoints.esign.generate_template_html",
            new=AsyncMock(side_effect=RuntimeError(internal_detail)),
        ):
            response = await client.post(
                _AI_GENERATE_PATH.format(client_id=carrier.id),
                json={"prompt": _VALID_PROMPT},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 503
        body = response.json()
        # Verify that exception details do not leak in the response body
        assert internal_detail not in str(body)
        assert "detail" in body
