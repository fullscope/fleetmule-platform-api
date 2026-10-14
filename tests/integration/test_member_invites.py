"""Invitations end to end, and the accounts made for someone (ENG-1024,
ENG-1025, ENG-1026, ENG-1032).

What inviting used to do is what these pin it no longer does: give an existing
account a role with nothing sent to them, name them in the response, and email
a new address a working password that never expired.
"""

from __future__ import annotations

import urllib.parse
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

import jwt
import pytest
from fleetmule_core.integrations.email.base import BaseEmailService
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_invite import CarrierInvite
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash
from src.middleware.logging_middleware import redact_path
from src.settings import get_settings

_EMAIL = "fleetmule_core.integrations.email.get_email_service"
_GONE = "This invitation is no longer valid. Ask for a new one."
_STRONG = "Str0ng-Passw0rd!x"


def _auth(user: User) -> dict[str, str]:
    token = create_access_token(subject=user.id, expires_delta=timedelta(hours=1))
    return {"Authorization": f"Bearer {token}"}


async def _user(db: AsyncSession, email: str, **fields) -> User:
    user = User(
        email=email,
        first_name=fields.pop("first_name", "Pat"),
        hashed_password=fields.pop("hashed_password", get_password_hash("x-Pass-123!")),
        role=fields.pop("role", SystemRoleEnum.user),
        **fields,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return user


async def _carrier_with_owner(db: AsyncSession, usdot: str) -> tuple[Client, User]:
    carrier = Client(name=f"Carrier {usdot}", usdot_number=usdot)
    db.add(carrier)
    await db.commit()
    owner = await _user(db, f"owner-{usdot}@example.com", first_name="Olive")
    await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
    await db.commit()
    return carrier, owner


async def _invite(
    client: AsyncClient,
    carrier: Client,
    inviter: User,
    email: str,
    role: str = "viewer",
) -> tuple[dict, str | None]:
    """Invite through the route; returns the response body and the token the
    email carried (None when nothing was sent)."""
    sent = MagicMock(spec=BaseEmailService)
    with patch(_EMAIL, return_value=sent):
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/invite",
            headers=_auth(inviter),
            json={"email": email, "carrier_role_name": role},
        )
    assert response.status_code == 201, response.text
    if not sent.send_carrier_invite.called:
        return response.json(), None
    url = sent.send_carrier_invite.call_args.kwargs["accept_url"]
    return response.json(), url.rsplit("/", 1)[-1]


async def _roles(db: AsyncSession, user_id: int, carrier_id: int) -> int:
    return len(
        (
            await db.exec(
                select(UserCarrierRole.id).where(
                    UserCarrierRole.user_id == user_id,
                    UserCarrierRole.carrier_id == carrier_id,
                )
            )
        ).all()
    )


class TestInviting:
    @pytest.mark.asyncio
    async def test_the_answer_is_the_same_for_an_account_and_a_new_address(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier, owner = await _carrier_with_owner(db, "INV000001")
        await _user(db, "known@example.com")

        known, known_token = await _invite(client, carrier, owner, "known@example.com")
        new, new_token = await _invite(client, carrier, owner, "new@example.com")

        assert set(known) == set(new)
        assert known["status"] == new["status"] == "pending"
        assert known_token and new_token

    @pytest.mark.asyncio
    async def test_a_role_beyond_the_inviter_is_refused_naming_what_they_lack(
        self, client: AsyncClient, db: AsyncSession
    ):
        """ENG-1025, at invite time rather than at acceptance a week later."""
        carrier, owner = await _carrier_with_owner(db, "INV000002")
        admin = await _user(db, "admin-2@example.com")
        await assign_carrier_role(
            db,
            user=admin,
            carrier_id=carrier.id,
            role_name="carrier_admin",
            actor=owner,
        )
        await db.commit()

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/invite",
            headers=_auth(admin),
            json={"email": "x@example.com", "carrier_role_name": "billing_manager"},
        )

        assert response.status_code == 403, response.text
        assert "billing_manager" in response.json()["detail"]
        assert (await db.exec(select(CarrierInvite))).all() == []

    @pytest.mark.asyncio
    async def test_a_failure_answers_a_fixed_message(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier, owner = await _carrier_with_owner(db, "INV000003")

        with patch(
            "fleetmule_core.services.carrier_invite_service.create_invite",
            side_effect=RuntimeError("db said: secret parameters"),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/members/invite",
                headers=_auth(owner),
                json={"email": "x@example.com", "carrier_role_name": "viewer"},
            )

        assert response.status_code == 500
        assert "secret" not in response.text


class TestManagingInvites:
    @pytest.mark.asyncio
    async def test_list_resend_and_withdraw(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier, owner = await _carrier_with_owner(db, "INV000010")
        invite, first_token = await _invite(client, carrier, owner, "p@example.com")
        base = f"/api/v1/carriers/{carrier.id}/members/invites"

        listed = await client.get(base, headers=_auth(owner))
        assert [i["id"] for i in listed.json()] == [invite["id"]]

        sent = MagicMock(spec=BaseEmailService)
        with patch(_EMAIL, return_value=sent):
            resent = await client.post(
                f"{base}/{invite['id']}/resend", headers=_auth(owner)
            )
        assert resent.status_code == 200, resent.text
        assert resent.json()["id"] == invite["id"]
        second_token = sent.send_carrier_invite.call_args.kwargs["accept_url"].rsplit(
            "/", 1
        )[-1]
        assert second_token != first_token
        old = await client.get(f"/api/v1/public/invites/{first_token}")
        assert old.status_code == 404

        withdrawn = await client.delete(f"{base}/{invite['id']}", headers=_auth(owner))
        assert withdrawn.status_code == 204
        assert (await client.get(base, headers=_auth(owner))).json() == []
        dead = await client.get(f"/api/v1/public/invites/{second_token}")
        assert dead.status_code == 404
        again = await client.delete(f"{base}/{invite['id']}", headers=_auth(owner))
        assert again.status_code == 404

    @pytest.mark.asyncio
    async def test_another_carriers_invite_is_not_found_here(
        self, client: AsyncClient, db: AsyncSession
    ):
        mine, me = await _carrier_with_owner(db, "INV000011")
        theirs, them = await _carrier_with_owner(db, "INV000012")
        invite, _token = await _invite(client, theirs, them, "q@example.com")
        base = f"/api/v1/carriers/{mine.id}/members/invites/{invite['id']}"

        assert (await client.delete(base, headers=_auth(me))).status_code == 404
        assert (
            await client.post(f"{base}/resend", headers=_auth(me))
        ).status_code == 404
        still = await client.get(
            f"/api/v1/carriers/{theirs.id}/members/invites", headers=_auth(them)
        )
        assert [i["id"] for i in still.json()] == [invite["id"]]

    @pytest.mark.asyncio
    async def test_a_viewer_cannot_see_or_manage_invites(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier, owner = await _carrier_with_owner(db, "INV000013")
        viewer = await _user(db, "viewer-13@example.com")
        await assign_carrier_role(
            db, user=viewer, carrier_id=carrier.id, role_name="viewer", actor=owner
        )
        await db.commit()
        invite, _token = await _invite(client, carrier, owner, "r@example.com")
        base = f"/api/v1/carriers/{carrier.id}/members/invites"

        assert (await client.get(base, headers=_auth(viewer))).status_code == 403
        assert (
            await client.delete(f"{base}/{invite['id']}", headers=_auth(viewer))
        ).status_code == 403


class TestAcceptingSignedIn:
    @pytest.mark.asyncio
    async def test_the_invited_account_joins_once(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier, owner = await _carrier_with_owner(db, "INV000020")
        person = await _user(db, "Join@Example.com")
        _invite_body, token = await _invite(client, carrier, owner, "join@example.com")
        assert await _roles(db, person.id, carrier.id) == 0

        joined = await client.post(
            f"/api/v1/invites/{token}/accept", headers=_auth(person)
        )
        again = await client.post(
            f"/api/v1/invites/{token}/accept", headers=_auth(person)
        )

        assert joined.status_code == 200, joined.text
        assert joined.json() == {
            "carrier_id": carrier.id,
            "carrier_name": carrier.name,
            "role": "viewer",
        }
        assert again.status_code == 404
        assert again.json()["detail"] == _GONE
        assert await _roles(db, person.id, carrier.id) == 1

    @pytest.mark.asyncio
    async def test_another_account_cannot_use_the_link(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier, owner = await _carrier_with_owner(db, "INV000021")
        await _user(db, "meant@example.com")
        other = await _user(db, "other@example.com")
        _body, token = await _invite(client, carrier, owner, "meant@example.com")

        response = await client.post(
            f"/api/v1/invites/{token}/accept", headers=_auth(other)
        )

        assert response.status_code == 403
        assert await _roles(db, other.id, carrier.id) == 0

    @pytest.mark.asyncio
    async def test_accepting_needs_a_sign_in(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier, owner = await _carrier_with_owner(db, "INV000022")
        _body, token = await _invite(client, carrier, owner, "s@example.com")

        response = await client.post(f"/api/v1/invites/{token}/accept")

        assert response.status_code == 401


class TestThePublicPage:
    @pytest.mark.asyncio
    async def test_the_preview_says_whether_to_sign_in(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier, owner = await _carrier_with_owner(db, "INV000030")
        await _user(db, "has@example.com")
        _a, has_token = await _invite(client, carrier, owner, "has@example.com")
        _b, new_token = await _invite(client, carrier, owner, "none@example.com")

        has = (await client.get(f"/api/v1/public/invites/{has_token}")).json()
        new = (await client.get(f"/api/v1/public/invites/{new_token}")).json()

        assert (has["carrier_name"], has["role"], has["email"]) == (
            carrier.name,
            "viewer",
            "has@example.com",
        )
        assert (has["account_exists"], new["account_exists"]) == (True, False)

    @pytest.mark.asyncio
    async def test_an_unknown_and_an_expired_link_are_the_same_404(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier, owner = await _carrier_with_owner(db, "INV000031")
        _body, token = await _invite(client, carrier, owner, "t@example.com")
        invite = (await db.exec(select(CarrierInvite))).one()
        invite.expires_at = datetime.now(UTC) - timedelta(seconds=1)
        db.add(invite)
        await db.commit()

        expired = await client.get(f"/api/v1/public/invites/{token}")
        unknown = await client.get("/api/v1/public/invites/not-a-real-token")

        assert expired.status_code == unknown.status_code == 404
        assert expired.json() == unknown.json() == {"detail": _GONE}

    @pytest.mark.asyncio
    async def test_a_new_address_chooses_its_password_and_signs_in_with_it(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier, owner = await _carrier_with_owner(db, "INV000032")
        _body, token = await _invite(client, carrier, owner, "fresh@example.com")

        created = await client.post(
            f"/api/v1/public/invites/{token}/accept-new",
            json={"first_name": "Fresh", "last_name": "Hire", "password": _STRONG},
        )
        login = await client.post(
            "/api/v1/auth/login",
            data={"username": "fresh@example.com", "password": _STRONG},
        )
        again = await client.post(
            f"/api/v1/public/invites/{token}/accept-new",
            json={"first_name": "X", "password": _STRONG},
        )

        assert created.status_code == 201, created.text
        assert created.json()["carrier_id"] == carrier.id
        assert login.status_code == 200, login.text
        assert "access_token" in login.json()
        user = (
            await db.exec(select(User).where(User.email == "fresh@example.com"))
        ).one()
        assert (user.first_name, user.last_name) == ("Fresh", "Hire")
        assert await _roles(db, user.id, carrier.id) == 1
        assert again.status_code == 404

    @pytest.mark.asyncio
    async def test_an_existing_account_is_never_given_a_password_here(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier, owner = await _carrier_with_owner(db, "INV000033")
        existing = await _user(db, "taken@example.com")
        before = existing.hashed_password
        _body, token = await _invite(client, carrier, owner, "taken@example.com")

        response = await client.post(
            f"/api/v1/public/invites/{token}/accept-new",
            json={"first_name": "Mallory", "password": _STRONG},
        )

        assert response.status_code == 409
        await db.refresh(existing)
        assert existing.hashed_password == before
        assert await _roles(db, existing.id, carrier.id) == 0

    @pytest.mark.asyncio
    async def test_a_weak_password_is_refused_and_the_link_still_works(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier, owner = await _carrier_with_owner(db, "INV000034")
        _body, token = await _invite(client, carrier, owner, "weak@example.com")

        weak = await client.post(
            f"/api/v1/public/invites/{token}/accept-new",
            json={"first_name": "W", "password": "short"},
        )

        assert weak.status_code == 422
        assert (await client.get(f"/api/v1/public/invites/{token}")).status_code == 200

    def test_the_access_log_never_carries_an_invite_token(self):
        assert redact_path("/api/v1/public/invites/abc123") == (
            "/api/v1/public/invites/<redacted>"
        )
        assert redact_path("/api/v1/public/invites/abc123/accept-new") == (
            "/api/v1/public/invites/<redacted>/accept-new"
        )
        assert redact_path("/api/v1/invites/abc123/accept") == (
            "/api/v1/invites/<redacted>/accept"
        )


def test_the_frontend_link_shape_is_the_web_apps_route():
    """fm-web serves the page at /invite/:token."""
    from src.api.v1.endpoints.member_invites import _accept_url

    assert _accept_url("tok") == (
        f"{get_settings().FRONTEND_BASE_URL.rstrip('/')}/invite/tok"
    )


class TestInvitePreviewRateLimit:
    """The preview has its own limit, not the binder's."""

    @pytest.fixture(autouse=True)
    def reset_limiter(self):
        from src.api.v1.endpoints.auth import limiter

        limiter.reset()
        yield
        limiter.reset()

    async def test_the_preview_follows_its_own_setting(
        self, client: AsyncClient, monkeypatch
    ):
        from src.settings import get_settings

        settings = get_settings()
        monkeypatch.setattr(settings, "PUBLIC_RATE_LIMIT_INVITE", "2/minute")
        monkeypatch.setattr(settings, "PUBLIC_RATE_LIMIT_BINDER", "100/minute")

        codes = [
            (await client.get("/api/v1/public/invites/not-a-real-token")).status_code
            for _ in range(3)
        ]

        assert codes == [404, 404, 429]
