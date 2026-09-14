"""The single-use page a portal sign-in is typed into.

Unauthenticated by design: the setup token is the whole of the authority, so
what these check is mostly what the routes refuse and what they decline to say.
The service's own rules — single use, expiry, the attempt cap, what a value has
to look like — are tested in ``fleetmule-core`` against a real database; these
drive them through HTTP because the failure modes that belong here are the
status codes and the wording, and both are what a page and a person act on.
"""

from __future__ import annotations

import pytest
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.credential import ClientCredential
from fleetmule_core.models.permit import PermitType
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from tests.conftest import PORTAL_LOGIN_IN_CORE, requires_portal_login_core

pytestmark = requires_portal_login_core

if PORTAL_LOGIN_IN_CORE:
    #: ``_GONE`` is imported rather than restated: it is the one message every
    #: failed resolution returns, and a copy here would keep passing after the
    #: route started distinguishing them.
    from src.api.v1.endpoints.public_portal_login import _GONE as _GONE_MESSAGE
else:
    # Guarded because the endpoint reaches core symbols a pin before the
    # release does not have, and a module-scope ``ImportError`` is a
    # *collection* error: pytest aborts the whole run on one, so the file
    # written to prove this feature degrades gracefully would be what makes
    # every other test in the repo unrunnable for the length of the window.
    # The marker above skips every test here, so the value is never read.
    _GONE_MESSAGE = ""

PASSWORD = "correct horse battery staple"


async def _start(db: AsyncSession, carrier: Carrier, user, **kwargs) -> tuple:
    from fleetmule_core.models.portal_login_setup import PortalLoginSetupChannel
    from fleetmule_core.services import portal_login_service

    session, token = await portal_login_service.start_setup_session(
        db,
        client_id=carrier.id,
        permit_type=kwargs.pop("permit_type", PermitType.oregon),
        channel=PortalLoginSetupChannel.web,
        requested_by_user_id=user.id,
        target_user_id=user.id,
        **kwargs,
    )
    await db.commit()
    return session, token


@pytest.fixture()
async def carrier(db: AsyncSession) -> Carrier:
    carrier = Carrier(name="Acme Logistics", usdot_number="DOT-PPL-1")
    await carrier.save(db)
    return carrier


class TestReadingTheSetup:
    async def test_it_names_the_portal_and_the_fields(
        self, client: AsyncClient, db: AsyncSession, carrier: Carrier, test_user
    ) -> None:
        _session, token = await _start(
            db, carrier, test_user, permit_type=PermitType.new_mexico
        )

        response = await client.get(f"/api/v1/public/portal-login/{token}")

        assert response.status_code == 200
        body = response.json()
        assert body["portal"] == "New Mexico TAP"
        assert body["fields"] == ["password", "totp_secret"]

    async def test_it_says_nothing_about_the_carrier(
        self, client: AsyncClient, db: AsyncSession, carrier: Carrier, test_user
    ) -> None:
        """A link is a bearer token; whoever holds one learns only the portal."""
        _session, token = await _start(db, carrier, test_user)

        body = (await client.get(f"/api/v1/public/portal-login/{token}")).json()

        assert "Acme" not in str(body)
        assert str(carrier.id) not in str(body.get("portal", ""))
        assert set(body) == {"portal", "permit_type", "fields", "expires_at"}

    async def test_an_unknown_token_is_a_plain_404(
        self, client: AsyncClient, carrier: Carrier
    ) -> None:
        response = await client.get("/api/v1/public/portal-login/not-a-real-token")
        assert response.status_code == 404
        assert "no longer valid" in response.json()["detail"]

    async def test_a_used_link_answers_exactly_the_same_404(
        self, client: AsyncClient, db: AsyncSession, carrier: Carrier, test_user
    ) -> None:
        """Expired, used and never-existed must be indistinguishable.

        Telling them apart confirms to somebody holding a guessed string that a
        setup for *some* carrier exists, and the next step is identical in all
        three cases.
        """
        _session, token = await _start(db, carrier, test_user)
        await client.post(
            f"/api/v1/public/portal-login/{token}",
            json={"values": {"password": PASSWORD}},
        )

        used = await client.get(f"/api/v1/public/portal-login/{token}")
        unknown = await client.get("/api/v1/public/portal-login/never-existed")

        assert used.status_code == unknown.status_code == 404
        assert used.json() == unknown.json()


class TestSubmitting:
    async def test_it_stores_the_login_and_retires_the_link(
        self, client: AsyncClient, db: AsyncSession, carrier: Carrier, test_user
    ) -> None:
        _session, token = await _start(db, carrier, test_user, username="acct-9")

        response = await client.post(
            f"/api/v1/public/portal-login/{token}",
            json={"values": {"password": PASSWORD}},
        )

        assert response.status_code == 200
        assert response.json() == {"portal": "Oregon Trucking Online", "created": True}

        stored = (
            (
                await db.execute(
                    select(ClientCredential).where(
                        ClientCredential.client_id == carrier.id
                    )
                )
            )
            .scalars()
            .all()
        )
        assert [c.password for c in stored] == [PASSWORD]
        assert stored[0].username == "acct-9"

        again = await client.post(
            f"/api/v1/public/portal-login/{token}",
            json={"values": {"password": "second try"}},
        )
        assert again.status_code == 404

    async def test_the_response_never_echoes_the_value(
        self, client: AsyncClient, db: AsyncSession, carrier: Carrier, test_user
    ) -> None:
        _session, token = await _start(db, carrier, test_user)

        response = await client.post(
            f"/api/v1/public/portal-login/{token}",
            json={"values": {"password": PASSWORD}},
        )

        assert PASSWORD not in response.text

    async def test_a_refusal_never_echoes_the_value_either(
        self, client: AsyncClient, db: AsyncSession, carrier: Carrier, test_user
    ) -> None:
        """The one place a rejected secret could leak is the sentence about it."""
        _session, token = await _start(
            db, carrier, test_user, permit_type=PermitType.new_mexico
        )

        response = await client.post(
            f"/api/v1/public/portal-login/{token}",
            json={"values": {"password": PASSWORD, "totp_secret": "hunter2!!"}},
        )

        assert response.status_code == 422
        assert "hunter2" not in response.text
        assert "A-Z" in response.json()["detail"]

    async def test_a_missing_field_is_refused_rather_than_half_stored(
        self, client: AsyncClient, db: AsyncSession, carrier: Carrier, test_user
    ) -> None:
        """A New Mexico login without its authenticator seed is not a login."""
        _session, token = await _start(
            db, carrier, test_user, permit_type=PermitType.new_mexico
        )

        response = await client.post(
            f"/api/v1/public/portal-login/{token}",
            json={"values": {"password": PASSWORD}},
        )

        assert response.status_code == 422
        stored = (
            (
                await db.execute(
                    select(ClientCredential).where(
                        ClientCredential.client_id == carrier.id
                    )
                )
            )
            .scalars()
            .all()
        )
        assert stored == []

    async def test_a_field_the_portal_does_not_use_is_refused(
        self, client: AsyncClient, db: AsyncSession, carrier: Carrier, test_user
    ) -> None:
        _session, token = await _start(db, carrier, test_user)

        response = await client.post(
            f"/api/v1/public/portal-login/{token}",
            json={"values": {"password": PASSWORD, "totp_secret": "ABCDEFGH"}},
        )

        assert response.status_code == 422

    async def test_a_body_of_many_keys_is_refused_by_the_schema(
        self, client: AsyncClient, db: AsyncSession, carrier: Carrier, test_user
    ) -> None:
        """The per-value ceiling bounds each secret, not the body they arrive in."""
        _session, token = await _start(db, carrier, test_user)

        response = await client.post(
            f"/api/v1/public/portal-login/{token}",
            json={"values": {f"field_{n}": "x" for n in range(50)}},
        )

        assert response.status_code == 422

    async def test_a_name_that_is_not_a_login_field_at_all_is_refused(
        self, client: AsyncClient, db: AsyncSession, carrier: Carrier, test_user
    ) -> None:
        _session, token = await _start(db, carrier, test_user)

        response = await client.post(
            f"/api/v1/public/portal-login/{token}",
            json={"values": {"favourite_colour": "green"}},
        )

        assert response.status_code == 422
        assert "sign-in field" in response.json()["detail"]

    async def test_the_attempt_cap_kills_the_link(
        self, client: AsyncClient, db: AsyncSession, carrier: Carrier, test_user
    ) -> None:
        """Refusals are counted, and the one that reaches the cap closes it.

        The 404 that follows is deliberate rather than a lost distinction: this
        surface tells a token-holder nothing about the token, and "ask for a
        new one" is the right next step whether the link expired, was used, or
        was ground at.
        """
        from fleetmule_core.services import portal_login_service

        _session, token = await _start(
            db, carrier, test_user, permit_type=PermitType.new_mexico
        )
        bad = {"values": {"password": PASSWORD, "totp_secret": "!!!"}}
        for _ in range(portal_login_service.MAX_SETUP_ATTEMPTS - 1):
            refused = await client.post(
                f"/api/v1/public/portal-login/{token}", json=bad
            )
            assert refused.status_code == 422
            assert "last try" not in refused.json()["detail"]

        # The attempt that reaches the cap says so, rather than leaving the
        # caller to discover it on a retry whose only outcome is "expired".
        # A 422 has already confirmed the token was real, so this withholds
        # nothing the neutral 404 protects.
        last = await client.post(f"/api/v1/public/portal-login/{token}", json=bad)
        assert last.status_code == 422
        assert "last try" in last.json()["detail"]

        response = await client.post(f"/api/v1/public/portal-login/{token}", json=bad)

        assert response.status_code == 404
        assert response.json()["detail"] == _GONE_MESSAGE

    async def test_a_good_value_after_a_refusal_still_works(
        self, client: AsyncClient, db: AsyncSession, carrier: Carrier, test_user
    ) -> None:
        """The cap must not be the only side of the guard that is tested.

        A link closed by one mistyped value would be far worse than one that
        can be ground at, and both sides live in the same counter.
        """
        _session, token = await _start(
            db, carrier, test_user, permit_type=PermitType.new_mexico
        )
        await client.post(
            f"/api/v1/public/portal-login/{token}",
            json={"values": {"password": PASSWORD, "totp_secret": "!!!"}},
        )

        response = await client.post(
            f"/api/v1/public/portal-login/{token}",
            json={
                "values": {"password": PASSWORD, "totp_secret": "szi4 ii2s gm3o 5qhl"}
            },
        )

        assert response.status_code == 200


def test_the_registry_name_this_router_reads_is_really_there() -> None:
    """The ``getattr`` shim resolves the real enum, not its fallback.

    ``public_portal_login`` reads ``PortalLoginField`` off the registry so the
    module still imports at a pin that predates it. A default answers the same
    ``None`` for a *rename* as for "not shipped yet", and the router would then
    422 every submission — so the shim needs a test keyed on the feature having
    shipped, which is what the module-level marker above makes this.
    """
    from fleetmule_core.integrations.permits.registry import PortalLoginField

    from src.api.v1.endpoints import public_portal_login

    assert public_portal_login.PortalLoginField is PortalLoginField


class TestItIsNotOnTheAgentSurface:
    def test_neither_route_carries_an_agent_tag(self) -> None:
        """The body carries the password this whole feature keeps from a model.

        ``test_agent_credential_exposure.py`` would catch a tag here on its own;
        this says so at the routes, where somebody adding one is looking.
        """
        from fastapi.routing import APIRoute

        from src.main import app

        routes = [
            route
            for route in app.routes
            if isinstance(route, APIRoute)
            and route.path.startswith("/api/v1/public/portal-login")
        ]
        assert len(routes) == 2, "the public portal-login routes are not mounted"
        for route in routes:
            assert not any(tag.startswith("agent:") for tag in (route.tags or []))


class TestACarrierThatIsGone:
    """A soft delete leaves the setup, the vault and the memberships in place.

    So nothing this route checks refuses on its own — the token still resolves
    and the session is still open. Core's own guard is what stops the password
    landing in a deleted tenant, and this is the half that says the refusal
    reaches the caller as the same neutral 404 as any other.
    """

    async def test_the_link_stops_working(
        self, client: AsyncClient, db: AsyncSession, carrier: Carrier, test_user
    ) -> None:
        from datetime import UTC, datetime

        _session, token = await _start(db, carrier, test_user)
        carrier.deleted_at = datetime.now(UTC)
        await carrier.save(db)

        response = await client.post(
            f"/api/v1/public/portal-login/{token}",
            json={"values": {"password": PASSWORD}},
        )

        assert response.status_code == 404
        assert response.json()["detail"] == _GONE_MESSAGE
        stored = (
            (
                await db.execute(
                    select(ClientCredential).where(
                        ClientCredential.client_id == carrier.id
                    )
                )
            )
            .scalars()
            .all()
        )
        assert stored == []
