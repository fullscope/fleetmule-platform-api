"""Molly's digest over the API: a person's settings for it, and opening one.

Who is due a digest and what it says are fleetmule-core's, and its own suite
covers them; the hourly pass and the rewrite are ``tests/workers``'. This file
covers the routes: what they accept, what they refuse, who may open a digest,
the click-through they record, and which of them an agent can reach.

Skipped until the pinned ``fleetmule-core`` carries the digest: importing the
missing module at file scope would be a collection error, which aborts the
whole run rather than this file.
"""

import pytest

pytest.importorskip(
    "fleetmule_core.services.agent_digest",
    reason="fleetmule-core pin predates Molly's digest",
)

from datetime import UTC, date, datetime, timedelta  # noqa: E402

from fastapi.routing import APIRoute  # noqa: E402
from fleetmule_core.models.agent_digest import (  # noqa: E402
    AgentDigest,
    AgentDigestStatus,
    DigestFrequency,
)
from fleetmule_core.models.carrier import Carrier as Client  # noqa: E402
from fleetmule_core.models.carrier_role import CarrierRole  # noqa: E402
from fleetmule_core.models.user import User  # noqa: E402
from fleetmule_core.models.user_carrier_role import UserCarrierRole  # noqa: E402
from httpx import AsyncClient  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402
from sqlmodel import select  # noqa: E402

from src.api.agent_action import AGENT_ACTION_KEY  # noqa: E402
from src.core.security import create_access_token  # noqa: E402
from tests.conftest import give_carrier_access  # noqa: E402

PREFS_URL = "/api/v1/users/me/digest-preferences"
NOW = datetime(2026, 9, 14, 13, 0, tzinfo=UTC)

DEFAULTS = {
    "frequency": None,
    "hour": 7,
    "timezone": "America/Chicago",
    "saved": False,
    "enabled": False,
}


def _auth(user: User) -> dict[str, str]:
    token = create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
    )
    return {"Authorization": f"Bearer {token}"}


def _digest_url(digest_id: int) -> str:
    return f"/api/v1/users/me/agent-digests/{digest_id}"


async def _user(db: AsyncSession, email: str) -> User:
    user = User(email=email, first_name=email.split("@")[0], is_active=True)
    await user.save(db)
    return user


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(
        name="Digest Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


async def _digest(
    db: AsyncSession,
    user: User,
    carrier: Client,
    *,
    status: AgentDigestStatus = AgentDigestStatus.sent,
) -> AgentDigest:
    digest = AgentDigest(
        user_id=user.id,
        client_id=carrier.id,
        digest_date=date(2026, 9, 14),
        frequency=DigestFrequency.daily,
        status=status,
        window_start=NOW - timedelta(days=1),
        window_end=NOW,
        notified_at=NOW,
        sections=[
            {
                "key": "needs_you",
                "title": "Waiting on you",
                "total": 1,
                "url": f"/molly/approvals?carrier={carrier.id}",
                "items": [
                    {
                        "text": "Order an MVR",
                        "url": f"/molly/approvals?carrier={carrier.id}&action=7",
                    }
                ],
            }
        ],
    )
    await digest.save(db)
    return digest


def _routes(path: str) -> dict[str, APIRoute]:
    from src.main import app  # noqa: PLC0415

    found = {
        method: route
        for route in app.routes
        if isinstance(route, APIRoute) and route.path == path
        for method in route.methods
    }
    assert found, f"nothing is mounted at {path}"
    return found


class TestPreferences:
    @pytest.mark.asyncio
    async def test_someone_who_never_chose_is_on_the_defaults(
        self, client: AsyncClient, db: AsyncSession
    ) -> None:
        user = await _user(db, "defaults@example.com")

        response = await client.get(PREFS_URL, headers=_auth(user))

        assert response.status_code == 200
        assert response.json() == DEFAULTS

    @pytest.mark.asyncio
    async def test_a_change_is_saved_and_what_was_not_sent_is_kept(
        self, client: AsyncClient, db: AsyncSession
    ) -> None:
        user = await _user(db, "saver@example.com")

        first = await client.put(
            PREFS_URL,
            json={"frequency": "weekly", "hour": 6, "timezone": "Europe/Berlin"},
            headers=_auth(user),
        )
        second = await client.put(PREFS_URL, json={"hour": 9}, headers=_auth(user))
        read_back = await client.get(PREFS_URL, headers=_auth(user))

        assert first.status_code == 200
        assert second.json() == {
            "frequency": "weekly",
            "hour": 9,
            "timezone": "Europe/Berlin",
            "saved": True,
            "enabled": False,
        }
        assert read_back.json() == second.json()

    @pytest.mark.asyncio
    async def test_a_null_frequency_goes_back_to_the_default_by_role(
        self, client: AsyncClient, db: AsyncSession
    ) -> None:
        user = await _user(db, "reset@example.com")
        await client.put(PREFS_URL, json={"frequency": "off"}, headers=_auth(user))

        response = await client.put(
            PREFS_URL, json={"frequency": None}, headers=_auth(user)
        )

        assert response.status_code == 200
        assert response.json()["frequency"] is None
        assert response.json()["saved"] is True

    @pytest.mark.asyncio
    async def test_a_null_hour_or_zone_goes_back_to_its_default(
        self, client: AsyncClient, db: AsyncSession
    ) -> None:
        user = await _user(db, "unset@example.com")
        await client.put(
            PREFS_URL,
            json={"hour": 6, "timezone": "Europe/Berlin"},
            headers=_auth(user),
        )

        response = await client.put(
            PREFS_URL, json={"hour": None, "timezone": None}, headers=_auth(user)
        )

        assert response.status_code == 200
        assert response.json() == {**DEFAULTS, "saved": True}

    @pytest.mark.asyncio
    async def test_a_request_with_no_body_is_told_what_to_send(
        self, client: AsyncClient, db: AsyncSession
    ) -> None:
        """The body may be left out, so an agent that sends none gets a refusal
        naming the fields rather than a missing-body error."""
        user = await _user(db, "nobody@example.com")

        response = await client.put(PREFS_URL, headers=_auth(user))
        read_back = await client.get(PREFS_URL, headers=_auth(user))

        assert response.status_code == 422
        assert "frequency" in response.json()["detail"]
        assert read_back.json() == DEFAULTS

    @pytest.mark.asyncio
    async def test_enabled_says_whether_this_platform_sends_digests(
        self, client: AsyncClient, db: AsyncSession, monkeypatch
    ) -> None:
        from types import SimpleNamespace  # noqa: PLC0415

        from src.api.v1.endpoints import agent_digests as endpoint  # noqa: PLC0415

        user = await _user(db, "enabled@example.com")
        monkeypatch.setattr(
            endpoint,
            "get_settings",
            lambda: SimpleNamespace(AGENT_DIGESTS_ENABLED=True),
        )

        response = await client.get(PREFS_URL, headers=_auth(user))

        assert response.json()["enabled"] is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "body",
        [
            {"timezone": "Mars/Olympus_Mons"},
            {"timezone": ""},
            {"hour": 24},
            {"hour": -1},
            {"frequency": "hourly"},
            # Naming nothing would still turn ``saved`` on for good.
            {},
            # Refused rather than ignored: an agent told "saved" about a
            # setting that does not exist would report a change nobody made.
            {"colour": "blue"},
        ],
    )
    async def test_what_the_pass_could_not_use_is_refused_and_nothing_is_saved(
        self, client: AsyncClient, db: AsyncSession, body: dict
    ) -> None:
        user = await _user(db, "refused@example.com")

        response = await client.put(PREFS_URL, json=body, headers=_auth(user))
        read_back = await client.get(PREFS_URL, headers=_auth(user))

        assert response.status_code == 422
        assert read_back.json() == DEFAULTS

    @pytest.mark.asyncio
    async def test_an_agent_may_read_and_change_them_as_the_person(self) -> None:
        routes = _routes(PREFS_URL)

        for method in ("GET", "PUT"):
            assert "agent:user_prefs" in routes[method].tags, method
        assert routes["PUT"].openapi_extra == {AGENT_ACTION_KEY: "update_settings"}


class TestOpeningADigest:
    @pytest.mark.asyncio
    async def test_its_reader_opens_it_and_the_first_open_is_recorded(
        self, client: AsyncClient, db: AsyncSession
    ) -> None:
        user = await _user(db, "reader@example.com")
        carrier = await _carrier(db, "DIGESTAPI1")
        await give_carrier_access(db, user, carrier)
        digest = await _digest(db, user, carrier)

        first = await client.get(_digest_url(digest.id), headers=_auth(user))
        again = await client.get(_digest_url(digest.id), headers=_auth(user))

        assert first.status_code == 200
        body = first.json()
        assert (body["carrier_id"], body["carrier_name"]) == (
            carrier.id,
            "Digest Carrier",
        )
        assert body["sections"][0]["items"] == [
            {
                "text": "Order an MVR",
                "url": f"/molly/approvals?carrier={carrier.id}&action=7",
            }
        ]
        assert body["opened_at"] is not None
        assert again.json()["opened_at"] == body["opened_at"]

    @pytest.mark.parametrize(
        "status",
        [
            AgentDigestStatus.pending,
            AgentDigestStatus.withheld,
            AgentDigestStatus.empty,
            AgentDigestStatus.failed,
        ],
    )
    @pytest.mark.asyncio
    async def test_a_digest_that_was_never_sent_is_not_readable(
        self, client: AsyncClient, db: AsyncSession, status: AgentDigestStatus
    ) -> None:
        """``sent`` is the only readable status.

        ``pending`` is mid-pass, ``empty`` was never worth sending, and
        ``withheld`` was deliberately not sent — the reader switched the digest
        off, or it passed its delivery deadline. Serving any of them by URL
        hands back something nobody delivered, and stamps ``opened_at`` on it,
        so the click-through the column measures counts a digest that was never
        put in front of anyone.
        """
        user = await _user(db, f"never-sent-{status.value}@example.com")
        carrier = await _carrier(db, f"DIGESTNS{status.value[:3].upper()}")
        await give_carrier_access(db, user, carrier)
        digest = await _digest(db, user, carrier, status=status)

        response = await client.get(_digest_url(digest.id), headers=_auth(user))

        assert response.status_code == 404
        await db.refresh(digest)
        assert digest.opened_at is None, "a refused read still recorded an open"

    @pytest.mark.asyncio
    async def test_nobody_else_can_open_it_or_count_as_its_click_through(
        self, client: AsyncClient, db: AsyncSession
    ) -> None:
        reader = await _user(db, "owner-of-it@example.com")
        colleague = await _user(db, "colleague@example.com")
        carrier = await _carrier(db, "DIGESTAPI2")
        await give_carrier_access(db, reader, carrier)
        await give_carrier_access(db, colleague, carrier)
        digest = await _digest(db, reader, carrier)

        response = await client.get(_digest_url(digest.id), headers=_auth(colleague))

        assert response.status_code == 404
        await db.refresh(digest)
        assert digest.opened_at is None

    @pytest.mark.asyncio
    async def test_a_reader_who_left_the_carrier_can_no_longer_open_it(
        self, client: AsyncClient, db: AsyncSession
    ) -> None:
        reader = await _user(db, "leaver@example.com")
        carrier = await _carrier(db, "DIGESTAPI3")
        await give_carrier_access(db, reader, carrier)
        digest = await _digest(db, reader, carrier)
        for membership in (
            await db.exec(
                select(UserCarrierRole).where(UserCarrierRole.user_id == reader.id)
            )
        ).all():
            await db.delete(membership)
        await db.commit()

        response = await client.get(_digest_url(digest.id), headers=_auth(reader))

        assert response.status_code == 404
        await db.refresh(digest)
        assert digest.opened_at is None

    @pytest.mark.asyncio
    async def test_a_member_whose_role_grants_nothing_still_opens_their_own(
        self, client: AsyncClient, db: AsyncSession
    ) -> None:
        """Membership is the rule core built the digest under, and a carrier may
        author a role that grants no permission at all; its holder is still one
        of that carrier's people."""
        reader = await _user(db, "no-permissions@example.com")
        carrier = await _carrier(db, "DIGESTAPI4")
        role = CarrierRole(name="observer", carrier_id=carrier.id)
        await role.save(db)
        await UserCarrierRole(
            user_id=reader.id, carrier_id=carrier.id, carrier_role_id=role.id
        ).save(db)
        digest = await _digest(db, reader, carrier)

        response = await client.get(_digest_url(digest.id), headers=_auth(reader))

        assert response.status_code == 200, response.text
        assert response.json()["opened_at"] is not None

    @pytest.mark.asyncio
    async def test_a_digest_whose_carrier_was_deleted_is_gone_with_it(
        self, client: AsyncClient, db: AsyncSession
    ) -> None:
        reader = await _user(db, "deleted-carrier@example.com")
        carrier = await _carrier(db, "DIGESTAPI5")
        await give_carrier_access(db, reader, carrier)
        digest = await _digest(db, reader, carrier)
        carrier.deleted_at = NOW
        await carrier.save(db)

        response = await client.get(_digest_url(digest.id), headers=_auth(reader))

        assert response.status_code == 404
        await db.refresh(digest)
        assert digest.opened_at is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("digest_id", "code"), [(999_999, 404), (2**31, 422)])
    async def test_an_id_no_digest_has(
        self, client: AsyncClient, db: AsyncSession, digest_id: int, code: int
    ) -> None:
        user = await _user(db, "guesser@example.com")

        response = await client.get(_digest_url(digest_id), headers=_auth(user))

        assert response.status_code == code

    @pytest.mark.asyncio
    async def test_no_agent_can_reach_it(self) -> None:
        """Opening a digest is its reader's click-through; a tool call is not."""
        [route] = {
            id(route): route
            for route in _routes("/api/v1/users/me/agent-digests/{digest_id}").values()
        }.values()

        assert not [tag for tag in route.tags if tag.startswith("agent:")]
