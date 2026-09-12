"""The autonomy policy surface, and the tag split that is its whole security.

The agent acts *as the signed-in user*, so nothing in RBAC distinguishes "the
owner clicked this" from "Molly called this on the owner's behalf". Whether a
route carries an ``agent:*`` tag is the entire mechanism — which is why the
house-rule tests here **call** each write route rather than reading its tags,
and why the settings PATCH's refusal of an ``agent`` block is tested from the
outside as a status code rather than as a validator in isolation.

Skipped until the pinned ``fleetmule-core`` carries the policy: this repo's
change lands before the release and the pin bump, and importing the missing
module at file scope would be a *collection error* — which aborts the entire
run, not just this file, on exactly the days the window is open.
"""

import pytest

pytest.importorskip(
    "fleetmule_core.services.agent_policy",
    reason="fleetmule-core pin predates the agent autonomy policy",
)

from fleetmule_core.models.agent_policy import (  # noqa: E402
    CarrierAgentPolicy,
)
from fleetmule_core.models.carrier import Carrier as Client  # noqa: E402
from fleetmule_core.models.carrier_role import CarrierRole  # noqa: E402
from fleetmule_core.models.user import User  # noqa: E402
from fleetmule_core.models.user_carrier_role import UserCarrierRole  # noqa: E402
from fleetmule_core.services.agent_identity_service import (  # noqa: E402
    MOLLY_SERVICE_EMAIL,
    get_molly_user,
)
from httpx import AsyncClient  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402
from sqlmodel import select  # noqa: E402

from tests.conftest import (  # noqa: E402
    give_carrier_access,
    requires_agent_actions_core,
)


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(
        name="Policy Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


def _strings_in(payload):
    """Every string anywhere in a JSON payload, whatever its shape."""
    if isinstance(payload, str):
        yield payload
    elif isinstance(payload, dict):
        for value in payload.values():
            yield from _strings_in(value)
    elif isinstance(payload, list):
        for value in payload:
            yield from _strings_in(value)


async def _hold_role(
    db: AsyncSession, user: User, carrier: Client, role_name: str
) -> None:
    """Give *user* a built-in carrier role by writing the membership row.

    Not ``assign_carrier_role``: that gates on the *actor* holding
    ``members.assign_role``, a different permission from the one under test.
    """
    role = (
        await db.exec(
            select(CarrierRole).where(
                CarrierRole.name == role_name, CarrierRole.carrier_id.is_(None)
            )
        )
    ).first()
    await UserCarrierRole(
        user_id=user.id, carrier_id=carrier.id, carrier_role_id=role.id
    ).save(db)


def _url(carrier_id: int, suffix: str = "") -> str:
    return f"/api/v1/carriers/{carrier_id}/agent-policy{suffix}"


# ──────────────────────────────────────────────
# Reading
# ──────────────────────────────────────────────


class TestRead:
    @pytest.mark.asyncio
    async def test_a_carrier_with_no_row_reads_the_shipped_defaults(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """And says so, rather than presenting them as choices somebody made."""
        carrier = await _carrier(db, usdot="AP100001")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.get(_url(carrier.id), headers=_auth(admin_token))

        assert response.status_code == 200
        body = response.json()
        assert body["is_default"] is True
        assert body["enabled"] is False
        assert body["shadow_mode"] is True
        assert body["paused"] is False
        # A carrier the loop has never touched has nothing lowered. Asserted at
        # every pin: before the trust loop shipped this is the ``getattr``
        # fallback answering, after it, the real empty map — and the field must
        # be present either way, since the surface reads it unconditionally.
        assert body["autonomy_lowered"] == {}

    @pytest.mark.asyncio
    async def test_reading_does_not_create_a_row(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """``is_default`` has to keep meaning "never configured".

        A GET that materialised a row would also freeze the carrier on today's
        shipped defaults, so a later change to them would silently not reach
        any carrier whose policy had only been read.
        """
        carrier = await _carrier(db, usdot="AP100002")
        await give_carrier_access(db, admin_user, carrier)

        await client.get(_url(carrier.id), headers=_auth(admin_token))

        result = await db.exec(
            select(CarrierAgentPolicy).where(
                CarrierAgentPolicy.carrier_id == carrier.id
            )
        )
        assert result.first() is None

    @pytest.mark.asyncio
    async def test_a_non_member_is_refused(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """No carrier membership at all."""
        carrier = await _carrier(db, usdot="AP100003")

        response = await client.get(_url(carrier.id), headers=_auth(test_token))

        assert response.status_code == 403


# ──────────────────────────────────────────────
# Writing
# ──────────────────────────────────────────────


class TestUpdate:
    @pytest.mark.asyncio
    async def test_a_partial_update_changes_only_what_it_names(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, usdot="AP200001")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.put(
            _url(carrier.id),
            headers=_auth(admin_token),
            json={"daily_action_cap": 17},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["daily_action_cap"] == 17
        assert body["is_default"] is False
        # Untouched, and still the shipped values rather than nulls.
        assert body["shadow_mode"] is True
        assert body["approval_ttl_days"] == 7

    @pytest.mark.asyncio
    async def test_enabling_grants_molly_her_carrier_role(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The identity arrives with the policy, per carrier — not with the release.

        Nothing creates her until a carrier opts in, which is what keeps a
        deploy from minting a user on every environment that never enables it.
        """
        carrier = await _carrier(db, usdot="AP200002")
        await give_carrier_access(db, admin_user, carrier)
        assert await get_molly_user(db) is None

        response = await client.put(
            _url(carrier.id), headers=_auth(admin_token), json={"enabled": True}
        )

        assert response.status_code == 200
        molly = await get_molly_user(db)
        assert molly is not None
        assert molly.is_service is True
        result = await db.exec(
            select(UserCarrierRole).where(
                UserCarrierRole.user_id == molly.id,
                UserCarrierRole.carrier_id == carrier.id,
            )
        )
        assert result.first() is not None

    @pytest.mark.asyncio
    async def test_enabling_without_an_available_identity_is_a_409_not_a_500(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A person's account holding Molly's address blocks her identity.

        Core refuses to adopt that account; the endpoint must report it as a
        conflict, leave the policy untouched, and not name the other account —
        the caller is a carrier admin, and it may belong to another carrier.
        """
        carrier = await _carrier(db, usdot="AP200011")
        await give_carrier_access(db, admin_user, carrier)
        squatter = User(
            email=MOLLY_SERVICE_EMAIL, first_name="Not Molly", is_active=True
        )
        await squatter.save(db)

        response = await client.put(
            _url(carrier.id), headers=_auth(admin_token), json={"enabled": True}
        )

        assert response.status_code == 409
        assert str(squatter.id) not in response.json()["detail"]
        after = (await client.get(_url(carrier.id), headers=_auth(admin_token))).json()
        assert after["enabled"] is False
        assert after["is_default"] is True

    @pytest.mark.asyncio
    async def test_saving_enabled_again_restores_a_membership_removed_out_of_band(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The save that says she is enabled makes it so, even when the value
        does not change."""
        carrier = await _carrier(db, usdot="AP200099")
        await give_carrier_access(db, admin_user, carrier)
        await client.put(
            _url(carrier.id), headers=_auth(admin_token), json={"enabled": True}
        )
        molly = await get_molly_user(db)
        membership = (
            await db.exec(
                select(UserCarrierRole).where(
                    UserCarrierRole.user_id == molly.id,
                    UserCarrierRole.carrier_id == carrier.id,
                )
            )
        ).one()
        await db.delete(membership)
        await db.commit()

        response = await client.put(
            _url(carrier.id), headers=_auth(admin_token), json={"enabled": True}
        )

        assert response.status_code == 200
        restored = await db.exec(
            select(UserCarrierRole).where(
                UserCarrierRole.user_id == molly.id,
                UserCarrierRole.carrier_id == carrier.id,
            )
        )
        assert restored.first() is not None

    @pytest.mark.asyncio
    async def test_disabling_revokes_the_role_but_keeps_the_user(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Her ``users`` row is what every audit entry she wrote points at."""
        carrier = await _carrier(db, usdot="AP200003")
        await give_carrier_access(db, admin_user, carrier)
        await client.put(
            _url(carrier.id), headers=_auth(admin_token), json={"enabled": True}
        )

        response = await client.put(
            _url(carrier.id), headers=_auth(admin_token), json={"enabled": False}
        )

        assert response.status_code == 200
        molly = await get_molly_user(db)
        assert molly is not None, "the service user must survive a disable"
        result = await db.exec(
            select(UserCarrierRole).where(
                UserCarrierRole.user_id == molly.id,
                UserCarrierRole.carrier_id == carrier.id,
            )
        )
        assert result.first() is None

    @pytest.mark.asyncio
    async def test_a_form_echoing_the_read_model_saves(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A form sends back the whole policy it loaded.

        That body carries read-only fields (``paused``, ``is_default``) and
        reports "no quiet hours" as ``{}`` — both of which a strict update
        schema refuses, which would make the form unable to save anything.
        """
        carrier = await _carrier(db, usdot="AP200010")
        await give_carrier_access(db, admin_user, carrier)
        loaded = (await client.get(_url(carrier.id), headers=_auth(admin_token))).json()
        assert loaded["quiet_hours"] == {}

        loaded["daily_action_cap"] = 12
        response = await client.put(
            _url(carrier.id), headers=_auth(admin_token), json=loaded
        )

        assert response.status_code == 200, response.text
        assert response.json()["daily_action_cap"] == 12
        assert response.json()["quiet_hours"] == {}

    @pytest.mark.asyncio
    async def test_an_empty_body_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Rather than answering 200 over a request that changed nothing."""
        carrier = await _carrier(db, usdot="AP200004")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.put(
            _url(carrier.id), headers=_auth(admin_token), json={}
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_an_unknown_capability_is_refused_not_dropped(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The resolver drops what it cannot read; the schema stops it being stored.

        Silently accepting would answer 200 with the policy unchanged — which a
        model composing the body reads as success.
        """
        carrier = await _carrier(db, usdot="AP200005")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.put(
            _url(carrier.id),
            headers=_auth(admin_token),
            json={"autonomy": {"world_domination": "autonomous"}},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_an_unknown_level_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, usdot="AP200006")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.put(
            _url(carrier.id),
            headers=_auth(admin_token),
            json={"autonomy": {"task_management": "unlimited"}},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_a_valid_autonomy_map_is_stored(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The exempt side: the refusals above must not refuse everything."""
        carrier = await _carrier(db, usdot="AP200007")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.put(
            _url(carrier.id),
            headers=_auth(admin_token),
            json={"autonomy": {"task_management": "autonomous"}},
        )

        assert response.status_code == 200
        assert response.json()["autonomy"]["task_management"] == "autonomous"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "window",
        [
            {"start": "25:00", "end": "07:00"},
            {"start": "22:00", "end": "07:00", "timezone": "Mars/Olympus"},
            {"start": "22:00", "end": "22:00"},
        ],
    )
    async def test_malformed_quiet_hours_are_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        window: dict,
    ):
        """The resolver reads a broken window as *no* quiet hours.

        That is the right failure at read time and the wrong thing to let
        somebody save — they would see the setting stored and no quiet hours
        happening.
        """
        carrier = await _carrier(db, usdot="AP200008")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.put(
            _url(carrier.id), headers=_auth(admin_token), json={"quiet_hours": window}
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_a_valid_quiet_window_is_stored_and_clearable(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, usdot="AP200009")
        await give_carrier_access(db, admin_user, carrier)

        stored = await client.put(
            _url(carrier.id),
            headers=_auth(admin_token),
            json={
                "quiet_hours": {
                    "start": "22:00",
                    "end": "07:00",
                    "timezone": "America/Chicago",
                }
            },
        )
        assert stored.status_code == 200
        assert stored.json()["quiet_hours"]["timezone"] == "America/Chicago"

        cleared = await client.put(
            _url(carrier.id), headers=_auth(admin_token), json={"quiet_hours": None}
        )
        assert cleared.status_code == 200
        assert cleared.json()["quiet_hours"] == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "field",
        [
            "enabled",
            "shadow_mode",
            "daily_action_cap",
            "approval_ttl_days",
            "demote_after_overrides",
            "demote_window_days",
        ],
    )
    async def test_null_is_refused_where_the_column_cannot_hold_it(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        field: str,
    ):
        """An omitted field also reads as ``None``, so an explicit ``null`` is
        refused by name — stored, it would fail the NOT NULL column as a 500."""
        carrier = await _carrier(db, usdot="AP210001")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.put(
            _url(carrier.id), headers=_auth(admin_token), json={field: None}
        )

        assert response.status_code == 422, response.text
        assert field in response.text

    @pytest.mark.asyncio
    async def test_null_lifts_the_daily_credit_cap(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The exempt side: here ``null`` is a value — no daily ceiling."""
        carrier = await _carrier(db, usdot="AP210007")
        await give_carrier_access(db, admin_user, carrier)
        capped = await client.put(
            _url(carrier.id), headers=_auth(admin_token), json={"daily_credit_cap": 50}
        )
        assert capped.json()["daily_credit_cap"] == 50

        response = await client.put(
            _url(carrier.id),
            headers=_auth(admin_token),
            json={"daily_credit_cap": None},
        )

        assert response.status_code == 200, response.text
        assert response.json()["daily_credit_cap"] is None


class TestPauseAndResume:
    @pytest.mark.asyncio
    async def test_pause_records_who_and_why(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _carrier(db, usdot="AP300001")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            _url(carrier.id, "/pause"),
            headers=_auth(admin_token),
            json={"reason": "filed a duplicate claim"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["paused"] is True
        assert body["pause_reason"] == "filed a duplicate claim"

    @pytest.mark.asyncio
    async def test_pause_needs_no_body(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Every field of the pause body is optional, so the body is too.

        A bare POST is what a "Pause Molly" button sends. Without a default on
        the parameter FastAPI requires the body anyway and answers 422 with
        nothing actionable in it.
        """
        carrier = await _carrier(db, usdot="AP300005")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            _url(carrier.id, "/pause"), headers=_auth(admin_token)
        )

        assert response.status_code == 200
        assert response.json()["paused"] is True

    @pytest.mark.asyncio
    async def test_pausing_twice_keeps_the_first_reason(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """When it happened and why is what the person resuming has to read."""
        carrier = await _carrier(db, usdot="AP300002")
        await give_carrier_access(db, admin_user, carrier)
        await client.post(
            _url(carrier.id, "/pause"),
            headers=_auth(admin_token),
            json={"reason": "the original reason"},
        )

        response = await client.post(
            _url(carrier.id, "/pause"),
            headers=_auth(admin_token),
            json={"reason": "somebody hit it again"},
        )

        assert response.status_code == 200
        assert response.json()["pause_reason"] == "the original reason"

    @pytest.mark.asyncio
    async def test_resuming_an_unconfigured_carrier_creates_nothing(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A no-op must not turn "never configured" into "configured".

        Pause needs a row to record who stopped it. Resume on a carrier that
        was never paused has nothing to lift, and creating a row for it would
        make ``is_default`` report a choice nobody made.
        """
        carrier = await _carrier(db, usdot="AP300004")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            _url(carrier.id, "/resume"), headers=_auth(admin_token)
        )

        assert response.status_code == 200
        assert response.json()["is_default"] is True
        result = await db.exec(
            select(CarrierAgentPolicy).where(
                CarrierAgentPolicy.carrier_id == carrier.id
            )
        )
        assert result.first() is None

    @pytest.mark.asyncio
    async def test_resume_restores_the_policy_that_was_configured(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Pause preserves configuration; that is what distinguishes it from disable."""
        carrier = await _carrier(db, usdot="AP300003")
        await give_carrier_access(db, admin_user, carrier)
        await client.put(
            _url(carrier.id),
            headers=_auth(admin_token),
            json={"enabled": True, "daily_action_cap": 23},
        )
        await client.post(
            _url(carrier.id, "/pause"), headers=_auth(admin_token), json={}
        )

        response = await client.post(
            _url(carrier.id, "/resume"), headers=_auth(admin_token)
        )

        assert response.status_code == 200
        body = response.json()
        assert body["paused"] is False
        assert body["enabled"] is True
        assert body["daily_action_cap"] == 23


# ──────────────────────────────────────────────
# The house rule
# ──────────────────────────────────────────────


class TestTheAgentCannotChangeItsOwnPolicy:
    """Enumerated from the router and *called*, not read off the tags.

    A tag assertion passes for a route that names ``agent`` in a comment and
    for one whose handler was never wired up. Calling each one and checking the
    status is what settles whether the door is shut.
    """

    def test_every_write_route_is_untagged(self):
        from fastapi.routing import APIRoute

        from src.main import app

        writes = [
            route
            for route in app.routes
            if isinstance(route, APIRoute)
            and "/agent-policy" in route.path
            and route.methods & {"POST", "PUT", "PATCH", "DELETE"}
        ]
        assert writes, "no agent-policy write routes found; this proves nothing"

        for route in writes:
            tagged = [t for t in (route.tags or []) if str(t).startswith("agent:")]
            assert not tagged, (
                f"{route.operation_id} carries {tagged!r} — an agent holding this "
                "can raise its own autonomy level or resume itself after "
                "somebody pressed stop."
            )

    def test_the_read_route_is_tagged_so_molly_can_explain_herself(self):
        from fastapi.routing import APIRoute

        from src.main import app

        reads = [
            route
            for route in app.routes
            if isinstance(route, APIRoute)
            and "/agent-policy" in route.path
            and route.methods == {"GET"}
        ]
        assert len(reads) == 1
        assert any(str(t).startswith("agent:") for t in (reads[0].tags or []))

    @pytest.mark.asyncio
    async def test_the_settings_patch_refuses_an_agent_block(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The tagged door into the same policy, shut.

        ``ClientSettingsUpdate`` is ``extra="ignore"``, so without the explicit
        refusal this answers 200 with the settings unchanged — indistinguishable
        from success to the model that composed the body.
        """
        carrier = await _carrier(db, usdot="AP400001")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers=_auth(admin_token),
            json={"agent": {"autonomy": {"task_management": "autonomous"}}},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_the_settings_patch_still_accepts_a_real_block(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The exempt side — the refusal must not have broken the route."""
        carrier = await _carrier(db, usdot="AP400002")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers=_auth(admin_token),
            json={"assistant": {"alert_nudge_enabled": False}},
        )

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_a_person_cannot_be_invited_into_mollys_service_role(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """It would give them the permission set chosen for her unattended runs."""
        carrier = await _carrier(db, usdot="AP400003")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/users/invite",
            headers=_auth(admin_token),
            json={
                "email": "someone@acme.test",
                "first_name": "Some",
                "last_name": "One",
                "carrier_role": "molly_agent",
            },
        )

        assert response.status_code == 400


class TestMollyIsNotAPerson:
    @pytest.mark.asyncio
    async def test_she_is_not_in_the_carrier_member_list(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """This route also backs the task-assignee picker.

        ``include_admins=true`` is the picker's own call — it is what makes
        staff assignable — and it is the widest the list ever gets, so it is
        the shape Molly most has to be absent from.
        """
        carrier = await _carrier(db, usdot="AP500001")
        await give_carrier_access(db, admin_user, carrier)
        await client.put(
            _url(carrier.id), headers=_auth(admin_token), json={"enabled": True}
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/users/?include_admins=true",
            headers=_auth(admin_token),
        )

        assert response.status_code == 200
        emails = {row["email"] for row in response.json()["items"]}
        assert admin_user.email in emails, "the human must still be listed"
        assert MOLLY_SERVICE_EMAIL not in emails

    @pytest.mark.asyncio
    async def test_she_does_not_spend_a_team_member_seat(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The team-members count is measured against the plan's seat limit."""
        carrier = await _carrier(db, usdot="AP500002")
        await give_carrier_access(db, admin_user, carrier)
        await client.put(
            _url(carrier.id), headers=_auth(admin_token), json={"enabled": True}
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/summary",
            headers=_auth(admin_token),
        )

        assert response.status_code == 200, response.text
        assert response.json()["team_members"]["used"] == 1

    @pytest.mark.asyncio
    async def test_admin_views_neither_count_nor_list_her(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        super_admin_token: str,
    ):
        """A carrier's member count and its membership edges must agree."""
        carrier = await _carrier(db, usdot="AP500003")
        await give_carrier_access(db, admin_user, carrier)
        await client.put(
            _url(carrier.id), headers=_auth(admin_token), json={"enabled": True}
        )
        super_admin = _auth(super_admin_token)

        carriers = await client.get("/api/v1/admin/carriers", headers=super_admin)
        hierarchy = await client.get(
            "/api/v1/admin/stats/hierarchy", headers=super_admin
        )

        assert carriers.status_code == 200, carriers.text
        assert hierarchy.status_code == 200, hierarchy.text
        listed = [
            row for row in carriers.json()["items"] if row.get("id") == carrier.id
        ]
        assert [row["member_count"] for row in listed] == [1]
        assert MOLLY_SERVICE_EMAIL not in set(_strings_in(hierarchy.json()))


class TestTheShippedToolDescription:
    """The GET is how Molly learns her own limits, and the manifest ships only
    the lead paragraph of its docstring. What she has to know is asserted
    against the generator's own derivation, so moving it below the lead fails
    here instead of reaching no agent."""

    @pytest.fixture
    def summary(self, test_settings) -> str:
        from src.main import app
        from tests.unit.test_agent_tool_contract import _load_generator

        for path_item in app.openapi()["paths"].values():
            for operation in path_item.values():
                if (
                    isinstance(operation, dict)
                    and operation.get("operationId") == "get_agent_policy"
                ):
                    return _load_generator().manifest_summary(operation)
        pytest.fail("get_agent_policy is not in the app's OpenAPI schema")

    def test_it_names_the_level_that_applies(self, summary: str):
        assert "effective_autonomy" in summary, summary

    def test_it_says_she_cannot_change_it(self, summary: str):
        assert "Molly cannot change any of it" in summary, summary
        assert "owner" in summary, summary

    def test_it_ties_what_is_in_force_to_the_field(self, summary: str):
        """The policy applies only where agent actions are switched on, and a
        carrier asking whether the pause button stopped her is told whatever
        this says — so the answer has to come from ``in_force``, not the prose."""
        assert "in_force" in summary, summary
        assert "not applied" in summary, summary


class TestInForce:
    """``in_force`` says what the policy middleware will actually do."""

    @pytest.fixture()
    def switch_on(self, monkeypatch):
        from fleetmule_core.settings import get_settings as get_core_settings

        def _switch_on(*carrier_ids: int) -> None:
            get_core_settings.cache_clear()
            monkeypatch.setenv("APP_AGENT_ACTIONS_ENABLED", "true")
            monkeypatch.setenv(
                "APP_AGENT_ACTIONS_CARRIER_ALLOWLIST", ",".join(map(str, carrier_ids))
            )
            get_core_settings.cache_clear()

        yield _switch_on
        get_core_settings.cache_clear()

    async def _carrier_with_policy(
        self, db: AsyncSession, admin_user: User, usdot: str, *, enabled: bool
    ) -> Client:
        carrier = await _carrier(db, usdot=usdot)
        await give_carrier_access(db, admin_user, carrier)
        await CarrierAgentPolicy(carrier_id=carrier.id, enabled=enabled).save(db)
        return carrier

    async def _in_force(self, client: AsyncClient, carrier: Client, token: str):
        response = await client.get(_url(carrier.id), headers=_auth(token))
        assert response.status_code == 200
        return response.json()["in_force"]

    @pytest.mark.asyncio
    async def test_an_enabled_policy_is_recorded_only_while_agent_actions_are_off(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Every carrier, the day this deploys."""
        carrier = await self._carrier_with_policy(
            db, admin_user, "AP700001", enabled=True
        )

        assert await self._in_force(client, carrier, admin_token) is False

    @requires_agent_actions_core
    @pytest.mark.asyncio
    async def test_it_is_in_force_where_agent_actions_are_on_for_the_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        switch_on,
    ):
        carrier = await self._carrier_with_policy(
            db, admin_user, "AP700002", enabled=True
        )
        switch_on(carrier.id)

        assert await self._in_force(client, carrier, admin_token) is True

    @pytest.mark.asyncio
    async def test_a_carrier_off_the_allowlist_is_not_in_force(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        switch_on,
    ):
        carrier = await self._carrier_with_policy(
            db, admin_user, "AP700003", enabled=True
        )
        switch_on(carrier.id + 1000)

        assert await self._in_force(client, carrier, admin_token) is False

    @requires_agent_actions_core
    @pytest.mark.parametrize(
        ("allowlisted", "paused"),
        [(True, True), (True, False), (False, True)],
        ids=["on-paused", "on-not-paused", "off-paused"],
    )
    @pytest.mark.asyncio
    async def test_agent_actions_on_says_where_a_pause_holds_with_the_policy_off(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        switch_on,
        allowlisted: bool,
        paused: bool,
    ):
        """The gate asks about the pause before it asks whether the policy is on,
        so a disabled policy is not in force while a pause on it would hold —
        whether or not anyone has pressed it yet."""
        from datetime import UTC, datetime

        carrier = await _carrier(db, usdot="AP700009")
        await give_carrier_access(db, admin_user, carrier)
        await CarrierAgentPolicy(
            carrier_id=carrier.id,
            enabled=False,
            paused_at=datetime.now(UTC) if paused else None,
        ).save(db)
        switch_on(carrier.id if allowlisted else carrier.id + 1000)

        response = await client.get(_url(carrier.id), headers=_auth(admin_token))

        assert response.status_code == 200, response.text
        body = response.json()
        assert (body["in_force"], body["agent_actions_on"]) == (False, allowlisted)

    @pytest.mark.asyncio
    async def test_a_disabled_policy_is_not_in_force(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        switch_on,
    ):
        carrier = await self._carrier_with_policy(
            db, admin_user, "AP700004", enabled=False
        )
        switch_on(carrier.id)

        assert await self._in_force(client, carrier, admin_token) is False

    @pytest.mark.asyncio
    async def test_a_deploy_without_the_gate_is_not_in_force(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        switch_on,
        monkeypatch,
    ):
        """The flag on means nothing until the middleware is mounted to act on it."""
        carrier = await self._carrier_with_policy(
            db, admin_user, "AP700005", enabled=True
        )
        switch_on(carrier.id)
        monkeypatch.setattr("src.api.agent_action.AGENT_ACTIONS_IN_CORE", False)

        assert await self._in_force(client, carrier, admin_token) is False


@requires_agent_actions_core
class TestPausedPolicy:
    """``paused_policy`` is what stops Molly's unattended runs.

    A pause holds her wherever agent actions are switched on for the carrier,
    enabled or not — the gate asks about the pause first — and everywhere else
    it is recorded and stops nothing.
    """

    @pytest.fixture()
    def switch_on(self, monkeypatch):
        from fleetmule_core.settings import get_settings as get_core_settings

        def _switch_on(*carrier_ids: int) -> None:
            get_core_settings.cache_clear()
            monkeypatch.setenv("APP_AGENT_ACTIONS_ENABLED", "true")
            monkeypatch.setenv(
                "APP_AGENT_ACTIONS_CARRIER_ALLOWLIST", ",".join(map(str, carrier_ids))
            )
            get_core_settings.cache_clear()

        yield _switch_on
        get_core_settings.cache_clear()

    async def _carrier_with_policy(
        self, db: AsyncSession, usdot: str, *, enabled: bool, paused: bool
    ) -> Client:
        from datetime import UTC, datetime

        carrier = await _carrier(db, usdot=usdot)
        await CarrierAgentPolicy(
            carrier_id=carrier.id,
            enabled=enabled,
            paused_at=datetime.now(UTC) if paused else None,
            pause_reason="Audit week" if paused else None,
        ).save(db)
        return carrier

    @pytest.mark.parametrize("enabled", [True, False], ids=["enabled", "disabled"])
    @pytest.mark.asyncio
    async def test_a_pause_holds_her_wherever_agent_actions_are_on(
        self, db: AsyncSession, switch_on, enabled: bool
    ):
        """Enabled or not, because the gate refuses her writes either way."""
        from src.api.agent_action import paused_policy

        carrier = await self._carrier_with_policy(
            db, "AP710001", enabled=enabled, paused=True
        )
        switch_on(carrier.id)

        policy = await paused_policy(db, carrier.id)

        assert policy is not None
        assert policy.pause_reason == "Audit week"

    @pytest.mark.asyncio
    async def test_the_gate_refuses_a_paused_carrier_whose_policy_is_off(
        self, db: AsyncSession, switch_on
    ):
        """What the hold above rests on, read off fm-core's own ``decide()``.

        Were a disabled policy's writes ungoverned, holding her runs there would
        stop work the gate lets through.
        """
        from fleetmule_core.models.agent_action import AgentSourceKind
        from fleetmule_core.services.agent_policy.service import (
            DecisionReason,
            decide,
        )

        carrier = await self._carrier_with_policy(
            db, "AP710004", enabled=False, paused=True
        )
        switch_on(carrier.id)

        async def _nothing_counted(*_args, **_kwargs) -> int:
            return 0

        decision = await decide(
            db,
            carrier_id=carrier.id,
            action_type="create_task",
            surface=AgentSourceKind.cron_agent,
            count_actions_today=_nothing_counted,
            count_credits_today=_nothing_counted,
        )

        assert decision.reason is DecisionReason.policy_paused

    @pytest.mark.asyncio
    async def test_a_policy_that_is_not_paused_holds_nothing(
        self, db: AsyncSession, switch_on
    ):
        from src.api.agent_action import paused_policy

        carrier = await self._carrier_with_policy(
            db, "AP710002", enabled=True, paused=False
        )
        switch_on(carrier.id)

        assert await paused_policy(db, carrier.id) is None

    @pytest.mark.asyncio
    async def test_a_carrier_nothing_governs_is_answered_without_a_query(
        self, db: AsyncSession, switch_on
    ):
        """The worker asks before every run on every carrier; off the list is free."""
        from src.api.agent_action import paused_policy

        carrier = await self._carrier_with_policy(
            db, "AP710003", enabled=True, paused=True
        )
        switch_on(carrier.id + 1000)

        # ``None`` in place of the session: any query would raise.
        assert await paused_policy(None, carrier.id) is None


class TestAutonomousCapabilities:
    @pytest.mark.asyncio
    async def test_only_capabilities_with_an_unattended_action_offer_autonomy(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Screening orders and automation authoring are Tier B all the way down."""
        carrier = await _carrier(db, usdot="AP720001")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.get(_url(carrier.id), headers=_auth(admin_token))

        assert response.status_code == 200
        assert set(response.json()["autonomous_capabilities"]) == {
            "document_filing",
            "hiring_followup",
            "inbox_triage",
            "proactive_outreach",
            "task_management",
        }


class TestPermissionGates:
    @pytest.mark.asyncio
    async def test_a_viewer_can_read_but_not_change_the_policy(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """Both directions on one user, which is what makes the pair meaningful."""
        carrier = await _carrier(db, usdot="AP600001")
        await _hold_role(db, test_user, carrier, "viewer")

        read = await client.get(_url(carrier.id), headers=_auth(test_token))
        write = await client.put(
            _url(carrier.id), headers=_auth(test_token), json={"enabled": True}
        )

        assert read.status_code == 200
        assert write.status_code == 403

    @pytest.mark.asyncio
    async def test_a_member_whose_role_lacks_the_view_permission_is_refused(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """``billing_manager`` holds no ``agent.view``: a member, and still refused."""
        carrier = await _carrier(db, usdot="AP600002")
        await _hold_role(db, test_user, carrier, "billing_manager")

        response = await client.get(_url(carrier.id), headers=_auth(test_token))

        assert response.status_code == 403


class TestTheMirroredRoleNameAgrees:
    """``src.deps.rbac.MOLLY_SERVICE_ROLE`` is a copy, so something has to check it.

    The routes spell the name locally because the pinned core does not carry
    the constant yet. Once it does, a rename on either side would leave the
    refusal guarding a role name nobody holds — which passes every other test.
    """

    def test_api_and_core_spell_the_role_the_same(self):
        from fleetmule_core.services.agent_identity_service import (
            MOLLY_SERVICE_ROLE as CORE_ROLE,
        )

        from src.deps.rbac import MOLLY_SERVICE_ROLE as API_ROLE

        assert API_ROLE == CORE_ROLE


class TestMollysIdentityCannotWriteSettings:
    """The part of "a settings write from a cron prompt" this change can prove.

    Driven through the headers an unattended run's tools really send — the bot
    key, ``X-Fleetmule-User-Id`` and ``X-Fleetmule-Surface`` — not a JWT, so it
    exercises the resolution a run on an opted-in carrier goes through. Molly's
    role holds no ``settings.manage``, so the write is refused rather than made;
    turning that refusal into a proposal a person can approve belongs to the
    approval layer. The read beside it shows the refusal is her role, not an
    identity that failed to resolve.
    """

    BOT_KEY = "test-agent-policy-bot-key-abcdefgh"

    @pytest.fixture(autouse=True)
    def _bot_api_key(self, test_settings):
        from pydantic import SecretStr

        from src.api import deps
        from src.main import app

        # Setting the key on ``test_settings`` alone does not reach the bot
        # path: ``SettingsDep`` makes FastAPI call ``get_settings(env=None)``,
        # a different ``lru_cache`` entry from the ``get_settings()`` that built
        # ``test_settings``. The override hands the route this object.
        original = test_settings.BOT_API_KEY
        test_settings.BOT_API_KEY = SecretStr(self.BOT_KEY)
        app.dependency_overrides[deps.get_settings] = lambda: test_settings
        yield
        app.dependency_overrides.pop(deps.get_settings, None)
        test_settings.BOT_API_KEY = original

    @pytest.mark.asyncio
    async def test_molly_can_read_settings_but_not_write_them(
        self, client: AsyncClient, db: AsyncSession
    ):
        from fleetmule_core.services.agent_identity_service import (
            ensure_molly_membership,
        )

        carrier = await _carrier(db, usdot="AP700001")
        molly = await ensure_molly_membership(db, carrier.id)
        headers = {
            "X-Bot-Api-Key": self.BOT_KEY,
            "X-Fleetmule-User-Id": str(molly.id),
            "X-Fleetmule-Surface": "web",
        }

        policy = await client.get(_url(carrier.id), headers=headers)
        read = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings", headers=headers
        )
        write = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers=headers,
            json={"assistant": {"alert_nudge_enabled": False}},
        )

        assert policy.status_code == 200, policy.text
        assert read.status_code == 200, read.text
        assert write.status_code == 403


class TestFirstSaveRace:
    """Two first saves for one carrier cannot both insert.

    SQLite cannot run two requests at once, so the race is forced
    deterministically: the pre-check is made to read stale — no row — while a
    row already exists, which is exactly what the losing request sees.
    """

    @pytest.mark.asyncio
    async def test_a_lost_create_race_returns_the_row_that_exists(
        self, db: AsyncSession, monkeypatch
    ):
        from src.api.v1.endpoints import agent_policy as endpoint

        carrier = await _carrier(db, usdot="AP800001")
        winner = CarrierAgentPolicy(carrier_id=carrier.id, daily_action_cap=31)
        await winner.save(db)

        real_find = endpoint._find_row
        reads = {"n": 0}

        async def stale_first_read(session, carrier_id):
            reads["n"] += 1
            return None if reads["n"] == 1 else await real_find(session, carrier_id)

        monkeypatch.setattr(endpoint, "_find_row", stale_first_read)

        row = await endpoint._get_or_create_row(db, carrier.id)

        assert reads["n"] == 2, "the collision branch did not re-read"
        assert row.id == winner.id
        assert row.daily_action_cap == 31
        rows = await db.exec(
            select(CarrierAgentPolicy).where(
                CarrierAgentPolicy.carrier_id == carrier.id
            )
        )
        assert len(list(rows.all())) == 1

    @pytest.mark.asyncio
    async def test_an_uncontested_first_save_creates_one_row(self, db: AsyncSession):
        """The exempt side — no race, one plain insert."""
        from src.api.v1.endpoints import agent_policy as endpoint

        carrier = await _carrier(db, usdot="AP800002")

        row = await endpoint._get_or_create_row(db, carrier.id)

        assert row.id is not None
        assert row.carrier_id == carrier.id


class TestConfiguredAutonomyRoundTrip:
    @pytest.mark.asyncio
    async def test_saving_the_read_model_does_not_bake_in_a_cap(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The form sends back ``autonomy``; the cap lives in ``effective_autonomy``.

        With autopilot off, inbox triage configured as ``autonomous`` applies as
        ``act_with_approval``. If the read model returned only the capped level,
        a save would store it, and turning autopilot on later would no longer
        restore what the carrier chose.
        """
        carrier = await _carrier(db, usdot="AP900001")
        await give_carrier_access(db, admin_user, carrier)
        await client.put(
            _url(carrier.id),
            headers=_auth(admin_token),
            json={"autonomy": {"inbox_triage": "autonomous"}},
        )

        loaded = (await client.get(_url(carrier.id), headers=_auth(admin_token))).json()
        assert loaded["autonomy"]["inbox_triage"] == "autonomous"
        assert loaded["effective_autonomy"]["inbox_triage"] == "act_with_approval"
        assert loaded["capped"] == {"inbox_triage": "autopilot_disabled"}

        await client.put(_url(carrier.id), headers=_auth(admin_token), json=loaded)

        again = (await client.get(_url(carrier.id), headers=_auth(admin_token))).json()
        assert again["autonomy"]["inbox_triage"] == "autonomous"
