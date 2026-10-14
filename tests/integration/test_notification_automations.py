"""Integration tests for the notification automations endpoints.

Base URL pattern: /api/v1/carriers/{client_id}/notification-automations
"""

import pytest
from fleetmule_core.models.bot_allowed_dm import BotAllowedDM
from fleetmule_core.models.bot_allowed_group import BotAllowedGroup
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.uc_automation_rule import UcAutomationRule
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from tests.conftest import give_carrier_access

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, usdot: str = "9990001") -> Client:
    carrier = Client(
        name="Test Carrier LLC",
        usdot_number=usdot,
        driver_count=5,
        vehicle_count=3,
    )
    await carrier.save(db)
    return carrier


async def _connect_group(
    db: AsyncSession,
    carrier: Client,
    telegram_group_id: str,
    *,
    is_active: bool = True,
) -> BotAllowedGroup:
    """Connect a Telegram group to *carrier* — the create-time allow-list.

    Rules may only name chats the carrier has connected, so any test that
    posts ``telegram_chat_ids`` has to build the same rows the Molly
    settings flow writes.
    """
    group = BotAllowedGroup(
        telegram_group_id=telegram_group_id,
        telegram_group_title="Ops Group",
        client_id=carrier.id,
        is_active=is_active,
    )
    await group.save(db)
    return group


async def _legacy_rule_with_stale_destination(
    db: AsyncSession, carrier: Client
) -> UcAutomationRule:
    """A rule holding a destination the carrier is not connected to.

    Written straight to the DB because the endpoint refuses one today — this
    is the shape of a row created before the check existed, or one whose group
    was disconnected afterwards.
    """
    rule = UcAutomationRule(
        carrier_id=carrier.id,
        name="Legacy Rule",
        event_name="safety_event_created",
        event_names=["safety_event_created"],
        conditions={},
        actions={
            "type": "notify_channels",
            "emails": [],
            "telegram_chat_ids": ["-100legacy"],
        },
        active=True,
    )
    await rule.save(db)
    return rule


async def _connect_dm(
    db: AsyncSession,
    carrier: Client,
    telegram_user_id: str,
    *,
    is_active: bool = True,
) -> BotAllowedDM:
    dm = BotAllowedDM(
        telegram_user_id=telegram_user_id,
        display_name="Dispatcher",
        client_id=carrier.id,
        is_active=is_active,
    )
    await dm.save(db)
    return dm


def _base_url(carrier_id: int) -> str:
    return f"/api/v1/carriers/{carrier_id}/notification-automations"


# ---------------------------------------------------------------------------
# Create
# ---------------------------------------------------------------------------


class TestNotificationAutomationsCreate:
    @pytest.mark.asyncio
    async def test_create_with_emails_returns_201(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9990001")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Notify Ops on Expiring Docs",
                "description": "Send an email when a document is expiring soon.",
                "event_names": ["document_expiring_soon"],
                "emails": ["ops@example.com"],
                "telegram_chat_ids": [],
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "Notify Ops on Expiring Docs"
        assert data["event_names"] == ["document_expiring_soon"]
        assert data["emails"] == ["ops@example.com"]
        assert data["telegram_chat_ids"] == []
        assert data["active"] is True
        assert data["carrier_id"] == carrier.id
        # Raw actions/conditions blobs must not be exposed to clients.
        assert "actions" not in data
        assert "conditions" not in data

    @pytest.mark.asyncio
    async def test_create_with_telegram_chat_ids_returns_201(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9990002")
        await give_carrier_access(db, admin_user, carrier)
        await _connect_group(db, carrier, "chat_1")
        await _connect_group(db, carrier, "chat_2")

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Notify Telegram Group",
                "event_names": ["vehicle_pm_due"],
                "telegram_chat_ids": ["chat_1", "chat_2"],
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["telegram_chat_ids"] == ["chat_1", "chat_2"]
        assert data["emails"] == []

    @pytest.mark.asyncio
    async def test_create_without_channels_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9990003")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "No Channels",
                "event_names": ["vehicle_pm_due"],
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_invalid_event_name_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9990004")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Bad Event",
                "event_names": ["not_a_real_event"],
                "emails": ["ops@example.com"],
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_with_multiple_events_returns_201_and_echoes_all(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9990012")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Notify on Multiple Events",
                "event_names": [
                    "document_expiring_soon",
                    "vehicle_pm_due",
                    "work_order_created",
                ],
                "emails": ["ops@example.com"],
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["event_names"] == [
            "document_expiring_soon",
            "vehicle_pm_due",
            "work_order_created",
        ]

    @pytest.mark.asyncio
    async def test_create_with_duplicate_events_dedupes_preserving_order(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9990013")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Notify With Duplicate Events",
                "event_names": [
                    "vehicle_pm_due",
                    "document_expiring_soon",
                    "vehicle_pm_due",
                ],
                "emails": ["ops@example.com"],
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["event_names"] == ["vehicle_pm_due", "document_expiring_soon"]

    @pytest.mark.asyncio
    async def test_create_empty_event_names_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9990014")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Empty Events",
                "event_names": [],
                "emails": ["ops@example.com"],
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_invalid_value_in_event_names_list_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9990015")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "One Bad Event In List",
                "event_names": ["vehicle_pm_due", "not_a_real_event"],
                "emails": ["ops@example.com"],
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_too_many_emails_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9990006")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Too Many Emails",
                "event_names": ["vehicle_pm_due"],
                "emails": [f"ops{i}@example.com" for i in range(51)],
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_too_many_telegram_chat_ids_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9990007")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Too Many Chat Ids",
                "event_names": ["vehicle_pm_due"],
                "telegram_chat_ids": [f"chat_{i}" for i in range(51)],
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_malformed_email_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9990008")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Malformed Email",
                "event_names": ["vehicle_pm_due"],
                "emails": ["not-an-email"],
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_name_too_long_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9990009")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "x" * 256,
                "event_names": ["vehicle_pm_due"],
                "emails": ["ops@example.com"],
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_empty_name_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9990010")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "",
                "event_names": ["vehicle_pm_due"],
                "emails": ["ops@example.com"],
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_whitespace_only_name_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9990011")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "   ",
                "event_names": ["vehicle_pm_due"],
                "emails": ["ops@example.com"],
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_without_carrier_role_returns_403(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """A user with no user_carrier_roles membership for this carrier must
        be rejected — do NOT give test_user carrier access here."""
        carrier = await _make_carrier(db, "9990005")

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "name": "Should Not Be Created",
                "event_names": ["vehicle_pm_due"],
                "emails": ["ops@example.com"],
            },
        )

        assert response.status_code == 403


# ---------------------------------------------------------------------------
# Telegram destination allow-list
# ---------------------------------------------------------------------------


class TestNotificationAutomationsTelegramDestinations:
    """A rule may only name Telegram chats its carrier has connected.

    Without this, a ``carrier_owner`` on carrier A could point a
    ``safety_event_created`` rule at carrier B's group and ship B's room the
    event text and its dashcam video.
    """

    @pytest.mark.asyncio
    async def test_create_with_unconnected_chat_id_returns_422_naming_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9996001")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Point At A Stranger",
                "event_names": ["safety_event_created"],
                "telegram_chat_ids": ["-1009999999"],
            },
        )

        assert response.status_code == 422
        # The caller has to be able to act on this, so the id is named.
        assert "-1009999999" in response.json()["detail"]

        # Nothing was persisted.
        result = await db.exec(
            select(UcAutomationRule).where(UcAutomationRule.carrier_id == carrier.id)
        )
        assert result.all() == []

    @pytest.mark.asyncio
    async def test_create_with_another_carriers_group_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The repro from the report: a group the bot can reach, connected to
        a different carrier."""
        carrier_a = await _make_carrier(db, "9996002")
        carrier_b = await _make_carrier(db, "9996003")
        await give_carrier_access(db, admin_user, carrier_a)
        await _connect_group(db, carrier_b, "-100carrier_b_group")

        response = await client.post(
            f"{_base_url(carrier_a.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Cross-Carrier Leak",
                "event_names": ["safety_event_created"],
                "telegram_chat_ids": ["-100carrier_b_group"],
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_with_disconnected_group_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """``is_active=False`` is a disconnected group, not a destination."""
        carrier = await _make_carrier(db, "9996004")
        await give_carrier_access(db, admin_user, carrier)
        await _connect_group(db, carrier, "-100stale", is_active=False)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Stale Group",
                "event_names": ["vehicle_pm_due"],
                "telegram_chat_ids": ["-100stale"],
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_with_connected_dm_returns_201(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9996005")
        await give_carrier_access(db, admin_user, carrier)
        await _connect_dm(db, carrier, "555dispatcher")

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "DM The Dispatcher",
                "event_names": ["vehicle_pm_due"],
                "telegram_chat_ids": ["555dispatcher"],
            },
        )

        assert response.status_code == 201
        assert response.json()["telegram_chat_ids"] == ["555dispatcher"]

    @pytest.mark.asyncio
    async def test_create_with_own_self_set_chat_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Pointing your own profile at a chat does not connect it.

        ``users.telegram_chat_id`` is written straight from the body of
        ``PATCH /api/v1/users/me``, so if it counted as a connection one
        ``automations.manage`` holder could name any chat on earth by first
        setting it on themselves. Being a member of the carrier is not the
        same as the carrier having connected the chat.
        """
        carrier = await _make_carrier(db, "9996006")
        await give_carrier_access(db, admin_user, carrier)
        admin_user.telegram_chat_id = "-100i_set_this_myself"
        await admin_user.save(db)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Notify Me",
                "event_names": ["safety_event_created"],
                "telegram_chat_ids": ["-100i_set_this_myself"],
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_with_member_on_the_dm_whitelist_returns_201(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The supported way to notify a person: the carrier whitelists them.

        Deliberately the same setup as the test above — a member whose
        profile names the chat — with one thing added: the carrier's own DM
        whitelist row. That row is the only difference between 422 and 201,
        which is the point.
        """
        carrier = await _make_carrier(db, "9996010")
        await give_carrier_access(db, admin_user, carrier)
        admin_user.telegram_chat_id = "-100i_set_this_myself"
        await admin_user.save(db)
        await _connect_dm(db, carrier, "-100i_set_this_myself")

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Notify Me",
                "event_names": ["safety_event_created"],
                "telegram_chat_ids": ["-100i_set_this_myself"],
            },
        )

        assert response.status_code == 201

    @pytest.mark.asyncio
    async def test_update_to_unconnected_chat_id_returns_422_and_keeps_stored(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9996007")
        await give_carrier_access(db, admin_user, carrier)
        await _connect_group(db, carrier, "-100ok")
        headers = {"Authorization": f"Bearer {admin_token}"}

        created = (
            await client.post(
                f"{_base_url(carrier.id)}/",
                headers=headers,
                json={
                    "name": "Repoint Me",
                    "event_names": ["safety_event_created"],
                    "telegram_chat_ids": ["-100ok"],
                },
            )
        ).json()

        response = await client.patch(
            f"{_base_url(carrier.id)}/{created['id']}",
            headers=headers,
            json={"telegram_chat_ids": ["-100somewhere_else"]},
        )

        assert response.status_code == 422
        rule = await UcAutomationRule.find(db, created["id"])
        assert rule.actions["telegram_chat_ids"] == ["-100ok"]

    @pytest.mark.asyncio
    async def test_update_of_other_fields_does_not_recheck_stored_chat_ids(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A rename must not fail on a destination that predates the check —
        those are dropped at delivery, not surfaced on an unrelated edit."""
        carrier = await _make_carrier(db, "9996008")
        await give_carrier_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        rule = await _legacy_rule_with_stale_destination(db, carrier)

        response = await client.patch(
            f"{_base_url(carrier.id)}/{rule.id}",
            headers=headers,
            json={"name": "Legacy Rule Renamed"},
        )

        assert response.status_code == 200
        assert response.json()["telegram_chat_ids"] == ["-100legacy"]

    @pytest.mark.asyncio
    async def test_update_resending_the_stored_list_unchanged_is_allowed(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The settings form resends the stored list on every save.

        ``NotificationAutomationFormDialog`` seeds ``telegram_chat_ids`` from
        the rule and sends it whenever it is non-empty, so a rename arrives
        carrying the stored destinations. Gating on "was the field supplied"
        would 422 here — the rename this branch of the check exists to allow.
        """
        carrier = await _make_carrier(db, "9996020")
        await give_carrier_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        rule = await _legacy_rule_with_stale_destination(db, carrier)

        response = await client.patch(
            f"{_base_url(carrier.id)}/{rule.id}",
            headers=headers,
            json={"name": "Renamed", "telegram_chat_ids": ["-100legacy"]},
        )

        assert response.status_code == 200
        assert response.json()["telegram_chat_ids"] == ["-100legacy"]

    @pytest.mark.asyncio
    async def test_active_toggle_on_a_rule_with_a_stale_destination_is_allowed(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Turning a bad rule off must not be the edit that cannot be saved.

        The list view toggles ``{"active": ...}`` alone, so the stored list is
        what a merged-list check would see — and refusing it would leave the
        rule firing with no way to stop it short of deleting the rule.
        """
        carrier = await _make_carrier(db, "9996021")
        await give_carrier_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        rule = await _legacy_rule_with_stale_destination(db, carrier)

        response = await client.patch(
            f"{_base_url(carrier.id)}/{rule.id}",
            headers=headers,
            json={"active": False},
        )

        assert response.status_code == 200
        assert response.json()["active"] is False

    @pytest.mark.asyncio
    async def test_update_adding_an_unconnected_id_beside_a_stored_one_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Grandfathering the stored id must not grandfather a new one with it.

        This is the property the leniency is traded against: a rule can keep a
        destination that predates the check, but it can never *gain* one.
        """
        carrier = await _make_carrier(db, "9996022")
        await give_carrier_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        rule = await _legacy_rule_with_stale_destination(db, carrier)

        response = await client.patch(
            f"{_base_url(carrier.id)}/{rule.id}",
            headers=headers,
            json={"telegram_chat_ids": ["-100legacy", "-100somebody_elses"]},
        )

        assert response.status_code == 422
        detail = response.json()["detail"]
        assert "-100somebody_elses" in detail
        # Only the newly added id is named — the stored one is not the caller's
        # problem on this edit, and naming it would send them to fix the wrong id.
        assert "-100legacy" not in detail

        await db.refresh(rule)
        assert rule.actions["telegram_chat_ids"] == ["-100legacy"]

    @pytest.mark.asyncio
    async def test_update_resending_a_stored_id_with_padding_is_allowed(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """ "Already stored" is compared the way delivery compares.

        A stored list can hold a padded string or a bare number, so matching
        raw values would read ``" -100legacy"`` as a new destination and 422
        an edit that changes nothing.
        """
        carrier = await _make_carrier(db, "9996023")
        await give_carrier_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        rule = await _legacy_rule_with_stale_destination(db, carrier)

        response = await client.patch(
            f"{_base_url(carrier.id)}/{rule.id}",
            headers=headers,
            json={"telegram_chat_ids": ["  -100legacy  "]},
        )

        assert response.status_code == 200
        assert response.json()["telegram_chat_ids"] == ["-100legacy"]

    @pytest.mark.asyncio
    async def test_create_with_whitespace_padded_connected_id_returns_201(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Ids are stripped before storage, so a padded id is the same
        destination — and is stored in the form delivery will compare."""
        carrier = await _make_carrier(db, "9996009")
        await give_carrier_access(db, admin_user, carrier)
        await _connect_group(db, carrier, "-100padded")

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Padded Id",
                "event_names": ["vehicle_pm_due"],
                "telegram_chat_ids": ["  -100padded  "],
            },
        )

        assert response.status_code == 201
        assert response.json()["telegram_chat_ids"] == ["-100padded"]


# ---------------------------------------------------------------------------
# List
# ---------------------------------------------------------------------------


class TestNotificationAutomationsList:
    @pytest.mark.asyncio
    async def test_list_returns_200_and_rules(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9991001")
        await give_carrier_access(db, admin_user, carrier)

        await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "List Test Rule",
                "event_names": ["vehicle_pm_due"],
                "emails": ["ops@example.com"],
            },
        )

        response = await client.get(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["name"] == "List Test Rule"

    @pytest.mark.asyncio
    async def test_list_empty_returns_empty_list(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9991002")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_list_without_carrier_role_returns_403(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        carrier = await _make_carrier(db, "9991003")

        response = await client.get(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403


# ---------------------------------------------------------------------------
# Update
# ---------------------------------------------------------------------------


class TestNotificationAutomationsUpdate:
    @pytest.mark.asyncio
    async def test_update_name_and_active_returns_200(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9992001")
        await give_carrier_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        created = (
            await client.post(
                f"{_base_url(carrier.id)}/",
                headers=headers,
                json={
                    "name": "Original Name",
                    "event_names": ["vehicle_pm_due"],
                    "emails": ["ops@example.com"],
                },
            )
        ).json()

        response = await client.patch(
            f"{_base_url(carrier.id)}/{created['id']}",
            headers=headers,
            json={"name": "Renamed Rule", "active": False},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Renamed Rule"
        assert data["active"] is False
        # Unrelated fields untouched
        assert data["emails"] == ["ops@example.com"]

    @pytest.mark.asyncio
    async def test_update_channels_rederives_actions(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9992002")
        await give_carrier_access(db, admin_user, carrier)
        await _connect_group(db, carrier, "chat_9")
        headers = {"Authorization": f"Bearer {admin_token}"}

        created = (
            await client.post(
                f"{_base_url(carrier.id)}/",
                headers=headers,
                json={
                    "name": "Channel Update Rule",
                    "event_names": ["vehicle_pm_due"],
                    "emails": ["old@example.com"],
                },
            )
        ).json()

        response = await client.patch(
            f"{_base_url(carrier.id)}/{created['id']}",
            headers=headers,
            json={
                "emails": ["new@example.com"],
                "telegram_chat_ids": ["chat_9"],
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["emails"] == ["new@example.com"]
        assert data["telegram_chat_ids"] == ["chat_9"]

        # Verify the underlying actions dict was re-derived server-side.
        rule = await UcAutomationRule.find(db, created["id"])
        assert rule.actions == {
            "type": "notify_channels",
            "emails": ["new@example.com"],
            "telegram_chat_ids": ["chat_9"],
        }

    @pytest.mark.asyncio
    async def test_update_invalid_event_name_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9992003")
        await give_carrier_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        created = (
            await client.post(
                f"{_base_url(carrier.id)}/",
                headers=headers,
                json={
                    "name": "Rule",
                    "event_names": ["vehicle_pm_due"],
                    "emails": ["ops@example.com"],
                },
            )
        ).json()

        response = await client.patch(
            f"{_base_url(carrier.id)}/{created['id']}",
            headers=headers,
            json={"event_names": ["not_a_real_event"]},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_update_event_names_to_multiple_events_returns_200(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9992013")
        await give_carrier_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        created = (
            await client.post(
                f"{_base_url(carrier.id)}/",
                headers=headers,
                json={
                    "name": "Rule",
                    "event_names": ["vehicle_pm_due"],
                    "emails": ["ops@example.com"],
                },
            )
        ).json()

        response = await client.patch(
            f"{_base_url(carrier.id)}/{created['id']}",
            headers=headers,
            json={
                "event_names": [
                    "vehicle_pm_due",
                    "document_expiring_soon",
                    "work_order_created",
                ]
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["event_names"] == [
            "vehicle_pm_due",
            "document_expiring_soon",
            "work_order_created",
        ]

        rule = await UcAutomationRule.find(db, created["id"])
        assert rule.event_name == "vehicle_pm_due"
        assert rule.event_names == [
            "vehicle_pm_due",
            "document_expiring_soon",
            "work_order_created",
        ]

    @pytest.mark.asyncio
    async def test_update_empty_event_names_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9992014")
        await give_carrier_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        created = (
            await client.post(
                f"{_base_url(carrier.id)}/",
                headers=headers,
                json={
                    "name": "Rule",
                    "event_names": ["vehicle_pm_due"],
                    "emails": ["ops@example.com"],
                },
            )
        ).json()

        response = await client.patch(
            f"{_base_url(carrier.id)}/{created['id']}",
            headers=headers,
            json={"event_names": []},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_update_too_many_emails_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9992008")
        await give_carrier_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        created = (
            await client.post(
                f"{_base_url(carrier.id)}/",
                headers=headers,
                json={
                    "name": "Rule",
                    "event_names": ["vehicle_pm_due"],
                    "emails": ["ops@example.com"],
                },
            )
        ).json()

        response = await client.patch(
            f"{_base_url(carrier.id)}/{created['id']}",
            headers=headers,
            json={"emails": [f"ops{i}@example.com" for i in range(51)]},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_update_too_many_telegram_chat_ids_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9992009")
        await give_carrier_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        created = (
            await client.post(
                f"{_base_url(carrier.id)}/",
                headers=headers,
                json={
                    "name": "Rule",
                    "event_names": ["vehicle_pm_due"],
                    "emails": ["ops@example.com"],
                },
            )
        ).json()

        response = await client.patch(
            f"{_base_url(carrier.id)}/{created['id']}",
            headers=headers,
            json={"telegram_chat_ids": [f"chat_{i}" for i in range(51)]},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_update_malformed_email_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9992010")
        await give_carrier_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        created = (
            await client.post(
                f"{_base_url(carrier.id)}/",
                headers=headers,
                json={
                    "name": "Rule",
                    "event_names": ["vehicle_pm_due"],
                    "emails": ["ops@example.com"],
                },
            )
        ).json()

        response = await client.patch(
            f"{_base_url(carrier.id)}/{created['id']}",
            headers=headers,
            json={"emails": ["not-an-email"]},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_update_name_too_long_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9992011")
        await give_carrier_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        created = (
            await client.post(
                f"{_base_url(carrier.id)}/",
                headers=headers,
                json={
                    "name": "Rule",
                    "event_names": ["vehicle_pm_due"],
                    "emails": ["ops@example.com"],
                },
            )
        ).json()

        response = await client.patch(
            f"{_base_url(carrier.id)}/{created['id']}",
            headers=headers,
            json={"name": "x" * 256},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_update_empty_name_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9992012")
        await give_carrier_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        created = (
            await client.post(
                f"{_base_url(carrier.id)}/",
                headers=headers,
                json={
                    "name": "Rule",
                    "event_names": ["vehicle_pm_due"],
                    "emails": ["ops@example.com"],
                },
            )
        ).json()

        response = await client.patch(
            f"{_base_url(carrier.id)}/{created['id']}",
            headers=headers,
            json={"name": ""},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_update_other_carriers_rule_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Tenant isolation: a rule belonging to carrier A must not be
        reachable via carrier B's URL, even for an otherwise-permitted user."""
        carrier_a = await _make_carrier(db, "9992004")
        carrier_b = await _make_carrier(db, "9992005")
        await give_carrier_access(db, admin_user, carrier_a)
        await give_carrier_access(db, admin_user, carrier_b)
        headers = {"Authorization": f"Bearer {admin_token}"}

        created = (
            await client.post(
                f"{_base_url(carrier_a.id)}/",
                headers=headers,
                json={
                    "name": "Carrier A Rule",
                    "event_names": ["vehicle_pm_due"],
                    "emails": ["ops@example.com"],
                },
            )
        ).json()

        response = await client.patch(
            f"{_base_url(carrier_b.id)}/{created['id']}",
            headers=headers,
            json={"name": "Hijacked"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_update_nonexistent_rule_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9992006")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.patch(
            f"{_base_url(carrier.id)}/999999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"name": "Nope"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_update_without_carrier_role_returns_403(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        carrier = await _make_carrier(db, "9992007")

        response = await client.patch(
            f"{_base_url(carrier.id)}/1",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"name": "Nope"},
        )

        assert response.status_code == 403


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------


class TestNotificationAutomationsDelete:
    @pytest.mark.asyncio
    async def test_delete_returns_204(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9993001")
        await give_carrier_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        created = (
            await client.post(
                f"{_base_url(carrier.id)}/",
                headers=headers,
                json={
                    "name": "To Delete",
                    "event_names": ["vehicle_pm_due"],
                    "emails": ["ops@example.com"],
                },
            )
        ).json()

        response = await client.delete(
            f"{_base_url(carrier.id)}/{created['id']}",
            headers=headers,
        )
        assert response.status_code == 204

        get_response = await client.get(
            f"{_base_url(carrier.id)}/",
            headers=headers,
        )
        assert get_response.json() == []

    @pytest.mark.asyncio
    async def test_delete_other_carriers_rule_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier_a = await _make_carrier(db, "9993002")
        carrier_b = await _make_carrier(db, "9993003")
        await give_carrier_access(db, admin_user, carrier_a)
        await give_carrier_access(db, admin_user, carrier_b)
        headers = {"Authorization": f"Bearer {admin_token}"}

        created = (
            await client.post(
                f"{_base_url(carrier_a.id)}/",
                headers=headers,
                json={
                    "name": "Carrier A Rule",
                    "event_names": ["vehicle_pm_due"],
                    "emails": ["ops@example.com"],
                },
            )
        ).json()

        response = await client.delete(
            f"{_base_url(carrier_b.id)}/{created['id']}",
            headers=headers,
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_without_carrier_role_returns_403(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        carrier = await _make_carrier(db, "9993004")

        response = await client.delete(
            f"{_base_url(carrier.id)}/1",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403


# ---------------------------------------------------------------------------
# Events catalog
# ---------------------------------------------------------------------------


class TestNotificationAutomationsEvents:
    @pytest.mark.asyncio
    async def test_list_events_returns_200_and_catalog(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9994001")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"{_base_url(carrier.id)}/events",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) > 0
        assert {"event_type", "label", "description", "category"}.issubset(
            data[0].keys()
        )

    @pytest.mark.asyncio
    async def test_a_molly_digest_is_neither_offered_nor_accepted(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A digest holds only what its reader may open, so no rule may forward it."""
        carrier = await _make_carrier(db, "9994003")
        await give_carrier_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}

        offered = await client.get(f"{_base_url(carrier.id)}/events", headers=headers)
        assert offered.status_code == 200
        offered_types = {e["event_type"] for e in offered.json()}
        assert "task_assigned" in offered_types
        assert "molly_digest" not in offered_types

        created = await client.post(
            f"{_base_url(carrier.id)}/",
            headers=headers,
            json={
                "name": "Forward digests",
                "event_names": ["task_assigned", "MOLLY_DIGEST"],
                "emails": ["ops@example.com"],
            },
        )
        assert created.status_code == 422
        assert "molly_digest" in created.text

    @pytest.mark.asyncio
    async def test_a_rule_stored_with_a_molly_digest_stays_editable(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The form resends the stored events and no longer offers this one to
        untick, so refusing what is stored would lock the rule's edits."""
        carrier = await _make_carrier(db, "9994004")
        await give_carrier_access(db, admin_user, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}
        legacy = UcAutomationRule(
            carrier_id=carrier.id,
            name="Old digest rule",
            event_name="molly_digest",
            event_names=["molly_digest"],
            conditions={},
            actions={"type": "notify_channels", "emails": ["a@example.com"]},
            active=True,
        )
        await legacy.save(db)
        plain = UcAutomationRule(
            carrier_id=carrier.id,
            name="Task rule",
            event_name="task_assigned",
            event_names=["task_assigned"],
            conditions={},
            actions={"type": "notify_channels", "emails": ["a@example.com"]},
            active=True,
        )
        await plain.save(db)

        renamed = await client.patch(
            f"{_base_url(carrier.id)}/{legacy.id}",
            headers=headers,
            json={"name": "Renamed", "event_names": ["molly_digest", "task_assigned"]},
        )
        assert renamed.status_code == 200

        added = await client.patch(
            f"{_base_url(carrier.id)}/{plain.id}",
            headers=headers,
            json={"event_names": ["task_assigned", "molly_digest"]},
        )
        assert added.status_code == 422
        assert "molly_digest" in added.text

    @pytest.mark.asyncio
    async def test_list_events_without_carrier_role_returns_403(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        carrier = await _make_carrier(db, "9994002")

        response = await client.get(
            f"{_base_url(carrier.id)}/events",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403


# ---------------------------------------------------------------------------
# Review follow-ups: canonicalization, dedupe, explicit-null PATCH
# ---------------------------------------------------------------------------


class TestNotificationAutomationsReviewFollowups:
    @pytest.mark.asyncio
    async def test_create_uppercase_event_names_stored_canonical(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """CIEnum accepts any casing; the stored value must be canonical.

        Dispatch matching is a case-sensitive ``in`` against the canonical
        payload value — storing raw uppercase input would create rules that
        never fire.
        """
        carrier = await _make_carrier(db, "9995001")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Uppercase Event",
                "event_names": ["DOCUMENT_EXPIRING_SOON", "document_expiring_soon"],
                "emails": ["ops@example.com"],
            },
        )

        assert response.status_code == 201
        data = response.json()
        # Canonicalized AND case-insensitively deduped.
        assert data["event_names"] == ["document_expiring_soon"]

        rule = await UcAutomationRule.find(db, data["id"])
        assert rule.event_names == ["document_expiring_soon"]
        assert rule.event_name == "document_expiring_soon"

    @pytest.mark.asyncio
    async def test_create_duplicate_recipients_deduped(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "9995002")
        await give_carrier_access(db, admin_user, carrier)
        await _connect_group(db, carrier, "chat_1")
        await _connect_group(db, carrier, "chat_2")

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Dupe Recipients",
                "event_names": ["vehicle_pm_due"],
                "emails": ["ops@example.com", "ops@example.com"],
                "telegram_chat_ids": ["chat_1", "chat_1", "chat_2"],
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["emails"] == ["ops@example.com"]
        assert data["telegram_chat_ids"] == ["chat_1", "chat_2"]

    @pytest.mark.asyncio
    async def test_update_explicit_null_active_is_ignored(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH with ``"active": null`` must not null the NOT-NULL column."""
        carrier = await _make_carrier(db, "9995003")
        await give_carrier_access(db, admin_user, carrier)

        create = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Null Active",
                "event_names": ["vehicle_pm_due"],
                "emails": ["ops@example.com"],
            },
        )
        assert create.status_code == 201
        rule_id = create.json()["id"]

        response = await client.patch(
            f"{_base_url(carrier.id)}/{rule_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"active": None, "name": None, "description": "kept"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["active"] is True
        assert data["name"] == "Null Active"
        assert data["description"] == "kept"


class TestNotificationAutomationsChatIdBounds:
    @pytest.mark.asyncio
    async def test_create_with_overlong_chat_id_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """An id longer than the connected-chat columns allow can never be a
        destination, so it is refused rather than stored and echoed back."""
        carrier = await _make_carrier(db, "9997001")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Overlong Chat Id",
                "event_names": ["vehicle_pm_due"],
                "telegram_chat_ids": ["-" + "9" * 60],
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_with_blank_chat_id_only_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A blank entry is not a destination — it is dropped, which leaves
        the rule with no recipients at all."""
        carrier = await _make_carrier(db, "9997002")
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            f"{_base_url(carrier.id)}/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Blank Chat Id",
                "event_names": ["vehicle_pm_due"],
                "telegram_chat_ids": ["   "],
            },
        )

        assert response.status_code == 422
        assert "At least one" in response.json()["detail"]
