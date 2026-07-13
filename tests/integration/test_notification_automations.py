"""Integration tests for the notification automations endpoints.

Base URL pattern: /api/v1/carriers/{client_id}/notification-automations
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.uc_automation_rule import UcAutomationRule
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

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
