"""Integration tests for the carrier-memory (Molly-Carrier knowledge) endpoints.

Covers:
  GET    /api/v1/carriers/{client_id}/memories
  POST   /api/v1/carriers/{client_id}/memories
  PATCH  /api/v1/carriers/{client_id}/memories/{memory_id}
  DELETE /api/v1/carriers/{client_id}/memories/{memory_id}

Including RBAC (memory.view vs memory.manage) and cross-carrier isolation.
"""

from datetime import timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_memory import CarrierMemorySource
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from fleetmule_core.services import carrier_memory_service
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(
    db: AsyncSession, usdot: str, name: str = "Mem Carrier"
) -> Client:
    carrier = Client(name=name, usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _add_owner(db: AsyncSession, user: User, carrier: Client) -> None:
    membership = UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _make_member_with_role(
    db: AsyncSession,
    carrier: Client,
    owner: User,
    email: str,
    role_name: str,
) -> tuple[User, str]:
    """Create a carrier member with the given seeded role; return (user, token)."""
    user = User(
        email=email,
        first_name="Regular",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    membership = UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    )
    await membership.save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name=role_name, actor=owner
    )
    token = create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=24)
    )
    return user, token


async def _make_conversation(
    db: AsyncSession,
    carrier_id: int | None,
    *,
    contact_email: str | None = "dana@example.com",
    contact_phone: str | None = "+17205558891",
    telegram_username: str | None = None,
    channel_type: str = "email",
    telegram_chat_type: str | None = None,
    telegram_chat_title: str | None = None,
) -> UcConversation:
    """A carrier inbox thread with one message, so it has a channel to report."""
    inbox = UcInbox(carrier_id=carrier_id, name="Ops Inbox", email="ops@test.com")
    await inbox.save(db)
    contact = UcContact(
        carrier_id=carrier_id,
        name="Dana Ruiz",
        email=contact_email,
        phone_number=contact_phone,
        telegram_username=telegram_username,
    )
    await contact.save(db)
    existing = await db.exec(select(UcConversation))
    display_id = max((c.display_id for c in existing.all()), default=0) + 1
    conv = UcConversation(
        inbox_id=inbox.id,
        contact_id=contact.id,
        carrier_id=carrier_id,
        status="open",
        display_id=display_id,
        telegram_chat_type=telegram_chat_type,
        telegram_chat_title=telegram_chat_title,
    )
    await conv.save(db)
    msg = UcMessage(
        conversation_id=conv.id,
        inbox_id=inbox.id,
        carrier_id=carrier_id,
        content="We switched to Medstop last month.",
        channel_type=channel_type,
        message_type="incoming",
    )
    await msg.save(db)
    return conv


def _url(carrier_id: int, memory_id: int | None = None) -> str:
    base = f"/api/v1/carriers/{carrier_id}/memories"
    return f"{base}/{memory_id}" if memory_id is not None else base


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------------------
# CRUD happy paths (owner)
# ---------------------------------------------------------------------------


class TestCarrierMemoriesCrud:
    @pytest.mark.asyncio
    async def test_list_empty(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "MEM-0001")
        await _add_owner(db, admin_user, carrier)

        resp = await client.get(_url(carrier.id), headers=_auth(admin_token))
        assert resp.status_code == 200
        assert resp.json()["items"] == []

    @pytest.mark.asyncio
    async def test_create_then_list(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "MEM-0002")
        await _add_owner(db, admin_user, carrier)

        resp = await client.post(
            _url(carrier.id),
            headers=_auth(admin_token),
            json={
                "content": "Uses Medstop for drug scheduling",
                "category": "operations",
            },
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["content"] == "Uses Medstop for drug scheduling"
        assert body["category"] == "operations"
        assert body["source"] == "human"  # manual create, not AI
        assert body["source_conversation_id"] is None

        listed = await client.get(_url(carrier.id), headers=_auth(admin_token))
        assert listed.status_code == 200
        assert [m["content"] for m in listed.json()["items"]] == [
            "Uses Medstop for drug scheduling"
        ]

    @pytest.mark.asyncio
    async def test_create_invalid_category_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "MEM-0003")
        await _add_owner(db, admin_user, carrier)

        resp = await client.post(
            _url(carrier.id),
            headers=_auth(admin_token),
            json={"content": "x", "category": "bogus"},
        )
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_update(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "MEM-0004")
        await _add_owner(db, admin_user, carrier)
        mem = await carrier_memory_service.save_carrier_memory(
            db, carrier.id, "Uses MVRCheck"
        )
        await db.commit()

        resp = await client.patch(
            _url(carrier.id, mem.id),
            headers=_auth(admin_token),
            json={"content": "Moved to Supervision", "category": "operations"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["content"] == "Moved to Supervision"
        assert body["category"] == "operations"

    @pytest.mark.asyncio
    async def test_delete(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "MEM-0005")
        await _add_owner(db, admin_user, carrier)
        mem = await carrier_memory_service.save_carrier_memory(
            db, carrier.id, "Ephemeral fact"
        )
        await db.commit()

        resp = await client.delete(_url(carrier.id, mem.id), headers=_auth(admin_token))
        assert resp.status_code == 204

        listed = await client.get(_url(carrier.id), headers=_auth(admin_token))
        assert listed.json()["items"] == []

    @pytest.mark.asyncio
    async def test_delete_not_found_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "MEM-0006")
        await _add_owner(db, admin_user, carrier)

        resp = await client.delete(
            _url(carrier.id, 999_999), headers=_auth(admin_token)
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Search + category filter on GET (relevance retrieval for the Knowledge tab)
# ---------------------------------------------------------------------------


class TestCarrierMemoriesSearch:
    @pytest.mark.asyncio
    async def test_search_query_returns_only_matches(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "MEM-SRCH-1")
        await _add_owner(db, admin_user, carrier)
        await carrier_memory_service.save_carrier_memory(
            db, carrier.id, "Uses Medstop for drug scheduling"
        )
        await carrier_memory_service.save_carrier_memory(
            db, carrier.id, "Sarah is the safety manager"
        )
        await db.commit()

        resp = await client.get(
            _url(carrier.id), params={"q": "drug"}, headers=_auth(admin_token)
        )
        assert resp.status_code == 200
        assert [m["content"] for m in resp.json()["items"]] == [
            "Uses Medstop for drug scheduling"
        ]

    @pytest.mark.asyncio
    async def test_search_no_match_returns_empty(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "MEM-SRCH-2")
        await _add_owner(db, admin_user, carrier)
        await carrier_memory_service.save_carrier_memory(
            db, carrier.id, "Uses Medstop for drug scheduling"
        )
        await db.commit()

        resp = await client.get(
            _url(carrier.id),
            params={"q": "nonexistent-vendor"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200
        assert resp.json()["items"] == []

    @pytest.mark.asyncio
    async def test_category_filter_lists_one_bucket(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "MEM-SRCH-3")
        await _add_owner(db, admin_user, carrier)
        await carrier_memory_service.save_carrier_memory(
            db, carrier.id, "Uses Medstop", category="operations"
        )
        await carrier_memory_service.save_carrier_memory(
            db, carrier.id, "Sarah is the safety manager", category="personnel"
        )
        await db.commit()

        resp = await client.get(
            _url(carrier.id),
            params={"category": "personnel"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200
        assert [m["content"] for m in resp.json()["items"]] == [
            "Sarah is the safety manager"
        ]

    @pytest.mark.asyncio
    async def test_search_with_category(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "MEM-SRCH-4")
        await _add_owner(db, admin_user, carrier)
        await carrier_memory_service.save_carrier_memory(
            db, carrier.id, "Medstop handles scheduling", category="operations"
        )
        await carrier_memory_service.save_carrier_memory(
            db, carrier.id, "Medstop is run by our old ops lead", category="personnel"
        )
        await db.commit()

        resp = await client.get(
            _url(carrier.id),
            params={"q": "Medstop", "category": "operations"},
            headers=_auth(admin_token),
        )
        assert resp.status_code == 200
        assert [m["content"] for m in resp.json()["items"]] == [
            "Medstop handles scheduling"
        ]

    @pytest.mark.asyncio
    async def test_invalid_category_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "MEM-SRCH-5")
        await _add_owner(db, admin_user, carrier)

        resp = await client.get(
            _url(carrier.id), params={"category": "bogus"}, headers=_auth(admin_token)
        )
        assert resp.status_code == 422


class TestCarrierMemoriesPagination:
    @pytest.mark.asyncio
    async def test_limit_offset_and_has_more(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Envelope pages the newest-first list and flags has_more correctly."""
        carrier = await _make_carrier(db, "MEM-PAGE-1")
        await _add_owner(db, admin_user, carrier)
        for i in range(5):
            await carrier_memory_service.save_carrier_memory(
                db, carrier.id, f"Fact {i}"
            )
        await db.commit()

        # Page 1: newest 2, more remain.
        p1 = await client.get(
            _url(carrier.id),
            params={"limit": 2, "offset": 0},
            headers=_auth(admin_token),
        )
        assert p1.status_code == 200
        body1 = p1.json()
        assert [m["content"] for m in body1["items"]] == ["Fact 4", "Fact 3"]
        assert body1 == {**body1, "limit": 2, "offset": 0, "has_more": True}

        # Last page: 1 item, no more.
        p3 = await client.get(
            _url(carrier.id),
            params={"limit": 2, "offset": 4},
            headers=_auth(admin_token),
        )
        body3 = p3.json()
        assert [m["content"] for m in body3["items"]] == ["Fact 0"]
        assert body3["has_more"] is False

    @pytest.mark.asyncio
    async def test_limit_out_of_range_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "MEM-PAGE-2")
        await _add_owner(db, admin_user, carrier)
        resp = await client.get(
            _url(carrier.id), params={"limit": 0}, headers=_auth(admin_token)
        )
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# RBAC + isolation
# ---------------------------------------------------------------------------


class TestCarrierMemoriesRbac:
    @pytest.mark.asyncio
    async def test_viewer_can_read_but_not_manage(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        """A viewer holds memory.view (GET 200) but not memory.manage (POST 403)."""
        carrier = await _make_carrier(db, "MEM-0007")
        await _add_owner(db, admin_user, carrier)
        _viewer, viewer_token = await _make_member_with_role(
            db, carrier, admin_user, "viewer@example.com", "viewer"
        )

        get_resp = await client.get(_url(carrier.id), headers=_auth(viewer_token))
        assert get_resp.status_code == 200

        post_resp = await client.post(
            _url(carrier.id),
            headers=_auth(viewer_token),
            json={"content": "should be blocked"},
        )
        assert post_resp.status_code == 403

    @pytest.mark.asyncio
    async def test_recruiter_can_manage(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        """Recruiter is granted memory.manage explicitly."""
        carrier = await _make_carrier(db, "MEM-0008")
        await _add_owner(db, admin_user, carrier)
        _rec, rec_token = await _make_member_with_role(
            db, carrier, admin_user, "recruiter@example.com", "recruiter"
        )

        resp = await client.post(
            _url(carrier.id),
            headers=_auth(rec_token),
            json={"content": "Founded in 2019", "category": "business"},
        )
        assert resp.status_code == 201

    @pytest.mark.asyncio
    async def test_cross_carrier_isolation(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Owner of carrier A cannot reach carrier B's memories (no membership)."""
        carrier_a = await _make_carrier(db, "MEM-0009-A")
        carrier_b = await _make_carrier(db, "MEM-0009-B")
        await _add_owner(db, admin_user, carrier_a)
        # admin_user has NO membership in carrier_b.
        await carrier_memory_service.save_carrier_memory(
            db, carrier_b.id, "Secret B fact"
        )
        await db.commit()

        resp = await client.get(_url(carrier_b.id), headers=_auth(admin_token))
        assert resp.status_code in (403, 404)  # tenant isolation at the dep layer


# ---------------------------------------------------------------------------
# Source provenance — where each fact was captured
# ---------------------------------------------------------------------------


class TestCarrierMemorySource:
    @pytest.mark.asyncio
    async def test_list_hydrates_origin_conversation(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "MEM-0010")
        await _add_owner(db, admin_user, carrier)
        conv = await _make_conversation(db, carrier.id)
        await carrier_memory_service.save_carrier_memory(
            db,
            carrier.id,
            "Uses Medstop for drug scheduling",
            memory_key="vendor:drug-scheduling",
            source=CarrierMemorySource.ai_agent,
            source_conversation_id=conv.id,
        )
        await db.commit()

        resp = await client.get(_url(carrier.id), headers=_auth(admin_token))
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        assert item["source"] == "ai_agent"
        assert item["source_conversation"] == {
            "id": conv.id,
            "channel": "email",
            "contact_address": "dana@example.com",
        }

    @pytest.mark.asyncio
    async def test_address_matches_the_channel_not_first_field(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """An SMS thread reports the phone number, never the contact's email."""
        carrier = await _make_carrier(db, "MEM-0015")
        await _add_owner(db, admin_user, carrier)
        conv = await _make_conversation(db, carrier.id, channel_type="sms")
        await carrier_memory_service.save_carrier_memory(
            db,
            carrier.id,
            "Prefers texts over calls",
            source=CarrierMemorySource.ai_agent,
            source_conversation_id=conv.id,
        )
        await db.commit()

        resp = await client.get(_url(carrier.id), headers=_auth(admin_token))
        source = resp.json()["items"][0]["source_conversation"]
        assert source["channel"] == "sms"
        assert source["contact_address"] == "+17205558891"

    @pytest.mark.asyncio
    async def test_telegram_direct_uses_handle(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "MEM-0016")
        await _add_owner(db, admin_user, carrier)
        conv = await _make_conversation(
            db, carrier.id, channel_type="telegram", telegram_username="dana_ruiz"
        )
        await carrier_memory_service.save_carrier_memory(
            db,
            carrier.id,
            "Reachable on Telegram after hours",
            source=CarrierMemorySource.ai_agent,
            source_conversation_id=conv.id,
        )
        await db.commit()

        resp = await client.get(_url(carrier.id), headers=_auth(admin_token))
        source = resp.json()["items"][0]["source_conversation"]
        assert source["contact_address"] == "@dana_ruiz"

    @pytest.mark.asyncio
    async def test_group_chat_uses_chat_title(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "MEM-0011")
        await _add_owner(db, admin_user, carrier)
        conv = await _make_conversation(
            db,
            carrier.id,
            channel_type="telegram",
            telegram_chat_type="group",
            telegram_chat_title="Dispatch Crew",
        )
        await carrier_memory_service.save_carrier_memory(
            db,
            carrier.id,
            "Dispatch runs 6am-6pm",
            source=CarrierMemorySource.ai_agent,
            source_conversation_id=conv.id,
        )
        await db.commit()

        resp = await client.get(_url(carrier.id), headers=_auth(admin_token))
        source = resp.json()["items"][0]["source_conversation"]
        assert source["contact_address"] == "Dispatch Crew"
        assert source["channel"] == "telegram"

    @pytest.mark.asyncio
    async def test_manual_fact_has_no_source_conversation(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "MEM-0012")
        await _add_owner(db, admin_user, carrier)

        resp = await client.post(
            _url(carrier.id),
            headers=_auth(admin_token),
            json={"content": "Founded in 2019", "category": "business"},
        )
        assert resp.status_code == 201
        assert resp.json()["source_conversation"] is None

    @pytest.mark.asyncio
    async def test_conversation_from_another_carrier_is_not_exposed(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A re-homed origin thread drops out rather than leaking its contact."""
        carrier = await _make_carrier(db, "MEM-0013-A")
        other = await _make_carrier(db, "MEM-0013-B")
        await _add_owner(db, admin_user, carrier)
        conv = await _make_conversation(db, other.id)
        await carrier_memory_service.save_carrier_memory(
            db,
            carrier.id,
            "Fact whose thread moved carriers",
            source=CarrierMemorySource.ai_agent,
            source_conversation_id=conv.id,
        )
        await db.commit()

        resp = await client.get(_url(carrier.id), headers=_auth(admin_token))
        item = resp.json()["items"][0]
        assert item["source_conversation_id"] == conv.id
        assert item["source_conversation"] is None

    @pytest.mark.asyncio
    async def test_update_keeps_source_conversation(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "MEM-0014")
        await _add_owner(db, admin_user, carrier)
        conv = await _make_conversation(db, carrier.id)
        mem = await carrier_memory_service.save_carrier_memory(
            db,
            carrier.id,
            "Uses MVRCheck",
            source=CarrierMemorySource.ai_agent,
            source_conversation_id=conv.id,
        )
        await db.commit()

        resp = await client.patch(
            _url(carrier.id, mem.id),
            headers=_auth(admin_token),
            json={"content": "Moved to Supervision"},
        )
        assert resp.status_code == 200
        assert resp.json()["source_conversation"]["id"] == conv.id
