"""Unit tests for the shared call fan-out helpers in
``src/services/unifiedchat_service/calls/fanout.py``.

The helpers are deliberately pure (no DB / Redis) so they can be tested
without fixtures — each test builds a synthetic operator pool and asserts
the deduper / preference rules behave as the inbound /voice fan-out and
the in-call switch endpoint expect.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from fleetmule_core.models.uc_inbox import UcInboxType

from src.services.unifiedchat_service.calls.fanout import (
    count_switch_candidates,
    resolve_call_audience,
    select_fanout_identities,
)


def _inbox(*, inbox_id: int, inbox_type=UcInboxType.custom, carrier_id=None):
    inbox = MagicMock()
    inbox.id = inbox_id
    inbox.type = inbox_type
    inbox.carrier_id = carrier_id
    return inbox


class TestSelectFanoutIdentities:
    """Filter + dedupe rules used by both the initial ring and the switch."""

    def test_strips_identities_outside_allowed_inbox_set(self):
        """An identity minted against an inbox not in the allowed set is
        skipped — that's the rule that keeps a fan-out from cross-billing
        between Twilio accounts."""
        chosen = select_fanout_identities(
            online=["operator-1-10-aa", "operator-2-99-bb"],
            busy_user_ids=set(),
            allowed_inbox_ids={10},
            audience_inbox_ids=[],
            record_inbox_id=10,
        )
        assert chosen == ["operator-1-10-aa"]

    def test_strips_busy_users(self):
        chosen = select_fanout_identities(
            online=["operator-1-10-aa", "operator-2-10-bb"],
            busy_user_ids={1},
            allowed_inbox_ids={10},
            audience_inbox_ids=[],
            record_inbox_id=10,
        )
        assert chosen == ["operator-2-10-bb"]

    def test_strips_excluded_user_ids(self):
        """``exclude_user_ids`` is what lets the switch endpoint drop the
        operator initiating the transfer — without it the switch would
        immediately re-ring the same user."""
        chosen = select_fanout_identities(
            online=["operator-1-10-aa", "operator-2-10-bb"],
            busy_user_ids=set(),
            allowed_inbox_ids={10},
            audience_inbox_ids=[],
            record_inbox_id=10,
            exclude_user_ids={1},
        )
        assert chosen == ["operator-2-10-bb"]

    def test_dedupes_per_user(self):
        """A user with multiple matching Devices (tabs / inboxes) gets a
        single <Client> leg, not N parallel rings to the same browser."""
        chosen = select_fanout_identities(
            online=["operator-1-10-aa", "operator-1-10-bb", "operator-2-10-cc"],
            busy_user_ids=set(),
            allowed_inbox_ids={10},
            audience_inbox_ids=[],
            record_inbox_id=10,
        )
        users = sorted({ident.split("-")[1] for ident in chosen})
        assert users == ["1", "2"]
        assert len(chosen) == 2

    def test_prefers_carrier_system_default_inbox(self):
        """Admin holding identities on both the called primary inbox (10)
        and a carrier system-default inbox (20) gets the carrier one — so
        the call rings on the inbox the conversation records against."""
        chosen = select_fanout_identities(
            online=["operator-1-10-aa", "operator-1-20-bb"],
            busy_user_ids=set(),
            allowed_inbox_ids={10, 20},
            audience_inbox_ids=[20],
            record_inbox_id=10,
        )
        assert chosen == ["operator-1-20-bb"]

    def test_legacy_identities_without_inbox_segment_dropped(self):
        """``operator-{user}-{hex}`` (legacy) → ``inbox_id_from_identity``
        returns None, which isn't in any allowed set."""
        chosen = select_fanout_identities(
            online=["operator-1-aabbcc", "operator-2-10-bb"],
            busy_user_ids=set(),
            allowed_inbox_ids={10},
            audience_inbox_ids=[],
            record_inbox_id=10,
        )
        assert chosen == ["operator-2-10-bb"]


class TestResolveCallAudience:
    """Audience resolution for inbound calls.

    Carrier-owned inboxes are always confined to themselves. Calls to the
    platform primary fan out to carrier system-default inboxes for any
    carrier that has claimed the caller.
    """

    @pytest.mark.asyncio
    async def test_custom_inbox_returns_self_only(self):
        inbox = _inbox(inbox_id=42, inbox_type=UcInboxType.custom, carrier_id=7)
        allowed, audience_carriers, audience_inboxes = await resolve_call_audience(
            db=AsyncMock(),
            record_inbox=inbox,
        )
        assert allowed == {42}
        assert audience_carriers == []
        assert audience_inboxes == []

    @pytest.mark.asyncio
    async def test_primary_inbox_uses_stored_audience(self, monkeypatch):
        """When the conversation already has voice_audience_carrier_ids
        stamped on it, the mid-call switch reuses those ids rather than
        re-running the contact-phone lookup."""
        primary = _inbox(inbox_id=1, inbox_type=UcInboxType.primary)
        conversation = MagicMock()
        conversation.additional_attributes = {
            "voice_audience_carrier_ids": [5, 6],
        }

        async def fake_find_inboxes(_db, carrier_ids):
            assert carrier_ids == [5, 6]
            return [100, 101]

        monkeypatch.setattr(
            "src.services.unifiedchat_service.calls.fanout."
            "find_inbox_ids_routing_through_primary_voice",
            fake_find_inboxes,
        )

        allowed, audience_carriers, audience_inboxes = await resolve_call_audience(
            db=AsyncMock(),
            record_inbox=primary,
            conversation=conversation,
        )
        assert allowed == {1, 100, 101}
        assert audience_carriers == [5, 6]
        assert audience_inboxes == [100, 101]

    @pytest.mark.asyncio
    async def test_primary_inbox_falls_back_to_phone_lookup(self, monkeypatch):
        """Initial ring path — no conversation row yet. Audience is
        derived from the caller's phone via ``find_carrier_ids_with_contact_phone``."""
        primary = _inbox(inbox_id=1, inbox_type=UcInboxType.primary)

        async def fake_find_carriers(_db, phone):
            assert phone == "+15551234567"
            return [9]

        async def fake_find_inboxes(_db, carrier_ids):
            assert carrier_ids == [9]
            return [200]

        monkeypatch.setattr(
            "src.services.unifiedchat_service.calls.fanout."
            "find_carrier_ids_with_contact_phone",
            fake_find_carriers,
        )
        monkeypatch.setattr(
            "src.services.unifiedchat_service.calls.fanout."
            "find_inbox_ids_routing_through_primary_voice",
            fake_find_inboxes,
        )

        allowed, audience_carriers, audience_inboxes = await resolve_call_audience(
            db=AsyncMock(),
            record_inbox=primary,
            from_phone="+15551234567",
        )
        assert allowed == {1, 200}
        assert audience_carriers == [9]
        assert audience_inboxes == [200]


class TestCountSwitchCandidates:
    """End-to-end count helper used by the modal's button-visibility check."""

    @pytest.fixture(autouse=True)
    def _everyone_is_a_member(self, monkeypatch):
        # The mock session cannot answer the membership query; it has its own
        # tests against a real database.
        async def keep_all(_db, identities):
            return identities

        monkeypatch.setattr(
            "src.services.unifiedchat_service.calls.fanout.drop_non_member_identities",
            keep_all,
        )

    @pytest.mark.asyncio
    async def test_excludes_requesting_user_from_count(self, monkeypatch):
        inbox = _inbox(inbox_id=10, inbox_type=UcInboxType.custom, carrier_id=1)

        async def fake_online(_redis):
            return [
                "operator-1-10-aa",  # the requester — must be excluded
                "operator-2-10-bb",
                "operator-3-10-cc",
            ]

        async def fake_busy(_redis):
            return set()

        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.get_online_operators",
            fake_online,
        )
        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.get_busy_user_ids",
            fake_busy,
        )

        count, debug = await count_switch_candidates(
            db=AsyncMock(),
            redis=MagicMock(),
            record_inbox=inbox,
            conversation=None,
            exclude_user_id=1,
        )
        assert count == 2
        assert debug["online_total"] == 3
        assert debug["online_in_allowed_inbox"] == 3
        assert sorted(debug["other_users_in_inbox"]) == [2, 3]
        assert debug["busy_user_ids"] == []
        assert sorted(debug["other_users_not_busy"]) == [2, 3]

    @pytest.mark.asyncio
    async def test_returns_zero_when_only_requester_online(self, monkeypatch):
        inbox = _inbox(inbox_id=10, inbox_type=UcInboxType.custom, carrier_id=1)

        async def fake_online(_redis):
            return ["operator-1-10-aa"]

        async def fake_busy(_redis):
            return set()

        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.get_online_operators",
            fake_online,
        )
        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.get_busy_user_ids",
            fake_busy,
        )

        count, debug = await count_switch_candidates(
            db=AsyncMock(),
            redis=MagicMock(),
            record_inbox=inbox,
            conversation=None,
            exclude_user_id=1,
        )
        assert count == 0
        # Only the requester's identity is online — debug confirms the
        # "no other user in inbox" filter is what's dropping them.
        assert debug["online_total"] == 1
        assert debug["online_in_allowed_inbox"] == 1
        assert debug["other_users_in_inbox"] == []
