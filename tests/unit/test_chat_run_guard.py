"""Unit tests for the per-conversation run guard in ``src.routes.chat``.

Background (QA sweep gs-e2e-6, ``screenshots/gs-e2e-6/uvicorn.log``): two
browser sessions of one user landed on the same conversation and the server
accepted a second ``/stream`` on it seven seconds into the first
(``a3b2556b``, requests ``e63faf6c`` then ``122b3d30``, both 200). The two
runs each loaded a history missing the other's turn and interleaved their
rows. The selection of the conversation was the web client's; what the API
owns is that one conversation never carries two live runs, that a run is
only ever addressed by the id in the path, and that an explicit create
always inserts.

Covers:

* ``_ConversationRunRegistry`` — exclusive claim, idempotent release, a
  stale release cannot evict a newer claim.
* ``_build_streaming_response`` — the claim is released when the producer
  ends, on completion and on client disconnect.
* HTTP — a second ``/stream`` on a live conversation is 409 and persists
  nothing (``prepare_run`` is never reached); the slot reopens when the
  first stream ends; both carrier-scoped and global routes.
* HTTP — there is no id-less stream route, and ``POST .../conversations``
  twice yields two conversations even while the first has no messages.

Streaming tests mock at the ``VercelAIAdapter`` boundary like
``test_chat_streaming_response.py``; the HTTP tests additionally mock
``ChatService.prepare_run`` so no history is loaded and no model is built.
"""

from __future__ import annotations

import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.chat import ChatConversation
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

import src.agents_setup as _agents_setup
from src.routes import chat as chat_route
from src.routes.chat import (
    _active_runs,
    _build_streaming_response,
    _claim_conversation_run,
    _ConversationRunRegistry,
)
from tests.conftest import give_carrier_access
from tests.unit.test_chat_streaming_response import (
    _drain,
    _fake_prepared_run,
    _install_vercel_adapter_mock,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fake_service() -> MagicMock:
    service = MagicMock()
    service.persist_result = AsyncMock()
    service.persist_error_tombstone = AsyncMock()
    return service


def _stalling_adapter(
    stall: asyncio.Event, entered: asyncio.Event | None = None
) -> MagicMock:
    """``VercelAIAdapter`` mock whose stream yields nothing until ``stall`` is set."""

    async def _encode_stream(*_a, **_kw):
        if entered is not None:
            entered.set()
        await stall.wait()
        yield 'data: {"type":"text-delta","id":"1","delta":"done"}\n\n'

    event_stream = MagicMock()
    event_stream.transform_stream = MagicMock(return_value=MagicMock())
    event_stream.encode_stream = _encode_stream
    adapter_instance = MagicMock()
    adapter_instance.build_event_stream = MagicMock(return_value=event_stream)
    adapter_instance.run_stream_native = MagicMock(return_value=MagicMock())
    return MagicMock(return_value=adapter_instance)


async def _wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


@pytest.fixture
def chat_enabled(monkeypatch: pytest.MonkeyPatch, test_settings) -> None:
    """Open the feature gate and the agents-configured gate for one test."""
    monkeypatch.setattr(test_settings, "CHAT_ENABLED", True)
    monkeypatch.setattr(_agents_setup, "_agents_configured", True)


async def _make_carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(
        name=f"Run Guard Carrier {usdot}",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _make_conversation(
    db: AsyncSession, client_id: int | None, user_id: int
) -> ChatConversation:
    conv = ChatConversation(client_id=client_id, user_id=user_id, title="t")
    await conv.save(db)
    return conv


# ---------------------------------------------------------------------------
# Registry semantics
# ---------------------------------------------------------------------------


class TestConversationRunRegistry:
    def test_claim_is_exclusive_until_released(self) -> None:
        registry = _ConversationRunRegistry()
        conv_id = uuid.uuid4()

        first = registry.claim(conv_id)
        assert first is not None
        assert registry.is_active(conv_id)
        # Second caller loses while the first holds the slot.
        assert registry.claim(conv_id) is None
        # Other conversations are unaffected.
        assert registry.claim(uuid.uuid4()) is not None

        first.release()
        assert not registry.is_active(conv_id)
        assert registry.claim(conv_id) is not None

    def test_release_is_idempotent_and_stale_release_keeps_newer_claim(
        self,
    ) -> None:
        registry = _ConversationRunRegistry()
        conv_id = uuid.uuid4()

        first = registry.claim(conv_id)
        assert first is not None
        first.release()
        second = registry.claim(conv_id)
        assert second is not None

        # A late second release from the finished run must not evict the run
        # that replaced it.
        first.release()
        assert registry.is_active(conv_id)
        assert registry.claim(conv_id) is None

        second.release()
        assert not registry.is_active(conv_id)

    def test_claim_conversation_run_raises_409_when_busy(self) -> None:
        conv_id = uuid.uuid4()
        claim = _claim_conversation_run(conv_id)
        try:
            with pytest.raises(HTTPException) as exc_info:
                _claim_conversation_run(conv_id)
            assert exc_info.value.status_code == 409
            assert "already streaming" in exc_info.value.detail
        finally:
            claim.release()
        assert not _active_runs.is_active(conv_id)


# ---------------------------------------------------------------------------
# Claim lifetime is the producer task's lifetime
# ---------------------------------------------------------------------------


class TestClaimLifetime:
    async def test_claim_released_when_stream_completes(self) -> None:
        run = _fake_prepared_run()
        claim = _claim_conversation_run(run.conversation_id)
        adapter_cls = _install_vercel_adapter_mock(
            chunks=['data: {"type":"text-delta","id":"1","delta":"hi"}\n\n']
        )

        with patch("pydantic_ai.ui.vercel_ai.VercelAIAdapter", new=adapter_cls):
            response = _build_streaming_response(
                MagicMock(), _fake_service(), run, file_parts=None, run_claim=claim
            )
            # Held for as long as the run is in flight...
            assert _active_runs.is_active(run.conversation_id)
            await _drain(response)

        # ...and gone once the producer has finished.
        assert not _active_runs.is_active(run.conversation_id)

    async def test_claim_released_when_client_disconnects(self) -> None:
        run = _fake_prepared_run()
        claim = _claim_conversation_run(run.conversation_id)
        entered = asyncio.Event()
        never = asyncio.Event()
        adapter_cls = _stalling_adapter(never, entered)

        with patch("pydantic_ai.ui.vercel_ai.VercelAIAdapter", new=adapter_cls):
            response = _build_streaming_response(
                MagicMock(), _fake_service(), run, file_parts=None, run_claim=claim
            )
            body_iter = response.body_iterator  # type: ignore[attr-defined]
            await asyncio.wait_for(body_iter.__anext__(), timeout=1.0)
            await asyncio.wait_for(entered.wait(), timeout=1.0)
            assert _active_runs.is_active(run.conversation_id)

            # Client goes away: the generator closes and cancels the producer.
            await body_iter.aclose()

        assert not _active_runs.is_active(run.conversation_id)

    async def test_no_claim_means_no_registry_interaction(self) -> None:
        """Callers without a claim (tests, future surfaces) are unaffected."""
        run = _fake_prepared_run()
        adapter_cls = _install_vercel_adapter_mock(chunks=[])
        with patch("pydantic_ai.ui.vercel_ai.VercelAIAdapter", new=adapter_cls):
            response = _build_streaming_response(
                MagicMock(), _fake_service(), run, file_parts=None
            )
            await _drain(response)
        assert not _active_runs.is_active(run.conversation_id)


# ---------------------------------------------------------------------------
# HTTP: second stream on a live conversation is 409
# ---------------------------------------------------------------------------


async def _assert_conflict_then_reopen(
    client: AsyncClient,
    stream_url: str,
    token: str,
    conv_id: uuid.UUID,
) -> None:
    """Drive the gs-e2e-6 scenario against ``stream_url``.

    First request stalls mid-run; the second is rejected with 409 without
    reaching ``prepare_run``; once the first finishes a third is accepted.
    """
    headers = {"Authorization": f"Bearer {token}"}
    stall = asyncio.Event()
    entered = asyncio.Event()
    fake_run = _fake_prepared_run()
    fake_run.conversation_id = conv_id
    prepare_run = AsyncMock(return_value=fake_run)

    with (
        patch("src.routes.chat.ChatService.prepare_run", new=prepare_run),
        patch(
            "pydantic_ai.ui.vercel_ai.VercelAIAdapter",
            new=_stalling_adapter(stall, entered),
        ),
    ):
        first = asyncio.create_task(
            client.post(stream_url, json={"message": "first"}, headers=headers)
        )
        try:
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            assert _active_runs.is_active(conv_id)

            second = await client.post(
                stream_url, json={"message": "second"}, headers=headers
            )
            assert second.status_code == 409
            assert "already streaming" in second.json()["detail"]
            # The rejected turn never persisted a user message: prepare_run —
            # which is where the row is written — ran for the first only.
            assert prepare_run.await_count == 1
            # And it did not disturb the live run's slot.
            assert _active_runs.is_active(conv_id)
        finally:
            stall.set()

        first_resp = await asyncio.wait_for(first, timeout=5.0)
        assert first_resp.status_code == 200
        await _wait_until(lambda: not _active_runs.is_active(conv_id))

        # Slot reopened: the next turn is accepted.
        third = await client.post(
            stream_url, json={"message": "third"}, headers=headers
        )
        assert third.status_code == 200
        assert prepare_run.await_count == 2
        await _wait_until(lambda: not _active_runs.is_active(conv_id))


class TestStreamEndpointConflict:
    async def test_carrier_stream_rejects_second_run_on_live_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        chat_enabled: None,
    ) -> None:
        carrier = await _make_carrier(db, "RG0000001")
        await give_carrier_access(db, admin_user, carrier)
        conv = await _make_conversation(db, carrier.id, admin_user.id)

        await _assert_conflict_then_reopen(
            client,
            f"/api/v1/carriers/{carrier.id}/chat/conversations/{conv.id}/stream",
            admin_token,
            conv.id,
        )

    async def test_global_stream_rejects_second_run_on_live_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        chat_enabled: None,
    ) -> None:
        conv = await _make_conversation(db, None, admin_user.id)

        await _assert_conflict_then_reopen(
            client,
            f"/api/v1/chat/conversations/{conv.id}/stream",
            admin_token,
            conv.id,
        )

    async def test_claim_released_when_prepare_run_fails(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        chat_enabled: None,
    ) -> None:
        """A turn that dies before streaming must not leave the slot taken."""
        carrier = await _make_carrier(db, "RG0000002")
        await give_carrier_access(db, admin_user, carrier)
        conv = await _make_conversation(db, carrier.id, admin_user.id)
        url = f"/api/v1/carriers/{carrier.id}/chat/conversations/{conv.id}/stream"
        headers = {"Authorization": f"Bearer {admin_token}"}

        with patch(
            "src.routes.chat.ChatService.prepare_run",
            new=AsyncMock(side_effect=RuntimeError("boom")),
        ):
            # ASGITransport re-raises unhandled app exceptions; an app-level
            # handler would turn it into a 5xx instead. Either is "no stream".
            try:
                resp = await client.post(url, json={"message": "x"}, headers=headers)
            except RuntimeError:
                pass
            else:
                assert resp.status_code >= 500

        assert not _active_runs.is_active(conv.id)

    async def test_non_owner_sees_404_not_409_for_live_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
        chat_enabled: None,
    ) -> None:
        """The claim sits behind the ownership check: no cross-user probing."""
        carrier = await _make_carrier(db, "RG0000003")
        await give_carrier_access(db, admin_user, carrier)
        await give_carrier_access(db, test_user, carrier)
        conv = await _make_conversation(db, carrier.id, admin_user.id)

        claim = _claim_conversation_run(conv.id)
        try:
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/chat/conversations/{conv.id}/stream",
                json={"message": "x"},
                headers={"Authorization": f"Bearer {test_token}"},
            )
        finally:
            claim.release()
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# HTTP: conversation identity is explicit
# ---------------------------------------------------------------------------


class TestConversationIdentityIsExplicit:
    async def test_there_is_no_id_less_stream_route(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        chat_enabled: None,
    ) -> None:
        """A stream that names no conversation cannot bind to anything.

        ``POST .../conversations/stream`` has no handler: the path only
        matches ``GET .../conversations/{conversation_id}`` (405) or, should
        routing change, ``/{conversation_id}/stream`` with the literal
        ``"stream"`` as the id (422). Either way no run starts — there is no
        route that picks a conversation for the caller.
        """
        carrier = await _make_carrier(db, "RG0000004")
        await give_carrier_access(db, admin_user, carrier)
        await _make_conversation(db, carrier.id, admin_user.id)
        headers = {"Authorization": f"Bearer {admin_token}"}

        with patch(
            "src.routes.chat.ChatService.prepare_run", new=AsyncMock()
        ) as prepare_run:
            carrier_resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/chat/conversations/stream",
                json={"message": "x"},
                headers=headers,
            )
            global_resp = await client.post(
                "/api/v1/chat/conversations/stream",
                json={"message": "x"},
                headers=headers,
            )
        assert carrier_resp.status_code in (405, 422)
        assert global_resp.status_code in (405, 422)
        prepare_run.assert_not_awaited()

    async def test_create_twice_yields_two_conversations_even_when_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        chat_enabled: None,
    ) -> None:
        """An explicit create never hands back an existing (empty) thread."""
        carrier = await _make_carrier(db, "RG0000005")
        await give_carrier_access(db, admin_user, carrier)
        url = f"/api/v1/carriers/{carrier.id}/chat/conversations"
        headers = {"Authorization": f"Bearer {admin_token}"}

        first = await client.post(url, json={}, headers=headers)
        second = await client.post(url, json={}, headers=headers)
        assert first.status_code == 201
        assert second.status_code == 201
        assert first.json()["id"] != second.json()["id"]

        # Both are real rows. Read back one by one: the history list leaves out
        # a conversation nobody has written in yet.
        for created in (first, second):
            fetched = await client.get(f"{url}/{created.json()['id']}", headers=headers)
            assert fetched.status_code == 200

        # Same contract on the global route.
        g_first = await client.post(
            "/api/v1/chat/conversations", json={}, headers=headers
        )
        g_second = await client.post(
            "/api/v1/chat/conversations", json={}, headers=headers
        )
        assert g_first.status_code == 201
        assert g_second.status_code == 201
        assert g_first.json()["id"] != g_second.json()["id"]
