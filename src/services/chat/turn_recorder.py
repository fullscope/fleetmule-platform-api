"""What the web route stores from a Molly turn (CS-22, PD-07).

``Molly.open_web_stream`` owns the stream and calls two hooks, each at most once:

* ``on_done`` -- the assistant row: the reply *as shown*, the model, the turn's
  tokens, the cards the turn handed over (files, approvals, carrier switches,
  guides) and the run id in an ``attachments`` entry of ``kind: turn`` so history
  can match the row to its snapshot; and the carrier the turn ended in, written
  onto the conversation row so the next turn starts there (``Molly`` may have
  switched it with ``use_carrier``). Billing is the ``UsageSink``'s and history
  the ``HistoryStore``'s; this stores rows only;
* ``on_failed`` -- the tombstone (what the person was told, plus the carrier
  switches and guides the turn made, so a reload redraws them), and the carrier a
  failure carries (never cleared).

A write that fails is logged and swallowed: a database hiccup must not turn a
delivered answer into a failed stream. Every write opens a session of its own:
the turn runs in its own task and a tool may be using ``deps.db`` (or have left it
mid-transaction) at the same moment.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime
from typing import Any
from uuid import UUID

import structlog
from fleetmule_agents import TurnCards, TurnFailure, TurnResult
from fleetmule_core.db.session import AsyncSessionPool
from fleetmule_core.models.chat import ChatMessage
from fleetmule_core.services.chat.chat_service import ChatService

from src.services.chat.wire import (
    ACTION_CARD_KIND,
    CARRIER_SWITCH_KIND,
    GUIDE_KIND,
    TURN_ENTRY_KIND,
)

logger = structlog.get_logger(__name__)


def _turn_state_entries(cards: TurnCards) -> list[dict[str, Any]]:
    """Carrier switches and guides, as stored (what a reload must redraw)."""
    entries: list[dict[str, Any]] = [
        {"kind": CARRIER_SWITCH_KIND, **s} for s in cards.carrier_switches
    ]
    entries += [{**g, "kind": GUIDE_KIND} for g in cards.guides]
    return entries


def _attachments(
    cards: TurnCards,
    run_id: str | None,
    extra_file_cards: Iterable[dict[str, str]] = (),
) -> list[dict[str, Any]]:
    # Stored shape matches the frontend ``ChatAttachment`` schema so the DB
    # refetch replaces the in-flight cards seamlessly. A file the surface made
    # itself (a spreadsheet export) joins the streamed ones, once per link.
    file_cards = list(cards.file_cards)
    seen = {c["signed_url"] for c in file_cards}
    for card in extra_file_cards:
        if card.get("signed_url") and card["signed_url"] not in seen:
            seen.add(card["signed_url"])
            file_cards.append(card)
    entries: list[dict[str, Any]] = [
        {"filename": c["filename"], "mediaType": c["mime"], "url": c["signed_url"]}
        for c in file_cards
    ]
    entries += [{**card, "kind": ACTION_CARD_KIND} for card in cards.action_cards]
    entries += _turn_state_entries(cards)
    if run_id:
        entries.append({"kind": TURN_ENTRY_KIND, "run_id": run_id})
    return entries


class TurnRecorder:
    def __init__(
        self,
        service: ChatService,
        conversation_id: UUID,
        extra_file_cards: Callable[[], Iterable[dict[str, str]]] | None = None,
    ) -> None:
        self.service = service
        self.conversation_id = conversation_id
        #: File cards the surface made outside the event stream (exports).
        self._extra_file_cards = extra_file_cards
        #: True once this turn's user row is written. A tombstone answers a
        #: stored message; without one it would be a reply to nothing.
        self.user_row_stored = False

    async def store_user_message(
        self,
        content: str,
        *,
        message_id: UUID,
        attachments: list[dict[str, Any]] | None,
    ) -> None:
        """Write the turn's user row, on a session of its own.

        The stream's ``before_turn`` step, and the first: it is not best-effort.
        An error propagates, the stream ends the turn (error chunk, ``on_failed``)
        and the model is never called, so the transcript never holds an answer
        without its question.
        """
        async with AsyncSessionPool() as db:
            await self.service.add_user_message(
                db,
                self.conversation_id,
                content,
                attachments=attachments,
                message_id=message_id,
            )
        self.user_row_stored = True

    def report_file_failures(self, failures: Iterable[tuple[str, str]]) -> None:
        """Log each attached file the facade could not read, for ops.

        ``(ops_tag, filename)`` pairs: the filename only, never the content.
        """
        for ops_tag, filename in failures:
            logger.error(
                "chat_file_read_failed",
                conversation_id=str(self.conversation_id),
                ops_tag=ops_tag,
                filename=filename,
            )

    async def persist_carrier(
        self, carrier_id: int | None, confirmed_at: datetime | None
    ) -> None:
        """Save the carrier a turn ended in as the conversation's current one.

        Own session, best-effort (see the module docstring): a missed write
        costs the next turn its start carrier, never the delivered answer.
        """
        try:
            async with AsyncSessionPool() as db:
                await self.service.set_conversation_carrier(
                    db, self.conversation_id, carrier_id, confirmed_at
                )
        except Exception:
            logger.warning(
                "chat_persist_carrier_failed",
                conversation_id=str(self.conversation_id),
                exc_info=True,
            )

    async def on_done(self, result: TurnResult) -> None:
        done = result.done
        self.report_file_failures(done.file_failures)
        await self.persist_carrier(done.carrier_id, done.carrier_confirmed_at)
        try:
            async with AsyncSessionPool() as db:
                await self.service.add_assistant_message(
                    db,
                    self.conversation_id,
                    done.reply,
                    model_spec=done.model,
                    input_tokens=done.input_tokens,
                    output_tokens=done.output_tokens,
                    attachments=_attachments(
                        result.cards,
                        done.run_id,
                        self._extra_file_cards() if self._extra_file_cards else (),
                    ),
                )
        except Exception:
            logger.warning(
                "chat_persist_result_failed",
                conversation_id=str(self.conversation_id),
                exc_info=True,
            )

    async def on_failed(self, failure: TurnFailure) -> None:
        if not self.user_row_stored:
            # The turn ended before the user's row was written (that write
            # failed, or Stop landed first): no tombstone and no carrier write,
            # there is no message for them to answer.
            logger.warning(
                "chat_failure_without_user_row",
                conversation_id=str(self.conversation_id),
                stopped=failure.stopped,
            )
            return
        failed = failure.failed
        if failed is not None:
            self.report_file_failures(failed.file_failures)
            # A switch made before the failure stands (``Failed`` carries the
            # live carrier). Never clear the row's carrier on a failure: no
            # carrier here would be the turn failing before it knew one.
            if failed.carrier_id is not None:
                await self.persist_carrier(
                    failed.carrier_id, failed.carrier_confirmed_at
                )
        try:
            async with AsyncSessionPool() as db:
                entries = _turn_state_entries(failure.cards)
                if entries:
                    # The service's tombstone takes no attachments; write the
                    # same row (assistant, the notice) with the turn's state.
                    await ChatMessage(
                        conversation_id=self.conversation_id,
                        role="assistant",
                        content=failure.text,
                        attachments=entries,
                    ).save(db)
                else:
                    await self.service.add_error_tombstone(
                        db, self.conversation_id, content=failure.text
                    )
        except Exception:
            logger.warning(
                "chat_tombstone_persist_failed",
                conversation_id=str(self.conversation_id),
                exc_info=True,
            )
