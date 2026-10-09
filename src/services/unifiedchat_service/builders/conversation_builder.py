import structlog
from fleetmule_core.models.uc_conversation import ConversationStatus, UcConversation
from sqlalchemy import func
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.ingest_locks import (
    DISPLAY_ID_LOCK_KEY,
    conversation_lock_key,
    uc_advisory_xact_lock,
)

logger = structlog.get_logger(__name__)


class ConversationBuilder:
    """Find or create a conversation for an incoming message."""

    def __init__(
        self,
        db: AsyncSession,
        inbox_id: int,
        contact_id: int,
        carrier_id: int | None = None,
        lock_to_single: bool = False,
    ):
        self.db = db
        self.carrier_id = carrier_id
        self.inbox_id = inbox_id
        self.contact_id = contact_id
        self.lock_to_single = lock_to_single

    async def find_or_create(
        self,
        status: str = ConversationStatus.pending,
        identifier: str | None = None,
        additional_attributes: dict | None = None,
        reuse_archived: bool = False,
    ) -> tuple[UcConversation, bool]:
        """Return (conversation, created) tuple.

        ``reuse_archived`` also reuses an archived conversation, so a sender
        whose mail is filed away lands in one archived thread rather than a new
        one per email.
        """
        existing = await self._find_existing(identifier, reuse_archived)
        if existing:
            return existing, False

        # Two first messages from one sender arrive together often enough (a
        # driver's burst of texts, a webhook redelivered while the first copy
        # is still running), so the lookup is repeated under a lock before
        # inserting. The display id is a global maximum plus one and needs its
        # own lock; it is always taken second, so two creates cannot deadlock.
        await uc_advisory_xact_lock(
            self.db,
            conversation_lock_key(
                self.inbox_id, contact_id=self.contact_id, identifier=identifier
            ),
        )
        existing = await self._find_existing(identifier, reuse_archived)
        if existing:
            # Nothing to insert, so end the transaction now: the lock would
            # otherwise be held until the caller's next commit, which on the
            # send paths comes after a provider call.
            await self.db.commit()
            return existing, False

        await uc_advisory_xact_lock(self.db, DISPLAY_ID_LOCK_KEY)
        display_id = await self._next_display_id()

        conversation = UcConversation(
            carrier_id=self.carrier_id,
            inbox_id=self.inbox_id,
            contact_id=self.contact_id,
            display_id=display_id,
            status=status,
            identifier=identifier,
            additional_attributes=additional_attributes or {},
        )
        await conversation.save(self.db)
        logger.info(
            "conversation_created",
            conversation_id=conversation.id,
            display_id=display_id,
        )
        return conversation, True

    async def _find_existing(
        self, identifier: str | None, reuse_archived: bool = False
    ) -> UcConversation | None:
        # If identifier is provided (e.g. call_sid or group chat_id),
        # look up by that — intentionally not scoped to contact_id so
        # that group conversations are shared across all members.
        if identifier:
            result = await self.db.exec(
                select(UcConversation).where(
                    UcConversation.inbox_id == self.inbox_id,
                    UcConversation.identifier == identifier,
                )
            )
            return result.first()

        if self.lock_to_single:
            result = await self.db.exec(
                select(UcConversation).where(
                    UcConversation.inbox_id == self.inbox_id,
                    UcConversation.contact_id == self.contact_id,
                )
            )
            return result.first()

        # Reuse open/pending conversation for this contact+inbox
        statuses = [ConversationStatus.open, ConversationStatus.pending]
        query = select(UcConversation).where(
            UcConversation.inbox_id == self.inbox_id,
            UcConversation.contact_id == self.contact_id,
        )
        if reuse_archived:
            # Prefer a live thread, then the most recent archived one.
            statuses.append(ConversationStatus.archived)
            query = query.order_by(
                UcConversation.status == ConversationStatus.archived,
                UcConversation.id.desc(),
            )
        result = await self.db.exec(query.where(UcConversation.status.in_(statuses)))
        return result.first()

    async def _next_display_id(self) -> int:
        result = await self.db.exec(
            select(func.coalesce(func.max(UcConversation.display_id), 0))
        )
        return result.one() + 1
