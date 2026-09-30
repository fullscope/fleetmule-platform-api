"""Web-chat file offers, across turns.

The same-turn path is covered in ``tests/unit/test_chat_streaming_response.py``
(the offer is built, noted, and resolved out of memory).  What is tested here is
the half that only exists because of a rule in the orchestrator prompt: a file
that arrives with no instruction is not a request to act, and the user is
expected to say what to do with it in a *later* message.  That later turn is a
different request — the bytes the first one held are gone, and on a multi-worker
deploy it may not even be the same process — so the reference has to resolve out
of storage or the flow the prompt describes cannot happen.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.chat import ChatConversation, ChatMessage
from fleetmule_core.models.user import User
from sqlalchemy.ext.asyncio import AsyncSession

from src.services.chat.attachments import (
    ChatFileOffer,
    build_attached_file_resolver,
    note_block,
)

pytestmark = pytest.mark.asyncio


async def _conversation_with_attachment(
    db: AsyncSession,
    user: User,
    attachment: dict,
) -> ChatConversation:
    conversation = ChatConversation(user_id=user.id, title="t")
    await conversation.save(db)
    message = ChatMessage(
        conversation_id=conversation.id,
        role="user",
        content="here's the new cab card",
        attachments=[attachment],
    )
    await message.save(db)
    return conversation


@asynccontextmanager
async def _pool_of(db: AsyncSession):
    yield db


class TestResolvingAFileFromAnEarlierTurn:
    async def test_reference_from_an_earlier_message_resolves(
        self, db: AsyncSession, test_user: User
    ):
        """'File that cab card I sent earlier' — a turn with no attachment."""
        conversation = await _conversation_with_attachment(
            db,
            test_user,
            {
                "filename": "cab card (2).png",
                "mediaType": "image/png",
                "reference": "web-abc123",
                "s3_key": "clients/1/chat-uploads/x/web-abc123/cab_card_2.png",
                "stored_filename": "cab_card_2.png",
                "stored_mime": "image/png",
            },
        )

        # This turn carries no files at all: the resolver is built empty, which
        # is exactly the case the storage lookup exists for.
        resolver = build_attached_file_resolver([], conversation_id=conversation.id)

        with (
            patch(
                "src.services.chat.attachments.AsyncSessionPool",
                return_value=_pool_of(db),
            ),
            patch("src.services.chat.attachments.get_s3_service") as s3,
        ):
            s3.return_value.download_object = AsyncMock(return_value=b"PNG-BYTES")
            resolved = await resolver("web-abc123")

        assert resolved is not None
        content, filename, mime = resolved
        assert content == b"PNG-BYTES"
        # The name the file was stored under, not the one the model typed back
        # and not the one the browser displays — so the document is filed under
        # the same name whichever tool sends it.
        assert filename == "cab_card_2.png"
        assert mime == "image/png"

    async def test_a_reference_from_another_conversation_does_not_resolve(
        self, db: AsyncSession, test_user: User
    ):
        """A reference is a capability, and conversation scope is its bound.

        Tool results carry text written by outsiders — an inbox tool returns
        whatever someone emailed the carrier — so a model can end up holding a
        reference nobody in this chat offered it.
        """
        await _conversation_with_attachment(
            db,
            test_user,
            {
                "filename": "payroll.pdf",
                "mediaType": "application/pdf",
                "reference": "web-someone-elses",
                "s3_key": "clients/1/chat-uploads/y/web-someone-elses/payroll.pdf",
            },
        )

        other = ChatConversation(user_id=test_user.id, title="other")
        await other.save(db)
        resolver = build_attached_file_resolver([], conversation_id=other.id)

        with (
            patch(
                "src.services.chat.attachments.AsyncSessionPool",
                return_value=_pool_of(db),
            ),
            patch("src.services.chat.attachments.get_s3_service") as s3,
        ):
            resolved = await resolver("web-someone-elses")

        assert resolved is None
        s3.return_value.download_object.assert_not_called()

    async def test_an_attachment_that_was_never_stored_resolves_to_nothing(
        self, db: AsyncSession, test_user: User
    ):
        """Storage can fail; the turn still runs, with the file usable only then.

        Reporting the upload as done here would create the document row with
        nothing behind it, which reads to the user as a completed upload.
        """
        conversation = await _conversation_with_attachment(
            db,
            test_user,
            {
                "filename": "scan.pdf",
                "mediaType": "application/pdf",
                "reference": "web-unstored",
                "s3_key": None,
            },
        )
        resolver = build_attached_file_resolver([], conversation_id=conversation.id)

        with (
            patch(
                "src.services.chat.attachments.AsyncSessionPool",
                return_value=_pool_of(db),
            ),
            patch("src.services.chat.attachments.get_s3_service") as s3,
        ):
            resolved = await resolver("web-unstored")

        assert resolved is None
        s3.return_value.download_object.assert_not_called()


class TestTheModelCopiesTheWholeNote:
    """File tools ask for the reference "copied exactly from the attachment
    note", and the model copies the note. Production sent the whole block to
    ``scan_candidate_cdl`` and it was refused as never offered (ENG-912)."""

    @staticmethod
    def _offer(reference: str = "web-abc123") -> ChatFileOffer:
        return ChatFileOffer(
            reference=reference,
            filename="cdl, front.jpg",
            mime="image/jpeg",
            s3_key=None,
            content=b"JPEG",
        )

    @classmethod
    def _spellings(cls, reference: str) -> list[str]:
        """What the model passed back, built from the note the model was shown."""
        note = note_block(cls._offer(reference))
        body = note[note.index("file_id=") : -1]
        return [note, body, f"file_id={reference}", f" {reference} ", reference]

    @pytest.mark.parametrize("index", range(5))
    async def test_each_spelling_resolves_the_offered_file(self, index: int):
        resolver = build_attached_file_resolver(
            [self._offer()], conversation_id=uuid.uuid4()
        )

        result = await resolver(self._spellings("web-abc123")[index])

        assert result == (b"JPEG", "cdl, front.jpg", "image/jpeg")

    @pytest.mark.parametrize("index", range(5))
    async def test_a_note_naming_a_file_never_offered_is_still_refused(
        self, index: int
    ):
        """Unwrapping must not widen what resolves: the id inside is checked."""
        resolver = build_attached_file_resolver(
            [self._offer()], conversation_id=uuid.uuid4()
        )
        lookup = AsyncMock(return_value=None)

        with patch("src.services.chat.attachments._lookup_earlier_turn", lookup):
            result = await resolver(self._spellings("web-someone-elses")[index])

        assert result is None
        assert lookup.await_args.args[0] == "web-someone-elses"
