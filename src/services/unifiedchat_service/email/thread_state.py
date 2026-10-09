"""What the next email on a conversation threads under.

A reply typed into the composer carries no subject and no ``In-Reply-To`` of its
own. ``SendEmailService`` takes both from the conversation's
``additional_attributes``: ``last_subject``, and ``last_message_attributes``
(``message_id_header`` — the ``Message-ID`` of the latest message on the thread
— and that message's own ``in_reply_to``). Every inbound and outbound email
records them here, so the reply threads under whatever was said last.
"""

from __future__ import annotations

import re

from fleetmule_core.models.uc_conversation import UcConversation
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

_REPLY_PREFIX = re.compile(r"^\s*re\s*:", re.IGNORECASE)


def reply_subject(subject: str) -> str:
    """``subject`` as a reply's subject line: prefixed once with ``Re:``."""
    if _REPLY_PREFIX.match(subject):
        return subject
    return f"Re: {subject}"


async def remember_email_thread(
    db: AsyncSession,
    conversation_id: int,
    *,
    subject: str | None,
    message_id_header: str | None,
    in_reply_to: str | None = None,
) -> None:
    """Record ``subject`` and ``message_id_header`` as the thread's latest.

    A message whose ``Message-ID`` is unknown (Resend reports only its own id
    for a send) leaves the previous one standing: replying to the message
    before it still threads, replying to nothing does not. The row is read
    under a lock because the same JSON column carries keys other writers own.
    """
    result = await db.exec(
        select(UcConversation)
        .where(UcConversation.id == conversation_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    conversation = result.first()
    if conversation is None:
        return
    attrs = dict(conversation.additional_attributes or {})
    if subject:
        attrs["last_subject"] = subject
    if message_id_header:
        last: dict = {"message_id_header": message_id_header}
        if in_reply_to:
            last["in_reply_to"] = in_reply_to
        attrs["last_message_attributes"] = last
    conversation.additional_attributes = attrs
    await conversation.save(db)
