from datetime import datetime

from fleetmule_core.models.uc_inbox_sender_rule import SenderRuleAction
from pydantic import BaseModel, ConfigDict, Field

# One paste, not one carrier's whole contact book: a larger list is split over
# several requests by the caller.
MAX_ENTRIES_PER_REQUEST = 1000
MAX_TEXT_LENGTH = 200_000


class SenderRuleRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    pattern: str
    action: SenderRuleAction
    created_at: datetime


class SenderRulesCreate(BaseModel):
    """Add many rules at once from pasted text.

    ``text`` holds addresses and/or domains separated by commas, semicolons,
    spaces or new lines (``a@b.com``, ``*@b.com``, ``@b.com`` and a bare
    ``b.com`` are all accepted). Every entry gets ``action``.
    """

    action: SenderRuleAction = SenderRuleAction.block
    text: str = Field(max_length=MAX_TEXT_LENGTH)


class SenderRuleRejected(BaseModel):
    value: str
    reason: str


class SenderRulesResult(BaseModel):
    """What a bulk add did, so the page can say so rather than guess."""

    rules: list[SenderRuleRead]
    added: int
    changed: int
    unchanged: int
    invalid: list[SenderRuleRejected]
