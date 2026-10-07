"""Invitations to a carrier and the link's page (ENG-1024).

``CarrierInviteRead`` is the answer to inviting anyone, whatever the address
turns out to be: it names nobody, so inviting cannot be used to learn which
addresses have an account.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CarrierInviteRead(BaseModel):
    """An open invitation, as the inviting carrier sees it.

    ``status`` is ``expired`` once the link has stopped working; the invite
    stays listed so it can be resent or withdrawn.
    """

    id: int
    email: str
    role: str
    status: Literal["pending", "expired"]
    expires_at: datetime
    created_at: datetime | None = None


class InvitePreviewRead(BaseModel):
    """What the link's page shows before anything is accepted.

    ``account_exists`` decides whether the page asks the visitor to sign in or
    to choose a password.
    """

    carrier_name: str
    role: str
    email: str
    account_exists: bool
    expires_at: datetime


class InviteAcceptNew(BaseModel):
    """Body for accepting as an address with no account: who they are and the
    password they chose. The address is the invite's, never the caller's."""

    model_config = ConfigDict(extra="forbid")

    first_name: str = Field(min_length=1, max_length=100)
    last_name: str | None = Field(default=None, max_length=100)
    # Strength is ``security.validate_password_strength``'s; this only bounds
    # what reaches the hasher.
    password: str = Field(min_length=1, max_length=128)


class InviteAcceptedRead(BaseModel):
    """The carrier just joined, so the page can open it."""

    carrier_id: int
    carrier_name: str
    role: str
