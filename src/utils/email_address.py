"""The one spelling of a user's email address, for this repo.

Each route that wrote ``users.email`` or looked a user up by it kept its own
spelling — login took the bytes as typed, forgot-password lowercased only the
domain, invites took them raw — so ``John@Carrier.com`` and ``john@carrier.com``
were two accounts, and an address stored with a capital letter could not be
reached by Google sign-in or forgot-password (ENG-1023).

fleetmule-core owns the rule (``fleetmule_core.utils.email_address``) and stores
every address normalised from the release that carries it. This copy exists
because the pinned core predates it: the invite and admin-create schemas
normalise what they write, and every lookup goes through
``db.crud.user.find_user_by_email``.
``tests/unit/test_email_address.py`` holds the two copies equal once core has
one; delete this module and use core's with the pin bump past that release.
"""

from __future__ import annotations


def normalize_email(value: str) -> str:
    """Trim surrounding whitespace and lowercase the whole address."""
    return value.strip().lower()


def normalize_email_field(value: object) -> object:
    """Pydantic ``mode="before"`` validator body: normalise strings only, and
    leave anything else for the field's own type check to refuse."""
    return normalize_email(value) if isinstance(value, str) else value
