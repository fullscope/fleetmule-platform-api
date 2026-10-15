"""How a user is named in text other people read.

``users.last_name`` is nullable, so ``f"{user.first_name} {user.last_name}"``
prints "Mira None" for anyone without one — and that string lands on the
candidate timeline every recruiter reads. Build the name here instead;
``tests/unit/test_person_name.py`` also fails on any new f-string that
interpolates a user's ``last_name`` directly.

Do not replace this with an import of fleetmule-core's
``utils.person_name.user_display_name``. This repo consumes that package by
pinned release, and a module-level import of a symbol the pin does not carry
yet stops the app from importing at all.
"""

from __future__ import annotations

from typing import Any

__all__ = ["UNNAMED_USER", "user_display_name"]

# Said in place of a name when an account has neither a name nor an email.
UNNAMED_USER = "a team member"


def user_display_name(user: Any) -> str:
    """A user's name for activity text: "First Last", else their email.

    Never empty and never "None", so it can follow "by" in a sentence.
    """
    name = " ".join(
        part.strip()
        for part in (
            getattr(user, "first_name", None),
            getattr(user, "last_name", None),
        )
        if part and part.strip()
    )
    if name:
        return name
    email = (getattr(user, "email", None) or "").strip()
    return email or UNNAMED_USER
