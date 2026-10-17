"""``user_display_name`` — never "None" in text people read (Issue 3).

Production 2026-09 (carrier 63, candidate 9004): a recruiter with no last name
appeared on the timeline as "… cancelled by <name> None". ``users.last_name``
is nullable.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.utils.person_name import UNNAMED_USER, user_display_name


@pytest.mark.parametrize(
    ("first", "last", "email", "expected"),
    [
        ("Mira", "Lee", "m@x.com", "Mira Lee"),
        ("Mira", None, "m@x.com", "Mira"),
        ("Mira", "  ", "m@x.com", "Mira"),
        (" Mira ", " Lee ", None, "Mira Lee"),
        ("", None, "m@x.com", "m@x.com"),
        (" ", None, None, UNNAMED_USER),
    ],
)
def test_user_display_name(first, last, email, expected):
    user = SimpleNamespace(first_name=first, last_name=last, email=email)
    assert user_display_name(user) == expected


# The bare form only: ``{user.last_name or ''}`` already cannot print "None".
# Drivers and candidates are not covered: ``drivers.last_name`` is NOT NULL.
_USER_LAST_NAME = re.compile(
    r"\{(?:actor|user|current_user|creator|assignee|reviewer|sender|owner)"
    r"\.last_name\}"
)


def test_no_route_or_task_interpolates_a_users_last_name():
    src = Path(__file__).resolve().parents[2] / "src"
    offenders = [
        f"{path.relative_to(src)}:{lineno}"
        for path in src.rglob("*.py")
        # The helper's docstring quotes the bad pattern.
        if path.name != "person_name.py"
        for lineno, line in enumerate(path.read_text().splitlines(), start=1)
        if _USER_LAST_NAME.search(line)
    ]
    assert offenders == [], (
        "Build a user's name with src.utils.person_name.user_display_name(); an "
        f"f-string prints 'None' for a missing last name: {offenders}"
    )
