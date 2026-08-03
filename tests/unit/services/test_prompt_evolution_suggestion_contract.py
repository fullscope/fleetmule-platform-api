"""Contract test across the repo boundary: fm-agents writes, fm-api reads.

``propose_global_instruction`` (fleetmule-agents) records an audit row;
``load_suggestions`` (here) is its only reader. The two sides share nothing
but an action string and a metadata key — no schema, no type — so a rename
on the writing side would leave this lane reading zero rows forever, with
no error on either side.

So rather than hand-building AuditLog rows, these tests run the real tool
against a real session and read the result back with the real loader. If
either half drifts, this fails at the version-pin bump, which is the last
moment anyone can act on it.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

pytest.importorskip("fleetmule_agents.tools.prompt_feedback")

from fleetmule_agents.core.deps import PlatformDeps  # noqa: E402
from fleetmule_agents.tools.prompt_feedback import (  # noqa: E402
    PROMPT_SUGGESTION_ACTION,
    propose_global_instruction,
)
from fleetmule_core.models.user import User  # noqa: E402

from src.services.prompt_evolution.signals import (  # noqa: E402
    SUGGESTION_ACTION,
    SignalReport,
    load_suggestions,
    select_nominees,
)

CUTOFF = datetime.now(UTC) - timedelta(days=7)


async def suggest(
    db, user, instruction: str, trigger: str = "User corrected me twice."
) -> str:
    """Record a suggestion through the real tool, as Molly would."""
    ctx = SimpleNamespace(
        deps=PlatformDeps(db=db, user=user, client_id=None, surface="telegram")
    )
    return await propose_global_instruction(ctx, instruction, trigger)


async def make_user(db, email: str) -> User:
    user = User(
        email=email,
        first_name="Test",
        last_name="User",
        hashed_password="x",
        is_active=True,
    )
    db.add(user)
    await db.flush()
    return user


def nominees_for(clusters):
    report = SignalReport(window_days=7.0, requested_window_days=7)
    report.suggestions = clusters
    return select_nominees(report)


class TestSuggestionContract:
    async def test_the_action_string_is_the_same_on_both_sides(self):
        """The only join between writer and reader.

        Asserted against the writer's exported constant rather than a
        literal, so a rename there fails here instead of silently emptying
        the lane.
        """
        assert SUGGESTION_ACTION == PROMPT_SUGGESTION_ACTION

    async def test_a_recorded_suggestion_is_read_back_as_a_cluster(self, db):
        user = await make_user(db, "driver-ops@example.com")
        reply = await suggest(db, user, "Prefer get_permit_document for lookups.")
        assert reply.startswith("Suggestion recorded")

        clusters = await load_suggestions(db, cutoff=CUTOFF)

        assert len(clusters) == 1
        assert clusters[0].representative == "Prefer get_permit_document for lookups."
        assert clusters[0].count == 1
        assert clusters[0].users == {user.id}

    async def test_two_users_asking_for_the_same_rule_clear_the_threshold(self, db):
        first = await make_user(db, "first@example.com")
        second = await make_user(db, "second@example.com")
        for user in (first, second):
            await suggest(db, user, "Always confirm the carrier before writing.")

        clusters = await load_suggestions(db, cutoff=CUTOFF)

        assert len(clusters) == 1
        assert clusters[0].users == {first.id, second.id}
        assert nominees_for(clusters).suggestions == clusters

    async def test_one_user_asking_repeatedly_never_clears_the_threshold(self, db):
        """Volume from a single user is a support ticket, not evidence."""
        user = await make_user(db, "insistent@example.com")
        for _ in range(5):
            await suggest(db, user, "Always confirm the carrier before writing.")

        clusters = await load_suggestions(db, cutoff=CUTOFF)

        assert clusters[0].count == 5
        assert clusters[0].users == {user.id}
        assert nominees_for(clusters).suggestions == []

    async def test_pii_never_survives_into_the_reflector_input(self, db):
        user = await make_user(db, "pii@example.com")
        await suggest(db, user, "Email bob@acme.com or call 555-123-9876 first.")

        clusters = await load_suggestions(db, cutoff=CUTOFF)

        assert "bob@acme.com" not in clusters[0].representative
        assert "[email]" in clusters[0].representative

    async def test_suggestions_older_than_the_window_are_not_read(self, db):
        user = await make_user(db, "stale@example.com")
        await suggest(db, user, "A rule from before the window.")

        future_cutoff = datetime.now(UTC) + timedelta(days=1)
        assert await load_suggestions(db, cutoff=future_cutoff) == []

    async def test_an_empty_instruction_is_rejected_before_it_is_recorded(self, db):
        user = await make_user(db, "empty@example.com")
        reply = await suggest(db, user, "   ")

        assert reply.startswith("[ERROR:VALIDATION]")
        assert await load_suggestions(db, cutoff=CUTOFF) == []
