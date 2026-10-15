"""The API's ``read_all_messages`` default must equal ``fleetmule-core``'s.

This is the test the bug did not have. ``admin_service.resolve_group`` in
``fleetmule-core`` is what decides whether Molly reads an unaddressed group
message; ``TelegramBotSettings`` is what the settings page renders. They held
separate copies of the default, the copies disagreed, and the result was a
carrier whose groups Molly answered over a settings page showing the switch off
(ENG-870).

Both halves are pinned, because each catches a different way back to the bug.
Once the schema sources core's constant the equality is true by construction,
so what it still catches is somebody restating the default as a literal here —
which is exactly how it drifted. The value itself needs its own assertion: with
only the equality, flipping core's constant passes.
"""

import pytest

from src.schemas.client import TelegramBotSettings

# The API reads this constant with a ``ModuleNotFoundError`` fallback so it can
# start during the window between core's release and this repo's pin bump. A
# test importing it through ``src.schemas.client`` would compare the fallback
# against itself and pass over exactly the drift this file exists to catch, so
# it is imported from core here — and skipped, by name, while the window lasts.
core_telegram_bot_settings = pytest.importorskip(
    "fleetmule_core.services.telegram_bot_settings",
    reason=(
        "fleetmule-core pin predates telegram_bot_settings; this unskips with "
        "the pin bump, which is when the shim in src/schemas/client.py goes"
    ),
)


class TestReadAllMessagesDefault:
    def test_api_default_matches_core(self):
        """One answer to 'what does a carrier that never touched this get?'."""
        assert (
            TelegramBotSettings().read_all_messages
            is core_telegram_bot_settings.DEFAULT_READ_ALL_MESSAGES
        )

    def test_the_shared_default_is_on(self):
        """Pins the value, not just the agreement.

        Off is what the API used to say, and it is the state in which Molly
        reads every group message while the page shows the switch off.
        """
        assert core_telegram_bot_settings.DEFAULT_READ_ALL_MESSAGES is True

    def test_api_default_matches_core_resolver_on_an_empty_carrier(self):
        """The schema default and the resolver agree on an untouched carrier.

        The constant is the easy half: what the bot actually applies comes out
        of the resolver, over the real shape of ``carrier.settings``.
        """
        resolved = core_telegram_bot_settings.resolve_telegram_bot_settings({})
        assert TelegramBotSettings().read_all_messages is resolved["read_all_messages"]


class TestResolveTelegramBotShim:
    """``_resolve_telegram_bot_settings`` must reach core's resolver, not stay on its shim.

    The shim exists for the window between core's release and this repo's pin
    bump, and a shim nobody tests is permanent: once core is renamed the call
    falls back for ever, with no error and nothing red. What is asserted here is
    the one thing only the resolver does — coercing a value of the wrong type —
    so the shim branch cannot satisfy it.
    """

    def test_resolver_coerces_a_non_boolean(self):
        from src.api.v1.endpoints.carriers import _resolve_telegram_bot_settings

        resolved = _resolve_telegram_bot_settings(
            {"telegram_bot": {"read_all_messages": "no"}}
        )
        assert resolved["read_all_messages"] is True

    def test_absent_block_resolves_to_the_default(self):
        from src.api.v1.endpoints.carriers import _resolve_telegram_bot_settings

        assert _resolve_telegram_bot_settings({})["read_all_messages"] is True

    def test_explicit_false_is_not_defaulted_away(self):
        from src.api.v1.endpoints.carriers import _resolve_telegram_bot_settings

        resolved = _resolve_telegram_bot_settings(
            {"telegram_bot": {"read_all_messages": False}}
        )
        assert resolved["read_all_messages"] is False


class TestEngagementLevel:
    """``engagement_level`` reads alike on either side of the core bump (ENG-1160).

    At the current pin core's resolver drops the key and the shim derives it;
    after the bump core returns it. Both are asserted through the endpoint
    helper, so these hold through the window and after it.
    """

    @pytest.mark.parametrize(
        ("block", "level"),
        [
            (None, 5),
            ({}, 5),
            ({"read_all_messages": True}, 5),
            ({"read_all_messages": False}, 0),
            ({"engagement_level": 3}, 3),
            ({"engagement_level": 0, "read_all_messages": True}, 0),
            ({"engagement_level": 9, "read_all_messages": False}, 0),
            ({"engagement_level": True}, 5),
        ],
    )
    def test_resolved_level(self, block, level):
        from src.api.v1.endpoints.carriers import _resolve_telegram_bot_settings

        raw = {} if block is None else {"telegram_bot": block}
        resolved = _resolve_telegram_bot_settings(raw)
        assert resolved["engagement_level"] == level
        assert resolved["read_all_messages"] is (level > 0)

    def test_api_default_matches_core(self):
        core_level = getattr(core_telegram_bot_settings, "DEFAULT_ENGAGEMENT_LEVEL", 5)
        assert TelegramBotSettings().engagement_level == core_level == 5
