"""Unit tests for the shared worker-side agent bootstrapping.

``build_enforce_model`` reaches into a private fleetmule_agents factory, so
these run it for real rather than mocking it: a signature change upstream
would otherwise surface as a silent ``None`` (the caller then falls back to
the cached factory model, which is the closed-event-loop hazard the helper
exists to avoid).
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fleetmule_agents.core.config import AgentsConfig, configure

from src.workers.agent_support import (
    WorkerAgentsUnavailable,
    build_enforce_model,
    build_unattended_run_model,
    ensure_worker_agents_configured,
)

_WORKING_SPEC = "google-gla:gemini-2.5-flash"
# The smart leg, deliberately a different model from the chain's, so a test
# can tell the two legs apart by name.
_SMART_SPEC = "google-gla:gemini-2.5-pro"


def _configure(enforce_models: list[str]) -> None:
    configure(
        AgentsConfig(
            orchestrator_models=[_WORKING_SPEC],
            domain_models=[_WORKING_SPEC],
            vision_models=[_WORKING_SPEC],
            audio_models=[_WORKING_SPEC],
            enforce_models=enforce_models,
            google_api_key="fake-google-key",
        )
    )


@pytest.fixture(autouse=True)
def _restore_agents_config():
    """``configure()`` writes a process-wide singleton, and these tests
    deliberately install broken model specs — hand back a working config so
    test ordering cannot carry one into an unrelated module."""
    yield
    _configure([_WORKING_SPEC])


class TestBuildEnforceModel:
    def test_builds_a_real_model_from_the_first_usable_spec(self):
        _configure(["google-gla:gemini-2.5-flash"])
        model = build_enforce_model()
        assert model is not None, (
            "returned None — the validator would fall back to the cached "
            "factory model, which may be bound to a closed event loop"
        )
        assert getattr(model, "model_name", None) == "gemini-2.5-flash"

    def test_skips_unusable_specs_and_takes_the_next(self):
        _configure(["nonsense:not-a-provider", "google-gla:gemini-2.5-flash"])
        model = build_enforce_model()
        assert getattr(model, "model_name", None) == "gemini-2.5-flash"

    def test_returns_none_when_nothing_builds(self):
        _configure(["nonsense:not-a-provider"])
        assert build_enforce_model() is None


class TestEnsureWorkerAgentsConfigured:
    def test_noop_when_already_configured(self):
        with (
            patch("src.agents_setup.is_agents_configured", return_value=True),
            patch("src.agents_setup.configure_agents") as configure_agents,
        ):
            ensure_worker_agents_configured()
        configure_agents.assert_not_called()

    def test_configures_on_first_use(self):
        with (
            patch("src.agents_setup.is_agents_configured", return_value=False),
            patch("src.agents_setup.configure_agents", return_value=True) as setup,
        ):
            ensure_worker_agents_configured()
        setup.assert_called_once()

    def test_raises_with_the_settings_to_check(self):
        with (
            patch("src.agents_setup.is_agents_configured", return_value=False),
            patch("src.agents_setup.configure_agents", return_value=False),
            pytest.raises(WorkerAgentsUnavailable, match="APP_CHAT_ENABLED"),
        ):
            ensure_worker_agents_configured()


class TestBuildUnattendedRunModel:
    def test_builds_a_fallback_chain_for_real(self):
        """Every headless run's model comes from here, and the tests of both
        runners patch it out — so this is the only place the real call is
        exercised against fleetmule_core's chain builder."""
        _configure([_WORKING_SPEC])
        model = build_unattended_run_model(_WORKING_SPEC)
        assert model is not None
        # Either a FallbackModel (smart leg + chain) or the bare chain when
        # the smart leg could not be built — both are usable models.
        assert hasattr(model, "request")

    def test_degrades_to_the_chain_when_the_smart_spec_is_unusable(self):
        _configure([_WORKING_SPEC])
        assert build_unattended_run_model("nonsense:not-a-provider") is not None

    def test_the_smart_leg_sits_in_an_empty_aware_chain(self):
        """A leg can fail by *returning*, and the outer chain must see that.

        The smart leg's refusal comes back as an empty response carrying
        ``finish_reason="content_filter"``; a plain ``FallbackModel`` takes
        that for a success and hands it to the agent graph to die on, with the
        shared chain behind it never asked (ENG-793).  Which legs get passed
        over is ``EmptyAwareFallbackModel``'s rule and is tested in
        ``fleetmule-core``; what this pins is that unattended runs are built
        on that class rather than a plain chain, which is the half that lives
        here.  Asserting the *behaviour* here would fail until the
        fleetmule-core pin carrying the refusal rule lands — a fact about the
        pin, not about this code.
        """
        from fleetmule_core.services.chat.empty_aware_fallback import (
            EmptyAwareFallbackModel,
        )

        _configure([_WORKING_SPEC])
        # A spec distinct from the one the chain is built from, so the order
        # is visible: built from ``_WORKING_SPEC`` both legs carry the same
        # model name and the assertion below passes either way round.
        model = build_unattended_run_model(_SMART_SPEC)

        assert isinstance(model, EmptyAwareFallbackModel)
        assert len(model.models) == 2
        assert model.models[0].model_name == "gemini-2.5-pro"
        assert isinstance(model.models[1], EmptyAwareFallbackModel), (
            "the shared chain must be the last leg, which is the one "
            "EmptyAwareFallbackModel never skips"
        )
