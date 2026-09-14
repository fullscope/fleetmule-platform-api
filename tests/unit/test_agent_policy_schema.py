"""How ``AgentPolicyRead`` reports what the trust loop lowered.

Two things need pinning and neither needs a database. The coercion — core keys
``autonomy_lowered`` by ``AgentCapability`` and the wire is JSON, so the schema
has to turn enum keys into strings like every other map beside it. And the
``getattr`` fallback that lets the endpoint serve an older pin, which is a
bargain worth taking *and* one that answers ``{}`` for ever if the field is
renamed rather than absent — so once the release has shipped, a test reads the
real attribute and fails loudly.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from tests.conftest import (
    AGENT_POLICY_IN_CORE,
    TRUST_LOOP_IN_CORE,
    requires_agent_policy_core,
    requires_trust_loop_core,
)

pytestmark = requires_agent_policy_core

DEMOTED_AT = datetime(2026, 9, 11, 14, 30, tzinfo=UTC)


def _resolved(**overrides):
    """A ``ResolvedAgentPolicy``-shaped object, built field by field.

    Deliberately a stand-in rather than the real dataclass: this asserts what
    the schema does with the shape, and building it here means the test runs
    at a pin whose core cannot produce the field at all.
    """
    from fleetmule_core.models.agent_policy import AgentAutonomyLevel

    base = {
        "carrier_id": 1,
        "enabled": False,
        "shadow_mode": True,
        "paused": False,
        "pause_reason": None,
        "paused_at": None,
        "paused_by_user_id": None,
        "autonomy": {},
        "effective_autonomy": {},
        "capped": {},
        "action_overrides": {},
        "quiet_hours": {},
        "daily_action_cap": 0,
        "daily_credit_cap": 0,
        "approval_ttl_days": 7,
        "demote_after_overrides": 3,
        "demote_window_days": 30,
        "is_default": True,
        "default_autonomy": AgentAutonomyLevel.act_with_approval,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


class TestAutonomyLowered:
    def test_enum_keys_become_strings_on_the_wire(self):
        """Core keys the map by ``AgentCapability``; JSON has no enum keys."""
        from fleetmule_core.models.agent_policy import AgentCapability

        from src.schemas.agent_policy import AgentPolicyRead

        read = AgentPolicyRead.from_resolved(
            _resolved(
                autonomy_lowered={
                    AgentCapability.task_management: {
                        "at": DEMOTED_AT.isoformat(),
                        "corrections": 3,
                    }
                }
            )
        )

        assert read.autonomy_lowered == {
            "task_management": {"at": DEMOTED_AT.isoformat(), "corrections": 3}
        }

    def test_it_serialises(self):
        """The whole point is that a surface can read it, so prove it survives
        the dump rather than only the constructor."""
        from fleetmule_core.models.agent_policy import AgentCapability

        from src.schemas.agent_policy import AgentPolicyRead

        read = AgentPolicyRead.from_resolved(
            _resolved(
                autonomy_lowered={
                    AgentCapability.task_management: {
                        "at": DEMOTED_AT.isoformat(),
                        "corrections": 3,
                    }
                }
            )
        )

        assert read.model_dump(mode="json")["autonomy_lowered"] == {
            "task_management": {"at": DEMOTED_AT.isoformat(), "corrections": 3}
        }

    def test_a_core_without_the_field_reads_as_nothing_lowered(self):
        """The pin-window fallback. A resolved policy with no such attribute
        must answer an empty map rather than raising, which is what lets the
        endpoint serve an older pin at all."""
        from src.schemas.agent_policy import AgentPolicyRead

        read = AgentPolicyRead.from_resolved(_resolved())

        assert read.autonomy_lowered == {}

    def test_an_empty_map_is_not_confused_with_an_absent_one(self):
        from src.schemas.agent_policy import AgentPolicyRead

        assert (
            AgentPolicyRead.from_resolved(
                _resolved(autonomy_lowered={})
            ).autonomy_lowered
            == {}
        )


@requires_trust_loop_core
class TestTheFieldIsReallyThere:
    """What the ``getattr`` cannot tell you.

    A fallback answers the same ``{}`` whether core predates the field or
    somebody renamed it, and only one of those is fine. Keyed on the release
    having shipped, so after it lands this asserts rather than skips.
    """

    def test_core_declares_the_attribute_the_schema_reads(self):
        from fleetmule_core.services.agent_policy.service import ResolvedAgentPolicy

        assert "autonomy_lowered" in ResolvedAgentPolicy.__dataclass_fields__, (
            "core no longer declares `autonomy_lowered`; the schema's getattr "
            "fallback is now silently serving {} for every carrier"
        )

    def test_the_real_resolved_policy_flows_through_the_schema(self):
        """Driven through core's own dataclass, not the stand-in above.

        The stand-in proves what the schema does with a shape; only the real
        type proves the shape is the one core hands over.
        """
        from fleetmule_core.models.agent_policy import AgentCapability
        from fleetmule_core.services.agent_policy.service import ResolvedAgentPolicy

        from src.schemas.agent_policy import AgentPolicyRead

        lowered = {
            AgentCapability.task_management: {
                "at": DEMOTED_AT.isoformat(),
                "corrections": 3,
            }
        }
        resolved = ResolvedAgentPolicy(
            carrier_id=1,
            enabled=False,
            shadow_mode=True,
            paused=False,
            pause_reason=None,
            autonomy={},
            effective_autonomy={},
            autonomy_demotions={},
            autonomy_lowered=lowered,
            capped={},
            action_overrides={},
            quiet_hours={},
            daily_action_cap=0,
            daily_credit_cap=0,
            approval_ttl_days=7,
            demote_after_overrides=3,
            demote_window_days=30,
            is_default=True,
        )

        read = AgentPolicyRead.from_resolved(resolved)

        assert read.autonomy_lowered == {
            "task_management": {"at": DEMOTED_AT.isoformat(), "corrections": 3}
        }


def test_the_markers_are_not_both_silently_off():
    """A skip reads exactly like a pass, and this file is mostly skips at an
    older pin. Assert the conditions are at least coherent: the trust loop
    cannot be present without the policy package that holds it."""
    if TRUST_LOOP_IN_CORE:
        assert AGENT_POLICY_IN_CORE
    if not AGENT_POLICY_IN_CORE:
        pytest.skip("fleetmule-core pin predates the agent autonomy policy")
