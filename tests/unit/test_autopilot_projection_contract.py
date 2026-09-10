"""The agent projection's field names against the schemas that produce them.

fleetmule-agents lists, per response model, the fields its autopilot tools pass
through to the model. Those names are plain strings in another repo and nothing
resolves them: misspell one, or rename the field here, and it is silently absent
from every model turn while this repo's tests and the UI stay green.

Both directions are checked, and the second is the one that keeps working
afterwards. A field added to one of these schemas is *not* automatically
something the model should see — extra ids, bookkeeping, unbounded blobs — so a
new name has to be either projected or written into ``_DELIBERATELY_DROPPED``
below. Without that half, "the projection is a ratchet" is a claim nothing
enforces.

This is the only place both halves are importable at once: the packaged agent
tool manifest carries request parameter schemas and no response definitions, so
fleetmule-agents cannot ask the question about itself.

Skips while the pin predates the projection — it lands in fleetmule-agents
first, and this starts asserting the moment the pin moves.

The skip is keyed on the projection having shipped — an autopilot operation in
``PROJECTIONS`` — and not on the tuple names the tests go on to read. Keyed on a
name, a tuple renamed on the agents side reads as "not released yet" and passes
by skipping for good; keyed on the behaviour, the same rename fails and names
the tuple. What the skip still cannot see is the projection removed outright,
which is for fleetmule-agents' own coverage test, shipping with the projection,
to catch: it sweeps the manifest for autopilot reads that have none.
"""

from __future__ import annotations

import pytest

from src.schemas.autopilot import (
    ActionEventRead,
    AutopilotConfigRead,
    MessageClassificationRead,
    PatternRuleRead,
    StarterTemplateRead,
)

shaping = pytest.importorskip(
    "fleetmule_agents.rest.shaping",
    reason="fleetmule-agents is not installed",
)

#: The operations whose projection this file checks. Any one of them projected
#: means the release carrying the tuples is installed.
_AUTOPILOT_READS = (
    "get_autopilot_config",
    "list_autopilot_events",
    "list_autopilot_rules",
    "list_autopilot_starter_templates",
    "list_autopilot_suggestions",
    "list_message_classifications",
)

pytestmark = pytest.mark.skipif(
    not any(op in getattr(shaping, "PROJECTIONS", {}) for op in _AUTOPILOT_READS),
    reason="fleetmule-agents at this pin projects no autopilot operation yet",
)

#: Fields on each schema the projection leaves out on purpose, and why. An
#: entry here is a decision; a name in neither list is what this test exists to
#: surface.
_DELIBERATELY_DROPPED: dict[str, dict[str, str]] = {
    "MessageClassificationRead": {
        "carrier_id": "the route is carrier-scoped; the caller supplied it",
        "model_version": "bookkeeping the model cannot act on",
    },
    "PatternRuleRead": {
        "carrier_id": "the route is carrier-scoped; the caller supplied it",
        "prompt_text": "settings-page copy; status and status_reason carry the fact",
        "automation_rule_id": "names a row no agent-tagged route can read",
    },
    "ActionEventRead": {
        "carrier_id": "the route is carrier-scoped; the caller supplied it",
        "result": "the executor's payload, unbounded and per-action-type",
        "undoable": "draws the log's Undo button; no agent-tagged route can undo",
    },
    "AutopilotConfigRead": {
        "carrier_id": "the route is carrier-scoped; the caller supplied it",
        "escalation_roles": "a role map that grows with the org chart",
    },
    "StarterTemplateRead": {},
}

_PAIRS = [
    ("_MESSAGE_CLASSIFICATION_FIELDS", MessageClassificationRead),
    ("_AUTOPILOT_RULE_FIELDS", PatternRuleRead),
    ("_AUTOPILOT_EVENT_FIELDS", ActionEventRead),
    ("_AUTOPILOT_CONFIG_FIELDS", AutopilotConfigRead),
    ("_AUTOPILOT_TEMPLATE_FIELDS", StarterTemplateRead),
]


def _projected(tuple_name: str) -> tuple[str, ...]:
    """The tuple, failing by name when the projection shipped without it."""
    projected = getattr(shaping, tuple_name, None)
    assert projected is not None, (
        f"fleetmule-agents projects autopilot operations but has no {tuple_name}"
        " — renamed? Point _PAIRS at the new name."
    )
    return projected


@pytest.mark.parametrize(("tuple_name", "schema"), _PAIRS)
def test_every_projected_name_is_a_real_field(tuple_name, schema):
    projected = _projected(tuple_name)
    assert projected, f"{tuple_name} is empty — this would pass vacuously"

    unknown = [name for name in projected if name not in schema.model_fields]
    assert not unknown, (
        f"{tuple_name} names fields {schema.__name__} does not have: {unknown}. "
        "The model would silently never see them."
    )


@pytest.mark.parametrize(("tuple_name", "schema"), _PAIRS)
def test_every_field_is_projected_or_written_off(tuple_name, schema):
    projected = set(_projected(tuple_name))
    excused = _DELIBERATELY_DROPPED[schema.__name__]

    unaccounted = sorted(set(schema.model_fields) - projected - set(excused))
    assert not unaccounted, (
        f"{schema.__name__} has fields that are neither projected nor written "
        f"off: {unaccounted}. Add each to {tuple_name} or to "
        "_DELIBERATELY_DROPPED with the reason."
    )

    # A field that is both projected and excused means the reason below has
    # outlived the decision it recorded, and nothing above would have said so:
    # the set difference is empty either way.
    both = sorted(projected & set(excused))
    assert not both, (
        f"{schema.__name__} projects fields _DELIBERATELY_DROPPED still "
        f"explains away: {both}. Drop the stale reason."
    )


def test_the_dropped_list_does_not_name_fields_that_are_gone():
    """A reason for a field nobody has any more is a reason nobody re-reads."""
    stale = {
        schema.__name__: sorted(
            name
            for name in _DELIBERATELY_DROPPED[schema.__name__]
            if name not in schema.model_fields
        )
        for _tuple_name, schema in _PAIRS
    }
    assert not any(stale.values()), f"excused fields that no longer exist: {stale}"
