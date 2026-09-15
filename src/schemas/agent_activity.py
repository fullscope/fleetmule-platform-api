"""Response schemas for the Molly activity feed."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel


class AgentActivityEntity(BaseModel):
    """The record an item is about."""

    type: str
    id: int


class AgentActivityItem(BaseModel):
    """One thing Molly did or tried to do.

    ``state``: ``done``; ``waiting`` for a person to decide; ``in_progress``;
    ``failed``; ``shadow``, recorded as what she would have done while nothing
    was done; or ``stopped`` — turned down, lapsed or undone. ``status`` is the
    source record's own word for it, except that a proposal past its deadline
    reads ``expired`` before the lapse is recorded. ``can_undo``, ``can_decide``
    and ``can_give_feedback`` are the reader's for an agent action, and ``null``
    on any other kind, which the feed says nothing about.
    """

    kind: str
    id: int
    at: datetime
    state: str
    status: str
    summary: str
    entity: AgentActivityEntity | None
    #: The agent action to open, decide or undo. Set only for an agent action.
    action_id: int | None
    #: Whether this reader may undo it here, by the undo route's own rule.
    can_undo: bool | None
    #: Whether this reader may approve or reject it now.
    can_decide: bool | None
    #: Whether this reader may say whether Molly got it right.
    can_give_feedback: bool | None
    feedback: str | None


class AgentActivityHidden(StrEnum):
    """What the feed leaves out for a reader whose own routes would hide it."""

    #: Every task: the reader lacks ``tasks.view``.
    tasks = "tasks"
    #: The tasks they neither created nor are assigned to: no ``tasks.delete``.
    others_tasks = "others_tasks"
    #: Inbox triage: no ``autopilot.view``.
    inbox_triage = "inbox_triage"
    #: Automation runs: no ``automations.view``.
    automation_runs = "automation_runs"


class AgentActivityPage(BaseModel):
    """A page of the feed, newest first; ``has_more`` from a ``limit + 1`` probe.

    ``hidden`` names what this reader is not shown, so an empty page is not read
    as Molly having done nothing.
    """

    items: list[AgentActivityItem]
    limit: int
    offset: int
    has_more: bool
    hidden: list[AgentActivityHidden]


class AgentActivitySummary(BaseModel):
    """How many items the feed holds at or after ``since``, by state, and what
    this reader is not shown."""

    since: datetime
    hidden: list[AgentActivityHidden]
    done: int
    waiting: int
    in_progress: int
    failed: int
    shadow: int
    stopped: int
