"""Matching a domain event to the triggers that asked for it.

The relay drains ``domain_events``; this is what it hands each one to. For one
event it finds the carrier's active ``event_agent`` subscriptions, decides which
of them this event is actually for, and creates a run — returning the Celery
tasks the relay should enqueue once its transaction commits.

Five gates, in this order, and the order is the point:

1. **Match** — event type, entity type, source, and the payload conditions.
   Cheap, and most events match nothing.
2. **The carrier's gate** — ``assistant.event_agents_enabled`` for the triggers
   whose output a person sees. Checked here rather than in each handler so
   there is one answer, and skipped for readiness recomputation, which writes
   derived state that has to keep up whether or not anybody is being told.
3. **Molly paused** — a trigger that wakes the orchestrator creates no run
   while the carrier's autonomy policy holds her paused. Asked here and not only
   by the runner, because a run the runner then refused would already count
   against the daily cap below. The deterministic handlers are not her
   autonomous work and keep going.
4. **Daily cap** — **LLM triggers only** (P4R-12): a deterministic handler is
   idempotent by its own task key, and that key, not a counter, is its bound.
   Counted in *run rows created today* that were not themselves skipped, which
   is deliberate and not the same as attempts. A redelivery is the same
   occurrence arriving twice and must not spend a carrier's budget twice, and a
   near-duplicate the cooldown swallows (or an event the cap itself closed) was
   never work either. An event over the cap is **not dropped silently**: it
   gets a closed run row, ``Skipped: daily cap (N/day) reached``, which shows
   on the automations page and can be counted and replayed.
5. **Cooldown** — a Redis ``SET NX`` per ``(trigger, entity)``, applied to
   ``mode="llm"`` triggers, and to a deterministic one only if its row sets
   ``cooldown_seconds`` itself (the shipped ones set ``0``: dropping the second
   blocked step of a candidate was dropping real work). The unit is the
   *entity* by default, not the event: five documents expiring on one driver
   on one morning is one thing to tell somebody about. ``cooldown_scope``
   ``entity+payload_key:<name>`` adds one payload value to the key. An event
   the window swallows is closed with ``coalesced_into_run_id`` pointing at the
   run that holds the window, so the run that reads them can find every event
   it stands for.

Then the run row, whose unique index is the real idempotency — the relay is
at-least-once, so the same event arrives again after any redelivery and the
insert is what refuses it. Everything above is an optimisation on top of that.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import structlog
from fleetmule_core.models.domain_event import DomainEvent
from fleetmule_core.models.scheduled_task import (
    RunStatus,
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskStatus,
    ScheduledTaskType,
    TriggeredBy,
)
from fleetmule_core.schemas.event_trigger import EventTriggerConfig
from fleetmule_core.services.agent_trigger_catalog import GATED_KEYS
from fleetmule_core.services.assistant_settings import is_event_agents_enabled
from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col, func, or_, select

from src.api.agent_action import paused_policy

logger = structlog.get_logger()

#: Redis key for one trigger's quiet period over one entity.
COOLDOWN_KEY = "event_agent:{task_id}:{entity_type}:{entity_id}"

#: Prefix of the ``error_message`` on a run that was closed without executing.
#: Such a run is not work and does not count against the daily cap.
SKIPPED_PREFIX = "Skipped:"


@dataclass(frozen=True)
class Dispatch:
    """A run that was created, and the Celery task that should execute it."""

    task_id: int
    run_id: int
    event_id: int
    #: ``deterministic`` runs a named handler on the default queue;
    #: ``llm`` wakes the orchestrator on the agent queue after a coalescing
    #: delay.
    mode: str
    handler: str | None
    countdown: int
    #: The Redis cooldown key this run acquired, if any. Carried so the relay
    #: can release it when the event's savepoint rolls the run back.
    cooldown_key: str | None = None


#: Compare-and-delete: remove the key only while it still holds *ARGV[1]*.
#: One round trip, atomic on the server, so a holder that changed between our
#: read and our delete is never removed.
_CAS_DELETE_LUA = (
    "if redis.call('get',KEYS[1])==ARGV[1] then "
    "return redis.call('del',KEYS[1]) else return 0 end"
)


async def _delete_if_holder(redis: Any, key: str, holder: int | str) -> bool:
    """Delete *key* only if its value is still *holder*. Atomic where it can be.

    Uses the Lua script above. Only when the client has no ``eval`` at all (a
    minimal stand-in) does it fall back to GET-then-DEL, which has a race
    window; real Redis clients always take the atomic path. Connection errors
    propagate to the caller, which treats the release as best effort.
    """
    try:
        deleted = await redis.eval(_CAS_DELETE_LUA, 1, key, str(holder))
    except (AttributeError, NotImplementedError):
        raw = await redis.get(key)
        if isinstance(raw, bytes):
            raw = raw.decode()
        if raw is not None and str(raw) == str(holder):
            await redis.delete(key)
            return True
        return False
    return deleted == 1


async def release_cooldowns(
    redis: Any | None, dispatches: list[Dispatch] | list[tuple[str, int]]
) -> None:
    """Release the cooldown keys held by runs that were rolled back.

    A key is deleted only while its value is still the id of *our* run, so a
    later run that legitimately took the window is never released. Best effort.
    """
    if redis is None:
        return
    for item in dispatches:
        key, run_id = (
            (item.cooldown_key, item.run_id) if isinstance(item, Dispatch) else item
        )
        if not key:
            continue
        try:
            await _delete_if_holder(redis, key, run_id)
        except Exception:
            logger.warning("event_trigger_cooldown_release_failed", key=key)


async def _run_exists(db: AsyncSession, run_id: int) -> bool:
    return (
        await db.exec(
            select(ScheduledTaskRun.id).where(col(ScheduledTaskRun.id) == run_id)
        )
    ).first() is not None


async def _capped_today(db: AsyncSession, task_id: int, now: datetime) -> int:
    midnight = now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    return (
        await db.exec(
            select(func.count())
            .select_from(ScheduledTaskRun)
            .where(
                col(ScheduledTaskRun.scheduled_task_id) == task_id,
                col(ScheduledTaskRun.created_at) >= midnight,
                col(ScheduledTaskRun.error_message).startswith(
                    f"{SKIPPED_PREFIX} daily cap"
                ),
            )
        )
    ).one()


async def _dispatched_today(db: AsyncSession, task_id: int, now: datetime) -> int:
    """Runs this trigger has taken on since midnight UTC.

    Counts run rows rather than a Redis counter: the rows are the thing that
    actually happened, and a counter that drifts from them is worse than no cap
    at all — it either throttles a carrier who used nothing or lets one run
    unbounded.

    A redelivered event that the run's unique index refuses therefore does not
    move this, which is the point: it is the same occurrence, and charging a
    carrier twice for the relay's at-least-once delivery would make the cap a
    function of how often the broker hiccuped.
    """
    midnight = now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    return (
        await db.exec(
            select(func.count())
            .select_from(ScheduledTaskRun)
            .where(
                col(ScheduledTaskRun.scheduled_task_id) == task_id,
                col(ScheduledTaskRun.created_at) >= midnight,
                or_(
                    col(ScheduledTaskRun.error_message).is_(None),
                    ~col(ScheduledTaskRun.error_message).startswith(SKIPPED_PREFIX),
                ),
            )
        )
    ).one()


async def _molly_paused(db: AsyncSession, carrier_id: int) -> bool:
    """Whether the carrier's autonomy policy holds Molly paused right now.

    A check that fails answers ``False``, so the run is created. This gate only
    saves the daily cap from runs that would be refused: the runner asks again
    before it starts anything and closes the run if she is paused. Failing
    closed here would instead drop this event for the trigger for good. The
    savepoint keeps a failed statement from aborting the relay's transaction,
    which carries the rest of the batch.
    """
    try:
        async with db.begin_nested():
            return await paused_policy(db, carrier_id) is not None
    except Exception:
        logger.warning(
            "event_trigger_pause_check_failed", carrier_id=carrier_id, exc_info=True
        )
        return False


async def dispatch_event(
    db: AsyncSession,
    event: DomainEvent,
    *,
    redis: Any | None,
    carrier_settings: dict | None,
    now: datetime | None = None,
) -> list[Dispatch]:
    """Create runs for every trigger *event* wakes. Flushes; does not commit.

    *redis* may be ``None``, and then the cooldown is skipped rather than the
    dispatch refused: the run's unique index still makes a redelivery a no-op,
    so losing Redis costs coalescing and not correctness. Failing closed would
    make a cache outage look like the platform quietly stopping.
    """
    acquired: list[tuple[str, int]] = []
    try:
        return await _dispatch_event(
            db,
            event,
            redis=redis,
            carrier_settings=carrier_settings,
            now=now,
            acquired=acquired,
        )
    except BaseException:
        # The caller's savepoint rolls this event's run rows back; the cooldown
        # keys taken for them would otherwise outlive the runs and swallow the
        # retry into a run that no longer exists.
        await release_cooldowns(redis, acquired)
        raise


async def _dispatch_event(
    db: AsyncSession,
    event: DomainEvent,
    *,
    redis: Any | None,
    carrier_settings: dict | None,
    now: datetime | None,
    acquired: list[tuple[str, int]],
) -> list[Dispatch]:
    at = now or datetime.now(UTC)

    triggers = (
        await db.exec(
            select(ScheduledTask).where(
                col(ScheduledTask.client_id) == event.client_id,
                col(ScheduledTask.task_type) == ScheduledTaskType.event_agent,
                col(ScheduledTask.status) == ScheduledTaskStatus.active,
            )
        )
    ).all()

    gate_open = is_event_agents_enabled(carrier_settings)
    # Asked at most once per event, and only once a trigger that would wake
    # Molly gets past the gates before it: most events wake nothing.
    molly_paused: bool | None = None
    dispatches: list[Dispatch] = []

    for task in triggers:
        try:
            config = EventTriggerConfig.model_validate(task.config or {})
        except ValidationError as exc:
            # A row somebody hand-edited into a shape the dispatcher cannot
            # read. Logged per event rather than silently skipped, because the
            # symptom otherwise is "my trigger stopped firing" with nothing to
            # go on — and it is the carrier's row, so we do not repair it.
            logger.warning(
                "event_trigger_config_invalid",
                scheduled_task_id=task.id,
                client_id=task.client_id,
                error=str(exc).splitlines()[0],
            )
            continue

        if not config.matches(
            event_type=event.event_type,
            entity_type=event.entity_type,
            payload=event.payload,
            source=event.source,
        ):
            continue

        if config.catalog_key in GATED_KEYS and not gate_open:
            logger.debug(
                "event_trigger_gated_off",
                scheduled_task_id=task.id,
                client_id=task.client_id,
                catalog_key=config.catalog_key,
            )
            continue

        if config.mode == "llm":
            if molly_paused is None:
                molly_paused = await _molly_paused(db, event.client_id)
            if molly_paused:
                logger.debug(
                    "event_trigger_molly_paused",
                    scheduled_task_id=task.id,
                    client_id=task.client_id,
                    event_id=event.id,
                )
                continue

        if config.mode == "llm":
            attempted = await _dispatched_today(db, task.id, at)
            if attempted >= config.max_runs_per_day:
                first_today = await _capped_today(db, task.id, at) == 0
                (logger.warning if first_today else logger.debug)(
                    "event_trigger_daily_cap_reached",
                    scheduled_task_id=task.id,
                    client_id=task.client_id,
                    carrier_id=task.client_id,
                    trigger_key=config.catalog_key,
                    cap=config.max_runs_per_day,
                    count=attempted,
                    day=at.astimezone(UTC).date().isoformat(),
                    event_id=event.id,
                )
                # Recorded, not dropped: a closed run holds this event's claim
                # (so a redelivery is still a no-op) and is what the automations
                # page and the metrics see.
                capped = await _create_run(db, task=task, event=event)
                if capped is not None:
                    await _close_run(
                        db,
                        capped,
                        error_message=(
                            f"{SKIPPED_PREFIX} daily cap "
                            f"({config.max_runs_per_day}/day) reached"
                        ),
                    )
                continue

        # Asked *before* the cooldown, and that order is the point. The relay
        # is at-least-once, so the same event reaches this trigger again after
        # any redelivery; the index refuses the second run, and taking the
        # cooldown first would have spent a fresh window on it. A genuinely new
        # event for the same entity arriving inside that window would then be
        # suppressed on behalf of a redelivery that did no work — which costs
        # exactly the coalescing the cooldown exists to provide.
        run = await _create_run(db, task=task, event=event)
        if run is None:
            # The unique index refused it: this trigger has already taken this
            # event. A redelivery, which the relay produces by design.
            logger.debug(
                "event_trigger_already_ran",
                scheduled_task_id=task.id,
                event_id=event.id,
            )
            continue

        key: str | None = None
        if _cooldown_applies(config) and redis is not None:
            key = _cooldown_key(task, event, config)
            got, holder = await _acquire(
                redis, key, config.cooldown_seconds, holder=run.id
            )
            if not got and holder is not None and not await _run_exists(db, holder):
                # The holder is a run that was rolled back (or pruned): nothing
                # is running for this window. Take it over rather than swallow
                # a real event into a run that does not exist.
                logger.info(
                    "event_trigger_cooldown_stale_holder",
                    key=key,
                    holder_run_id=holder,
                )
                try:
                    # Only the stale holder read above: if another run took
                    # the window since, its key is not ours to remove.
                    await _delete_if_holder(redis, key, holder)
                except Exception:
                    logger.warning("event_trigger_cooldown_release_failed", key=key)
                got, holder = await _acquire(
                    redis, key, config.cooldown_seconds, holder=run.id
                )
            if got:
                acquired.append((key, run.id))
            if not got:
                logger.debug(
                    "event_trigger_cooling_down",
                    scheduled_task_id=task.id,
                    event_id=event.id,
                )
                # The row stays, holding this event's claim so a redelivery
                # still finds it taken — dropping it would release the claim
                # and let the redelivery run after all. It is *closed* rather
                # than left ``pending``, because nothing will ever execute it:
                # a pending run with no worker behind it is invisible to
                # ``reap_zombie_runs`` (which looks at ``running``) and reads
                # on the automations page as work still to come.
                if holder is not None:
                    run.output_data = {
                        **(run.output_data or {}),
                        "coalesced_into_run_id": holder,
                    }
                await _close_run(
                    db,
                    run,
                    error_message=(
                        f"{SKIPPED_PREFIX} another run for this entity started "
                        f"within the last {config.cooldown_seconds}s."
                    ),
                )
                continue

        dispatches.append(
            Dispatch(
                task_id=task.id,
                run_id=run.id,
                event_id=event.id,
                mode=config.mode,
                handler=config.handler,
                countdown=config.coalesce_seconds if config.mode == "llm" else 0,
                cooldown_key=key,
            )
        )

    return dispatches


def _cooldown_applies(config: EventTriggerConfig) -> bool:
    """Whether this trigger has a cooldown window at all.

    Always for an LLM trigger. For a deterministic one only if the row sets
    ``cooldown_seconds`` itself: such a handler is idempotent by its own task
    key, so the schema's default window would only ever drop real work.
    """
    if not config.cooldown_seconds:
        return False
    return config.mode == "llm" or "cooldown_seconds" in config.model_fields_set


def _cooldown_key(
    task: ScheduledTask, event: DomainEvent, config: EventTriggerConfig
) -> str:
    key = COOLDOWN_KEY.format(
        task_id=task.id,
        entity_type=event.entity_type or "-",
        entity_id=event.entity_id or "-",
    )
    scope = getattr(config, "cooldown_scope", "entity")
    prefix = "entity+payload_key:"
    if scope.startswith(prefix):
        name = scope[len(prefix) :]
        value = (event.payload or {}).get(name)
        key += f":{name}={str(value)[:64] if value is not None else '-'}"
    return key


async def _acquire(
    redis: Any, key: str, ttl: int, *, holder: int | None = None
) -> tuple[bool, int | None]:
    """Take the cooldown, or report who holds it.

    Returns ``(acquired, holder_run_id)``. The key's value is the id of the run
    that took it, which is what lets a swallowed event say which run it was
    coalesced into. The holder is ``None`` when it cannot be read.

    A Redis that is reachable but erroring must not stop the platform noticing
    things, so a failure here is treated as "not cooling down" — the run's
    unique index is what actually prevents a duplicate, and this only prevents
    a *near-duplicate*.
    """
    value = str(holder) if holder is not None else "1"
    try:
        if await redis.set(key, value, nx=True, ex=ttl):
            return True, None
    except Exception:
        logger.warning("event_trigger_cooldown_unavailable", key=key, exc_info=True)
        return True, None
    try:
        raw = await redis.get(key)
        if isinstance(raw, bytes):
            raw = raw.decode()
        return False, int(raw) if raw and str(raw).isdigit() else None
    except Exception:
        return False, None


async def _close_run(
    db: AsyncSession, run: ScheduledTaskRun, *, error_message: str
) -> None:
    """Finish a run that will never be executed, with a reason on it.

    A run row exists to claim its event, and some of them are claimed and then
    not run — coalesced away by the cooldown, most often. Leaving one
    ``pending`` puts a row on the automations page that reads as work still to
    come and never moves: ``reap_zombie_runs`` filters ``status = 'running'``,
    so nothing else ever touches it either.

    ``failed`` rather than a status of its own: the enum has no "skipped", and
    the honest half of the choice is that the message says what happened rather
    than borrowing the wording of a real failure.
    """
    now = datetime.now(UTC)
    run.status = RunStatus.failed
    run.error_message = error_message
    run.started_at = run.started_at or now
    run.finished_at = now
    run.duration_ms = 0
    db.add(run)
    await db.flush()


async def _create_run(
    db: AsyncSession, *, task: ScheduledTask, event: DomainEvent
) -> ScheduledTaskRun | None:
    """Insert the run, or ``None`` if this trigger already took this event.

    A savepoint, for the same reason every other deduped insert here uses one:
    an IntegrityError raised into the caller's transaction would take down the
    rest of the batch, and the rest of the batch is other carriers' events.
    """
    run = ScheduledTaskRun(
        scheduled_task_id=task.id,
        client_id=task.client_id,
        status=RunStatus.pending,
        triggered_by=TriggeredBy.event,
        trigger_event_id=event.id,
        output_data={"event_id": event.id, "event_type": event.event_type},
    )
    await db.flush()
    try:
        async with db.begin_nested():
            db.add(run)
            await db.flush()
    except IntegrityError:
        existing = (
            await db.exec(
                select(ScheduledTaskRun).where(
                    col(ScheduledTaskRun.scheduled_task_id) == task.id,
                    col(ScheduledTaskRun.trigger_event_id) == event.id,
                )
            )
        ).first()
        if existing is None:
            # Not the collision — a foreign key, a NOT NULL. Reporting it as
            # "already ran" would drop the run and call it success.
            raise
        return None
    return run


def cooldown_window(config: EventTriggerConfig) -> timedelta:
    """How long this trigger stays quiet about one entity. For tests and logs."""
    return timedelta(seconds=config.cooldown_seconds)
