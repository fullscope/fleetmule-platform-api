"""The parts of an unattended Molly run that are not about the clock.

``agent_runner`` was the only headless caller, so everything a headless run
needs lived inside it: resolving whose identity the run acts under, checking
that identity still has access, checking the carrier's credit, building the
orchestrator, and guarding against a reply that reads as though somebody is
sitting there. Event-driven runs need all of it and none of the scheduling
around it, so it lives here.

What stayed behind in ``agent_runner`` is what is genuinely about a *scheduled*
run: the Celery task, the run-row lifecycle with its zombie reclaim, and the
delivery of the output to the carrier's channels. Splitting it that way means
the two callers cannot drift on the questions that matter — who is this running
as, may it run at all, and what counts as a usable answer — while each keeps its
own answer to when.

**The output guard is the half that is easy to leave behind.** An unattended run
that comes back with "Would you like me to open a task for that?" has produced
nothing, and there is nobody to reply: without the guard it is recorded as a
successful summary and, on the scheduled path, delivered to a customer. It is
one corrective turn and then a failure, and it belongs to *every* headless
caller rather than to whichever one was written first.

**Identity is the interesting one.** A scheduled automation runs as the person
who saved it, which is a real answer with a real audit trail. An event-driven
trigger is seeded by the platform and has no author, so it needs a stand-in:
an active ``carrier_owner``. The fallback is deliberately narrow — an owner,
active, of this carrier — because "run as somebody" is an authority question
and the wrong answer is a run acting with more access than anyone intended.
Whichever identity a caller resolves, a carrier that enabled the autonomy
policy has the run act as Molly instead, with that identity kept as who asked:
both callers ask :func:`resolve_molly_actor` the same way.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import structlog
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.scheduled_task import (
    RunStatus,
    ScheduledTask,
    ScheduledTaskRun,
)
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.agent_action import paused_policy

logger = structlog.get_logger()

#: The carrier role a system-owned run stands in as when it has no author.
#: Owner rather than admin: it is the role every carrier is guaranteed to have,
#: and picking the widest available role would make the stand-in an escalation.
_SYSTEM_RUN_ROLE = "carrier_owner"


class HeadlessPreflightError(RuntimeError):
    """A run that cannot start, with a message meant for the person reading it.

    Raised for the things a carrier can fix — a deactivated author, an author
    who lost access, a spent credit limit — as opposed to the things that are
    ours. The message lands in ``ScheduledTaskRun.error_message`` and is shown
    in the automations UI, so it says what to do rather than what went wrong.
    """


class HeadlessOutputError(RuntimeError):
    """The run finished but produced nothing worth recording.

    Deliberately *not* a :class:`HeadlessPreflightError`: both end the run with
    a message the carrier reads, but one means the run never started and the
    other means it ran, was paid for, and came back asking a question. A caller
    that reports the second as the first tells an operator the preflight
    refused a run that in fact made two model calls.
    """


@dataclass
class HeadlessRunResult:
    """What one orchestrator run produced."""

    output: str
    input_tokens: int = 0
    output_tokens: int = 0
    turn_note: dict = field(default_factory=dict)
    trace_id: str | None = None


async def resolve_system_run_identity(
    db: AsyncSession, task: ScheduledTask
) -> User | None:
    """Whose identity a run of *task* acts under, or ``None`` if nobody can.

    ``created_by`` first: a scheduled automation runs as the person who saved
    it, and that is the answer with an audit trail behind it. Falling back only
    when there is no author at all — a platform-seeded trigger — rather than
    whenever the author is unusable, because an automation whose creator was
    deactivated should say so rather than quietly run as somebody else.

    The fallback is an active ``carrier_owner`` of this carrier, chosen by id
    so the same carrier resolves to the same person on every run: an identity
    that moves between runs makes an audit trail unreadable.
    """
    if task.created_by is not None:
        return await db.get(User, task.created_by)

    owner = (
        await db.exec(
            select(User)
            .join(UserCarrierRole, col(UserCarrierRole.user_id) == col(User.id))
            .join(
                CarrierRole, col(CarrierRole.id) == col(UserCarrierRole.carrier_role_id)
            )
            .where(
                col(UserCarrierRole.carrier_id) == task.client_id,
                col(CarrierRole.name) == _SYSTEM_RUN_ROLE,
                col(User.is_active).is_(True),
            )
            .order_by(col(User.id))
            .limit(1)
        )
    ).first()
    return owner


class MollyActorUnresolved(RuntimeError):
    """A run could not tell whether it acts as Molly, so it did not run.

    Raised instead of answering with the identity the caller resolved: on a
    carrier that enabled the policy, that identity is the broader authority the
    policy exists to stop lending out, and a fallback nobody sees would restore
    it for as long as the failure lasts. Each runner records it on the run row.
    A scheduled automation tries again at its next run; an event-driven run is
    not retried.
    """


async def resolve_molly_actor(db: AsyncSession, carrier_id: int) -> User | None:
    """Molly's service user when this carrier has enabled the autonomy policy.

    Both headless callers ask this after their preflight and, when it answers,
    act as Molly with the identity they resolved kept as
    ``requested_by_user_id`` — intent, not authority. Otherwise an owner who
    saved an automation in March lends her owner-level authority, unattended
    and indefinitely, and a trigger's ``run_as_user_id`` or owner stand-in
    does the same.

    Returns ``None`` — meaning "act as the identity the caller resolved, as
    before" — in two cases, and each is deliberate:

    * **The pinned ``fleetmule-core`` has no identity service.** This lands
      three merges before the pin bump reaches this repo, and nothing enforces
      the order (the ``test`` job here is ``if: false``). ``ModuleNotFoundError``
      only, so a module that *is* there and fails to import still raises.
    * **The carrier has not enabled the policy**, so Molly holds no global
      ``molly_agent`` role there. Acting as her on that carrier would give her
      no permissions at all and break every automation the moment this
      deploys, so the switch arrives per carrier, with the policy that grants
      the role — not with the release. A membership she holds under any other
      role does not count: the actor follows the role the identity service
      grants.

    **A lookup that fails raises** :class:`MollyActorUnresolved` rather than
    joining those two. "Could not tell" is not "has not opted in": answering
    with the caller's identity would widen authority on exactly the carriers
    that turned the policy on to narrow it. It costs little availability — a
    database that cannot answer this query is not one the run would have got
    far on.

    The caller's preflight still runs first either way, against the identity it
    resolved: whether the automation has somebody with access to run for, and
    whether the carrier has credit, do not change with who acts.
    """
    try:
        from fleetmule_core.services.agent_identity_service import (  # noqa: PLC0415
            MOLLY_SERVICE_ROLE,
            get_molly_user,
        )
    except ModuleNotFoundError:
        return None

    try:
        # A savepoint, so a failed lookup is bounded to itself. This is the
        # run's own session, and on PostgreSQL one failed statement aborts the
        # whole transaction; a runner recovering the session before it records
        # the failure is not something this should depend on. SQLite stays
        # usable after a failed statement, so the suite cannot tell the two
        # apart — this only matters for real on PostgreSQL.
        async with db.begin_nested():
            molly = await get_molly_user(db)
            if molly is None:
                return None
            # The global ``molly_agent`` role specifically, not any membership she
            # holds: the identity service grants and revokes exactly that row, so
            # it is the one that means "this carrier enabled the policy". A
            # hand-written row under some other role must not make her the actor.
            result = await db.execute(
                select(UserCarrierRole)
                .join(CarrierRole, CarrierRole.id == UserCarrierRole.carrier_role_id)
                .where(
                    UserCarrierRole.user_id == molly.id,
                    UserCarrierRole.carrier_id == carrier_id,
                    CarrierRole.name == MOLLY_SERVICE_ROLE,
                    CarrierRole.carrier_id.is_(None),
                )
            )
            if result.first() is None:
                return None
    except Exception as exc:
        logger.error(
            "headless_run_molly_actor_lookup_failed",
            carrier_id=carrier_id,
            exc_info=True,
        )
        raise MollyActorUnresolved(
            "Could not determine which identity this run acts as, so it did not run."
        ) from exc

    logger.info("headless_run_acting_as_molly", carrier_id=carrier_id, user_id=molly.id)
    return molly


async def preflight_headless_run(
    db: AsyncSession,
    *,
    client_id: int,
    user: User | None,
    charge_credits: bool,
) -> User:
    """Check a run may start, and return the identity it runs as.

    Raises :class:`HeadlessPreflightError` with a message for the carrier.

    A caller that resolved the identity itself may refuse before getting here,
    with a reason this function cannot know — ``agent_runner`` says "the
    creator is missing" because the identity it looked for was an author. What
    is left is what every headless run needs regardless of whose identity it
    turned out to be.

    *charge_credits* is the one thing that differs between the two callers, and
    it is not a convenience: a deterministic handler makes no model call, so
    charging its run against the monthly AI allowance would spend a carrier's
    budget on arithmetic — and, worse, would stop deterministic work the moment
    the allowance ran out, which is exactly when somebody most needs the
    platform still noticing things.
    """
    if user is None:
        # Deliberately does not say *why* there is nobody: this function is
        # handed an identity, it does not resolve one, so "no creator" and "no
        # owner to stand in" are both guesses from here. The caller that did
        # the resolving is the only one that knows which.
        raise HeadlessPreflightError(
            "This automation has nobody to run as — re-save it as an active "
            "member of this carrier."
        )
    if not user.is_active:
        raise HeadlessPreflightError(
            "This automation's creator is missing or deactivated — "
            "re-save the automation as an active user to run it."
        )

    membership = (
        await db.exec(
            select(UserCarrierRole).where(
                col(UserCarrierRole.user_id) == user.id,
                col(UserCarrierRole.carrier_id) == client_id,
            )
        )
    ).first()
    if membership is None:
        raise HeadlessPreflightError(
            "This automation's creator no longer has access to this carrier — "
            "re-save the automation as an active member of this carrier."
        )

    if charge_credits:
        from fleetmule_core.services.usage.constants import (  # noqa: PLC0415
            CATEGORY_MOLLY_AGENT,
        )
        from fleetmule_core.services.usage.usage_service import (  # noqa: PLC0415
            check_credit_limit,
        )

        allowed, _used, _limit = await check_credit_limit(
            db, client_id, CATEGORY_MOLLY_AGENT
        )
        if not allowed:
            raise HeadlessPreflightError(
                "Monthly AI agent credit limit reached for this carrier — "
                "contact your administrator or wait for next month's reset."
            )

    return user


#: What :func:`pause_refusal` answers when it could not tell whether Molly is
#: paused — the one refusal a caller may offer to retry.
PAUSE_CHECK_FAILED = "Could not check whether Molly is paused for this carrier"


async def pause_refusal(db: AsyncSession, client_id: int) -> str | None:
    """Why Molly may not work unattended for *client_id* now, or ``None``.

    The first half of a sentence, for the caller to finish with what it did
    not do. Every unattended surface asks this one question, so none can grow
    its own answer. A check that fails refuses too: going ahead would run Molly
    straight through a pause, while refusing costs one run with the reason on
    it. The check has its own savepoint, because on PostgreSQL a failed
    statement would otherwise abort the transaction the refusal is written in.
    """
    try:
        async with db.begin_nested():
            policy = await paused_policy(db, client_id)
    except Exception:
        logger.error(
            "headless_run_pause_check_failed", carrier_id=client_id, exc_info=True
        )
        return PAUSE_CHECK_FAILED
    if policy is None:
        return None
    reason = f" ({policy.pause_reason})" if policy.pause_reason else ""
    return f"Molly is paused for this carrier{reason}"


def _worked(run: ScheduledTaskRun) -> bool:
    """Whether a worker started *run*.

    Whatever closes a run nobody ran records no start, or — a trigger that could
    not queue it, a cooldown that coalesced it away, a runner that never found
    it, a pause — one instant as both its start and its finish, which a run that
    actually ran never has. fleetmule-core's activity feed tells the two apart
    the same way.
    """
    return run.started_at is not None and run.started_at != run.finished_at


async def close_run_while_paused(
    db: AsyncSession, run: ScheduledTaskRun, *, client_id: int
) -> bool:
    """Close *run* before it starts if Molly is paused for its carrier.

    Returns ``True`` when it closed the run, and the caller stops there. Both
    headless runners ask this before they mark a run ``running``, so a paused
    Molly calls no model, spends no credit, books no usage row and delivers
    nothing. What still reaches here is a run queued before the pause landed,
    one started by hand during it, or one the dispatcher created when its own
    check could not answer: the scheduler holds her due automations and the
    dispatcher skips her event triggers while she is paused.

    The run is closed ``failed`` with a message saying why, so the automations
    page shows when it was refused. One nobody ran (:func:`_worked`), even one
    already closed, is closed the way the dispatcher closes a run a cooldown
    coalesced away — this instant as its start and its finish — so the
    activity feed leaves it out as work nobody did. One a worker had started —
    reclaimed from a killed worker, or a failed run redelivered — keeps the
    times it recorded, because that work happened; only running it again is
    refused.
    """
    refusal = await pause_refusal(db, client_id)
    if refusal is None:
        return False

    now = datetime.now(UTC)
    run.status = RunStatus.failed
    if _worked(run):
        run.finished_at = run.finished_at or now
        run.error_message = f"{refusal}, so it was not run again."
    else:
        run.started_at = now
        run.finished_at = now
        run.duration_ms = 0
        run.error_message = f"{refusal}, so this run did not go ahead."
    db.add(run)
    await db.commit()
    logger.info("headless_run_closed_while_paused", carrier_id=client_id, run_id=run.id)
    return True


#: Set to ``True`` in the metadata of a run nobody is present for. The name is
#: fleetmule-agents' ``UNATTENDED_METADATA_KEY``, read from the gh-190 release
#: on by the tools that need a person's yes; an older release ignores it.
UNATTENDED_METADATA_KEY = "unattended"


def build_headless_deps(
    *,
    user: User,
    client_id: int,
    db: AsyncSession,
    surface_name: str,
    metadata: dict[str, Any],
) -> Any:
    """The ``PlatformDeps`` an unattended run needs.

    Imported here rather than at module scope for the reason every other worker
    does it: ``fleetmule_agents`` pulls in the model layer, and a worker that
    never runs an agent should not pay for it at import.
    """
    from fleetmule_agents.core.deps import PlatformDeps  # noqa: PLC0415

    from src.settings import get_settings  # noqa: PLC0415

    settings = get_settings()

    # api_base_url feeds the auto-generated REST tools, which make real HTTP
    # calls back to this API. Sourced from the agents config because
    # ``APP_AGENTS_CONFIG`` honours container networking and localhost would be
    # wrong from a separate worker container; the localhost fallback is for
    # unit tests that stub the preflight so ``configure()`` never ran.
    from fleetmule_agents.core.config import _current_config  # noqa: PLC0415

    try:
        api_base_url = _current_config().api_base_url
    except Exception:
        api_base_url = f"http://localhost:{settings.API_PORT or 8000}"

    return PlatformDeps(
        external_user_id=str(user.id),
        api_base_url=api_base_url,
        bot_api_key=settings.BOT_API_KEY.get_secret_value(),
        frontend_base_url=settings.FRONTEND_BASE_URL,
        client_id=client_id,
        progress_callback=None,
        # Nobody is present to answer a question or confirm an action. Last,
        # so a caller's metadata cannot say otherwise.
        metadata={"surface": surface_name, **metadata, UNATTENDED_METADATA_KEY: True},
        db=db,
        user=user,
        system_role=getattr(user, "role", None),
        surface="web",
    )


# ── The one-shot output guard ────────────────────────────────────────────────
# A headless run has nobody to answer a clarifying question, confirm an
# assumption or reply "yes". Output that solicits a reply is not a short report,
# it is no report — and on the scheduled path it would be delivered to a
# customer's Telegram or email as though it were one.

_MIN_REPORT_LENGTH = 40

_INTERACTIVE_PHRASES = (
    "would you like",
    "let me know",
    "shall i",
    "do you want",
    "which company",
    "please confirm",
    "please clarify",
)

# Routing markers ``fleetmule_agents`` emits when a sub-agent call could not be
# completed (see ``fleetmule_agents.core.delegation``) — internal state, not a
# finished report.
_DELEGATION_SENTINELS = (
    "[SUB_AGENT_NO_CLIENT",
    "[SUB_AGENT_UNAVAILABLE",
    "[SUB_AGENT_QUOTA",
)

# A run that asked for something a person has to approve has finished its work:
# the proposal *is* the report, and it says the action is awaiting approval
# rather than claiming it done. A corrective turn would only make it retry the
# request or say otherwise. "awaiting approval" is the wording the agents are
# taught; "waiting for approval" is how a model says it unprompted.
_AWAITING_APPROVAL_PHRASES = (
    "awaiting approval",
    "waiting for approval",
    "[pending_approval:",
)

_CORRECTIVE_MESSAGE = (
    "There is no human in this conversation and nobody can reply. Do not ask "
    "questions or offer options. Proceed with reasonable assumptions (state "
    "them) and produce the complete final report now."
)

#: Gemini answers a burst of concurrent runs with 429/RESOURCE_EXHAUSTED. Each
#: wait is longer than the last so Celery workers spread out rather than
#: retrying in step.
_GEMINI_MAX_RETRIES = 3
_GEMINI_BACKOFF_BASE = 3.0  # seconds — doubles each attempt: 3s, 6s, 12s


def _looks_interactive(text: str) -> bool:
    """Does this output look like it is waiting on a human reply?

    True when it is empty or very short, ends with a question mark, contains a
    phrase that solicits a reply, or is mostly a delegation sentinel rather
    than a finished report. False for a report that says an action is waiting
    for approval, whatever else it contains.
    """
    stripped = (text or "").strip()
    if len(stripped) < _MIN_REPORT_LENGTH:
        return True
    lowered = stripped.lower()
    if any(phrase in lowered for phrase in _AWAITING_APPROVAL_PHRASES):
        return False
    if stripped.endswith("?"):
        return True
    if any(phrase in lowered for phrase in _INTERACTIVE_PHRASES):
        return True
    if any(sentinel in stripped for sentinel in _DELEGATION_SENTINELS):
        return True
    return False


async def _run_agent_with_retry(agent, prompt: str, *, deps, **run_kwargs):
    """Run a pydantic-ai agent, backing off on Gemini 429s.

    Only a rate limit is retried; anything else propagates on the spot so the
    caller records the real failure rather than one three waits later.
    ``**run_kwargs`` is forwarded verbatim to ``agent.run()``.
    """
    last_exc: Exception | None = None
    for attempt in range(_GEMINI_MAX_RETRIES):
        try:
            return await agent.run(prompt, deps=deps, **run_kwargs)
        except Exception as exc:
            last_exc = exc
            exc_str = str(exc)
            is_rate_limit = "429" in exc_str and "RESOURCE_EXHAUSTED" in exc_str
            is_last_attempt = attempt >= _GEMINI_MAX_RETRIES - 1

            if is_rate_limit and not is_last_attempt:
                delay = _GEMINI_BACKOFF_BASE * (2**attempt)
                logger.warning(
                    "gemini_rate_limited_retrying",
                    attempt=attempt + 1,
                    max_retries=_GEMINI_MAX_RETRIES,
                    delay_seconds=delay,
                )
                await asyncio.sleep(delay)
                continue

            raise

    # Unreachable: the loop either returns or raises.
    raise last_exc  # type: ignore[misc]


async def run_headless_orchestrator(
    *,
    prompt: str,
    system_prompt_prefix: str,
    deps: Any,
    model: Any,
    span_name: str,
    client_id: int,
    log_context: dict[str, Any] | None = None,
    telemetry: dict[str, Any] | None = None,
) -> HeadlessRunResult:
    """Run the orchestrator unattended and return an answer fit to record.

    Raises :class:`HeadlessOutputError` when the model will not produce one —
    after a single corrective turn, because a run that has already been told
    there is nobody to talk to and asked again anyway is not going to be talked
    round by a third attempt.

    *span_name* separates the two callers in Logfire and is a fixed string per
    call site, never a value off the run: it is what the backend groups on.

    *telemetry*, when given, is filled in as the run proceeds — ``trace_id``
    before the first model call and ``turn_note`` after each turn. It is how a
    caller keeps the correlation for a run that **raised**, which is the run
    that most needs one: the return value never arrives, and a usage row
    written without a trace cannot be tied back to the turn that failed.
    """
    from fleetmule_agents.core.limits import default_usage_limits  # noqa: PLC0415
    from fleetmule_agents.core.turn_note import (  # noqa: PLC0415
        build_turn_note,
        current_trace_id,
        molly_turn_span,
    )
    from fleetmule_agents.orchestrator import build_orchestrator  # noqa: PLC0415

    progress = telemetry if telemetry is not None else {}

    orchestrator, _subs = build_orchestrator(
        user_id=None,
        surface_tools=None,
        system_prompt_prefix=system_prompt_prefix,
        surface="web",
    )

    # Built inside the span so the note carries the run's trace id. An empty
    # history is what makes ``all_messages()`` right here: everything it
    # returns is this run's own work.
    with molly_turn_span(span_name, client_id=client_id):
        # Read first — if the run raises, this is the only correlation the
        # failure row will have.
        trace_id = current_trace_id()
        progress["trace_id"] = trace_id
        result = await _run_agent_with_retry(
            orchestrator,
            prompt,
            deps=deps,
            model=model,
            message_history=[],
            usage_limits=default_usage_limits(),
        )
        turn_note = build_turn_note(result.all_messages())
        progress["turn_note"] = turn_note

    usage = result.usage()
    input_tokens = usage.input_tokens or 0
    output_tokens = usage.output_tokens or 0

    if _looks_interactive(result.output or ""):
        logger.warning("headless_run_corrective_turn", **(log_context or {}))
        with molly_turn_span(span_name, client_id=client_id):
            result = await _run_agent_with_retry(
                orchestrator,
                _CORRECTIVE_MESSAGE,
                deps=deps,
                model=model,
                message_history=result.all_messages(),
                usage_limits=default_usage_limits(),
            )
            turn_note = build_turn_note(result.all_messages())
            progress["turn_note"] = turn_note

        # Both turns were paid for, so both are charged.
        usage = result.usage()
        input_tokens += usage.input_tokens or 0
        output_tokens += usage.output_tokens or 0

        if _looks_interactive(result.output or ""):
            # Says what happened, not what happens next: a scheduled run is
            # retried on its next interval and an event-driven one is not, and
            # this message is read by both.
            raise HeadlessOutputError(
                "The assistant asked a question instead of producing a report, "
                "and did so again when told nobody could answer. Nothing was "
                "recorded from this run."
            )

    return HeadlessRunResult(
        output=result.output or "",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        turn_note=turn_note,
        trace_id=trace_id,
    )
