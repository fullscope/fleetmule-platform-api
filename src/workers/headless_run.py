"""The parts of an unattended Molly run that are not about the clock.

``agent_runner`` was the only headless caller, so everything a headless run
needs lived inside it: resolving whose identity the run acts under, checking
that identity still has access and the carrier's credit, and building the deps.
Event-driven runs need all of it and none of the scheduling around it, so it
lives here.

What stayed behind in ``agent_runner`` is what is genuinely about a *scheduled*
run: the Celery task, the run-row lifecycle with its zombie reclaim, and the
delivery of the output to the carrier's channels. Splitting it that way means
the two callers cannot drift on the questions that matter — who is this running
as, may it run at all — while each keeps its own answer to when.

**Running the model is not here.** An unattended run is one call to
``Molly.run_unattended`` (CS-20, ``workers/unattended_run.py``): the chat turn
runner's retries, wrap-up at the usage budget and error table, with the
structured outcome (``Done`` / ``NeedsHuman`` / ``Proposed``) defined in
``fleetmule_agents.unattended``. ``headless_outcome`` turns a ``NeedsHuman``
into an owned task.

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


async def preflight_personal_run(db: AsyncSession, *, user: User | None) -> User:
    """Check a personal schedule's run may start; return the owner it acts as.

    Personal runs have no carrier, so there is no membership, carrier credit or
    pause to check: the owner must exist and be active, nothing else. Usage is
    booked to the owner with carrier NULL by the usage sink.
    """
    if user is None or not user.is_active:
        raise HeadlessPreflightError(
            "This schedule's owner is missing or deactivated, so it did not run."
        )
    return user


async def user_carrier_summaries(
    db: AsyncSession, user_id: int
) -> list[tuple[int, str, list[str]]]:
    """``(id, name, role names)`` of the user's live carriers, by membership.

    Same rule as the web chat's ``_user_carriers``: explicit
    ``user_carrier_roles`` rows only, soft-deleted carriers left out.
    """
    from fleetmule_core.models.carrier import Carrier  # noqa: PLC0415

    rows = (
        await db.exec(  # type: ignore[call-overload]
            select(UserCarrierRole.carrier_id, Carrier.name, CarrierRole.name)
            .join(Carrier, Carrier.id == UserCarrierRole.carrier_id)
            .join(CarrierRole, CarrierRole.id == UserCarrierRole.carrier_role_id)
            .where(UserCarrierRole.user_id == user_id, Carrier.deleted_at.is_(None))
            .order_by(UserCarrierRole.carrier_id)
        )
    ).all()
    carriers: dict[int, tuple[str, list[str]]] = {}
    for carrier_id, carrier_name, role_name in rows:
        carriers.setdefault(carrier_id, (carrier_name or "", []))[1].append(role_name)
    return [(cid, name, sorted(roles)) for cid, (name, roles) in carriers.items()]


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
    client_id: int | None,
    db: AsyncSession,
    surface_name: str,
    metadata: dict[str, Any],
    available_carriers: list[tuple[int, str, list[str]]] | None = None,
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
    from fleetmule_agents import current_config  # noqa: PLC0415

    try:
        api_base_url = current_config().api_base_url
    except Exception:
        api_base_url = f"http://localhost:{settings.API_PORT or 8000}"

    carriers: dict[str, Any] = {}
    if available_carriers is not None:
        # A personal run has no active carrier (``client_id`` None), as a web
        # chat that started without one: the reachable set is the user's own.
        from fleetmule_agents import CarrierSummary  # noqa: PLC0415

        carriers["available_carriers"] = [
            CarrierSummary(id=cid, name=name, role_names=list(roles))
            for cid, name, roles in available_carriers
        ]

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
        **carriers,
    )
