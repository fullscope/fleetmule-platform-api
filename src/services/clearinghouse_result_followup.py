"""What a Clearinghouse browser-run outcome sets in motion (P4R-25).

The browser path used to write the driver's Clearinghouse status and tell
nobody. This module is the other half: an owned task, a notification, and the
screening review that every other result path already runs.

Safety rules this follows (event catalog H-034 / H-035):

* A **prohibited** result is human-only. It gets an urgent notification and an
  owned, urgent task; the notice states facts only (result, query type) and
  gives no recommendation. Nothing here blocks the candidate: the BLOCK is a
  hard rule that needs compliance confirmation, so the only thing surfaced is
  the "prohibited" status itself.
* Everything is idempotent. A Celery redelivery or a re-run of the same outcome
  must not notify twice: tasks go through ``agent_task_service.create_or_touch``
  (keyed, open rows only) and notifications are sent either with a
  ``dedup_key`` or only when their task was newly created.
* Best effort. A failed follow-up never fails the query that was already
  recorded; the caller wraps these in ``try``/``except``.

The "who" is the interim rule until P4R-10's resolver lands: the candidate's
recruiter while they are an active member of the carrier, otherwise the
carrier's admins and owners.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import structlog
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.notification import NotificationPriority
from fleetmule_core.models.notification_preferences import NotificationEventType
from fleetmule_core.models.task import TaskPriority
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import carrier_owner_ids
from fleetmule_core.services import agent_task_service
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col, select

from src.utils.service_accounts import not_service_account

logger = structlog.get_logger(__name__)

_TASK_MODULE = "hiring"
_ADMIN_ROLE_NAME = "carrier_admin"
_CLAIM_TTL_SECONDS = 7 * 24 * 3600

PROHIBITED_TASK_TITLE = (
    "Prohibited Clearinghouse result - this person must not perform "
    "safety-sensitive functions"
)


def prohibited_task_key(driver_id: int, query_type: str) -> str:
    """One open task per driver and query type; a closed one lets a later
    prohibited result open fresh work."""
    return f"chprohibited:{driver_id}:{query_type}"


def result_claim_key(driver_id: int, query_type: str, query_ref: str) -> str:
    return f"p4r25:ch-result:{driver_id}:{query_type}:{query_ref}"


def claim_result_once(redis_url: str | None, key: str) -> bool:
    """True when this outcome has not been dispatched yet (Redis ``SET NX``).

    Fails open: with no Redis, or on a Redis error, the follow-up runs. The
    keyed task and the notification dedup key still hold, so an outage costs a
    second review enqueue at worst, never a second task or urgent notice.
    """
    if not redis_url:
        return True
    client = None
    try:
        import redis

        client = redis.from_url(redis_url)
        return bool(client.set(key, "1", nx=True, ex=_CLAIM_TTL_SECONDS))
    except Exception:
        logger.warning("clearinghouse_result_claim_failed", key=key, exc_info=True)
        return True
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                logger.debug("clearinghouse_result_claim_close_failed", key=key)


def release_result_claim(redis_url: str | None, key: str) -> None:
    """Best-effort delete of a claim whose follow-up failed, so a redelivery
    retries (fail toward notifying) instead of being swallowed as a duplicate."""
    if not redis_url:
        return
    client = None
    try:
        import redis

        client = redis.from_url(redis_url)
        client.delete(key)
    except Exception:
        logger.warning("clearinghouse_result_claim_release_failed", key=key)
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                logger.debug("clearinghouse_result_claim_close_failed", key=key)


async def run_completed_followup(
    db: AsyncSession,
    *,
    driver: Driver,
    query_type: str,
    result: str,
    query_ref: str,
    redis_url: str | None,
) -> None:
    """Claim, then notify / review a completed Clearinghouse result.

    Shared by the browser task and the consent poll so every path treats a
    result alike:

    * prohibited: urgent notification + urgent owned task (ungated), and for a
      full query a review that sends no second notification.
    * full, not prohibited / not found: the screening review sends the
      ``clearinghouse_completed`` notification.
    * limited, not prohibited / not found: ``notify_screening_complete``.

    If anything raises after the claim is taken the claim is deleted before the
    error propagates, so a redelivery tries again. Callers own the rollback and
    logging.
    """
    driver_id = driver.id
    key = result_claim_key(driver_id, query_type, query_ref)
    if not claim_result_once(redis_url, key):
        logger.info(
            "clearinghouse_result_followup_deduped",
            driver_id=driver_id,
            query_type=query_type,
        )
        return

    try:
        prohibited = result == "prohibited"
        if prohibited:
            await handle_prohibited_result(
                db, driver=driver, query_type=query_type, query_ref=query_ref
            )

        if query_type == "limited":
            if not prohibited:
                from fleetmule_core.services.notification_service import (
                    notify_screening_complete,
                )

                await notify_screening_complete(
                    client_id=driver.client_id,
                    candidate_id=driver_id,
                    candidate_name=f"{driver.first_name} {driver.last_name}",
                    screening_type="Clearinghouse",
                    passed=result == "not_prohibited",
                    db=db,
                )
                await db.commit()
            return

        from src.workers.tasks.screening_ai_review import run_screening_ai_review

        run_screening_ai_review.delay(
            driver_id=driver_id,
            screening_type="clearinghouse",
            send_notification=not prohibited,
        )
    except Exception:
        release_result_claim(redis_url, key)
        raise


async def resolve_assignee_ids(
    db: AsyncSession, *, driver: Driver, carrier_id: int
) -> list[int]:
    """Interim rule: the candidate's recruiter if an active member, else
    carrier_admin / carrier_owner holders. Replaced by P4R-10's resolver."""
    recruiter_id = getattr(driver, "recruiter_user_id", None)
    if recruiter_id is not None:
        member = (
            await db.exec(
                select(UserCarrierRole.user_id)
                .join(User, col(User.id) == col(UserCarrierRole.user_id))
                .where(
                    UserCarrierRole.user_id == recruiter_id,
                    UserCarrierRole.carrier_id == carrier_id,
                    User.is_active.is_(True),
                    not_service_account(),
                )
            )
        ).first()
        if member is not None:
            return [recruiter_id]

    admins = (
        await db.exec(
            select(UserCarrierRole.user_id)
            .join(
                CarrierRole,
                col(CarrierRole.id) == col(UserCarrierRole.carrier_role_id),
            )
            .join(User, col(User.id) == col(UserCarrierRole.user_id))
            .where(
                UserCarrierRole.carrier_id == carrier_id,
                CarrierRole.name == _ADMIN_ROLE_NAME,
                col(CarrierRole.carrier_id).is_(None),
                User.is_active.is_(True),
                not_service_account(),
            )
            .order_by(col(UserCarrierRole.id))
        )
    ).all()
    owners = list(await carrier_owner_ids(db, carrier_id))
    if owners:
        allowed = set(
            (
                await db.exec(
                    select(User.id).where(
                        col(User.id).in_(owners), not_service_account()
                    )
                )
            ).all()
        )
        owners = [o for o in owners if o in allowed]
    assignees = list(dict.fromkeys([*admins, *owners]))
    if not assignees:
        logger.warning(
            "clearinghouse_followup_no_assignee",
            client_id=carrier_id,
            driver_id=driver.id,
        )
    return assignees


def _name(driver: Driver) -> str:
    name = " ".join(p for p in (driver.first_name, driver.last_name) if p).strip()
    return name or f"Candidate {driver.id}"


def _next_business_day(now: datetime):
    due = now.date() + timedelta(days=1)
    while due.weekday() >= 5:
        due += timedelta(days=1)
    return due


async def handle_prohibited_result(
    db: AsyncSession,
    *,
    driver: Driver,
    query_type: str,
    query_ref: str,
) -> bool:
    """Urgent notification + urgent owned task for a prohibited result.

    Returns whether a task was newly created. Facts only: nothing here
    recommends adverse action and nothing blocks the candidate (that needs
    compliance sign-off).
    """
    if driver.id is None or driver.client_id is None:
        return False
    from fleetmule_core.services.notification_service import (
        notify_client_users_rbac,
    )

    client_id = driver.client_id
    name = _name(driver)
    assignees = await resolve_assignee_ids(db, driver=driver, carrier_id=client_id)

    _, created = await agent_task_service.create_or_touch(
        db,
        client_id=client_id,
        dedup_key=prohibited_task_key(driver.id, query_type),
        title=f"{name}: {PROHIBITED_TASK_TITLE}",
        description=(
            f"The FMCSA Drug & Alcohol Clearinghouse {query_type} query for "
            f"{name} returned: prohibited. Review the result in the "
            "Clearinghouse and decide next steps with your compliance contact."
        ),
        module=_TASK_MODULE,
        linked_entity_type="driver",
        linked_entity_id=driver.id,
        assignee_ids=assignees,
        due_date=_next_business_day(datetime.now(UTC)),
        priority=TaskPriority.urgent,
        source_row=f"clearinghouse:{query_type}:{query_ref}",
    )

    await notify_client_users_rbac(
        client_id=client_id,
        event_type=NotificationEventType.clearinghouse_completed,
        title="🚩 Clearinghouse Complete: PROHIBITED",
        message=(
            f"🚩 {name} Clearinghouse {query_type} query result: prohibited. "
            "Human review required today."
        ),
        db=db,
        priority=NotificationPriority.urgent,
        action_url=f"/carriers/{client_id}/hiring/candidates/{driver.id}",
        entity_type="driver",
        entity_id=driver.id,
        entity_name=name,
        # Same payload shape notify_screening_complete sends, so triggers
        # already subscribed to ``clearinghouse_completed`` fire unchanged.
        event_payload={"passed": False, "screening_type": "clearinghouse"},
        dedup_key=(f"chresult:{client_id}:{driver.id}:{query_type}:{query_ref}")[:200],
    )
    await db.commit()
    return created


async def handle_not_completed(
    db: AsyncSession,
    *,
    driver: Driver,
    query_type: str,
    reason: str,
    detail: str,
) -> bool:
    """Task + notification when a query ends without a result (failure,
    refused consent, portal cancellation; H-035). *reason* is a stable code:
    ``query_failed``, ``consent_refused`` or ``query_cancelled``.

    The notification goes out only when the task is newly created, so a retry
    or a second poll that reports the same outcome stays silent.
    """
    if driver.id is None or driver.client_id is None:
        return False
    from fleetmule_core.services.notification_service import notify_candidate_flagged

    client_id = driver.client_id
    name = _name(driver)
    assignees = await resolve_assignee_ids(db, driver=driver, carrier_id=client_id)
    _, created = await agent_task_service.create_or_touch(
        db,
        client_id=client_id,
        dedup_key=agent_task_service.order_failed_key(
            driver.id, "clearinghouse", reason
        ),
        title=f"{name}: Clearinghouse {query_type} query did not complete",
        description=f"{detail} A person must decide how to proceed.",
        module=_TASK_MODULE,
        linked_entity_type="driver",
        linked_entity_id=driver.id,
        assignee_ids=assignees,
        due_date=_next_business_day(datetime.now(UTC)),
        priority=TaskPriority.high,
        source_row=f"clearinghouse:{query_type}:{reason}",
    )
    if created:
        await notify_candidate_flagged(
            client_id=client_id,
            candidate_id=driver.id,
            candidate_name=name,
            reason=f"Clearinghouse {query_type} query did not complete. {detail}",
            db=db,
        )
    await db.commit()
    return created
