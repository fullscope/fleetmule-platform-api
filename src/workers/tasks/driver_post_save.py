"""Deferred post-save tasks for driver updates."""

import uuid

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()

SCAN_LOCK_KEY = "compliance_scan:lock:{client_id}"
SCAN_RERUN_KEY = "compliance_scan:rerun:{client_id}"
#: Above the task's ``time_limit`` (180 s) so a live scan never loses its lock;
#: only bounds recovery from a worker killed mid-scan.
SCAN_LOCK_TTL_SECONDS = 240
SCAN_RERUN_TTL_SECONDS = 600
SCAN_CONFLICT_KEY = "compliance_scan:conflicts:{client_id}"
#: Integrity conflicts per carrier in ``SCAN_RERUN_TTL_SECONDS`` that still ask
#: for a rerun; past this the scan stops asking and logs an error instead.
SCAN_MAX_CONFLICT_RERUNS = 3

_RELEASE_LUA = (
    "if redis.call('get', KEYS[1]) == ARGV[1] then "
    "return redis.call('del', KEYS[1]) else return 0 end"
)

#: Whether the Redis-unavailable warning has been said in this process.
_warned_no_redis = False


@app.task(
    name="src.workers.tasks.driver_post_save.run_compliance_scan",
    soft_time_limit=120,
    time_limit=180,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=2,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def run_compliance_scan(client_id: int):
    """Run fleet-wide compliance alert scan in the background.

    One scan per carrier at a time. A trigger that arrives while a scan of the
    same carrier is running does not start a second one (they collide on
    ``ix_alerts_dedup``, roll back, and retry into each other); it leaves a
    rerun flag and the running scan enqueues one follow-up when it finishes.
    Redis being unavailable runs the scan unguarded: alerts never wait on it.
    """
    global _warned_no_redis

    r = _scan_redis()
    if r is None:
        run_async(_run_compliance_scan(client_id))
        return

    lock_key = SCAN_LOCK_KEY.format(client_id=client_id)
    rerun_key = SCAN_RERUN_KEY.format(client_id=client_id)
    token = uuid.uuid4().hex
    try:
        acquired = r.set(lock_key, token, nx=True, ex=SCAN_LOCK_TTL_SECONDS)
    except Exception:
        if not _warned_no_redis:
            _warned_no_redis = True
            logger.warning("compliance_scan_lock_unavailable", exc_info=True)
        run_async(_run_compliance_scan(client_id))
        return

    if not acquired:
        try:
            r.set(rerun_key, "1", ex=SCAN_RERUN_TTL_SECONDS)
        except Exception:
            logger.warning("compliance_scan_rerun_flag_failed", client_id=client_id)
        logger.info("compliance_scan_coalesced", client_id=client_id)
        return

    try:
        run_async(_run_compliance_scan(client_id))
    except Exception as exc:
        if not _is_integrity_error(exc):
            raise
        # A concurrent writer got the same alert in first. Retrying blindly
        # would just collide again; a fresh scan after this one is enough.
        # Bounded: a conflict that is not a race (it recurs on every scan)
        # must not turn into a rescan every few seconds forever.
        conflicts = _count_conflict(r, client_id)
        if conflicts > SCAN_MAX_CONFLICT_RERUNS:
            logger.error(
                "compliance_scan_integrity_conflict_repeating",
                client_id=client_id,
                error=type(exc).__name__,
                conflicts=conflicts,
            )
        else:
            logger.warning(
                "compliance_scan_integrity_conflict_rerun",
                client_id=client_id,
                error=type(exc).__name__,
                conflicts=conflicts,
            )
            try:
                r.set(rerun_key, "1", ex=SCAN_RERUN_TTL_SECONDS)
            except Exception:
                logger.warning("compliance_scan_rerun_flag_failed", client_id=client_id)
    finally:
        _release_and_rerun(r, lock_key, rerun_key, token, client_id)


def _scan_redis():
    """A sync Redis client, or ``None`` (fail open) when there is none."""
    global _warned_no_redis
    try:
        from src.settings.settings import get_settings

        url = get_settings().REDIS_URL
        if not url:
            return None
        import redis

        return redis.from_url(url)
    except Exception:
        if not _warned_no_redis:
            _warned_no_redis = True
            logger.warning("compliance_scan_lock_unavailable", exc_info=True)
        return None


def _count_conflict(r, client_id: int) -> int:
    """Count this conflict for the carrier; 0 when Redis cannot say."""
    key = SCAN_CONFLICT_KEY.format(client_id=client_id)
    try:
        count = int(r.incr(key))
        if count == 1:
            r.expire(key, SCAN_RERUN_TTL_SECONDS)
        return count
    except Exception:
        return 0


def _is_integrity_error(exc: BaseException) -> bool:
    from sqlalchemy.exc import IntegrityError

    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, IntegrityError) or type(cur).__name__ in (
            "UniqueViolationError",
            "IntegrityError",
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _release_and_rerun(r, lock_key, rerun_key, token, client_id) -> None:
    """Release our lock (only if still ours), then enqueue one follow-up."""
    try:
        r.eval(_RELEASE_LUA, 1, lock_key, token)
    except Exception:
        logger.debug("compliance_scan_lock_release_failed", exc_info=True)
    try:
        # DEL returns how many keys it removed: exactly one releaser wins.
        if r.delete(rerun_key):
            run_compliance_scan.apply_async(args=[client_id], countdown=5)
            logger.info("compliance_scan_rerun_enqueued", client_id=client_id)
    except Exception:
        logger.warning("compliance_scan_rerun_enqueue_failed", client_id=client_id)


async def _run_compliance_scan(client_id: int):
    from fleetmule_core.services import compliance_service

    async with get_async_db() as db:
        logger.info("compliance_scan_bg_start", client_id=client_id)
        result = await compliance_service.generate_client_alerts(client_id, db)
        await db.commit()
        logger.info("compliance_scan_bg_complete", client_id=client_id, result=result)


@app.task(
    name="src.workers.tasks.driver_post_save.relink_fmcsa_inspections",
    soft_time_limit=30,
    time_limit=60,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=120,
    retry_jitter=True,
    max_retries=2,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def relink_fmcsa_inspections(client_id: int):
    """Re-link FMCSA inspections by CDL in the background."""
    run_async(_relink_fmcsa_inspections(client_id))


async def _relink_fmcsa_inspections(client_id: int):
    from fleetmule_core.services import fleet_service

    async with get_async_db() as db:
        logger.info("inspection_relink_bg_start", client_id=client_id)
        result = await fleet_service.link_inspections_for_client(
            db, client_id=client_id
        )
        await db.commit()
        logger.info("inspection_relink_bg_complete", client_id=client_id, result=result)
