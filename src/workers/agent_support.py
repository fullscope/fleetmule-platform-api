"""Shared worker-side bootstrapping for headless Molly runs.

Celery workers never run the FastAPI lifespan, so anything the app normally
wires at startup — the ``fleetmule_agents`` configuration, the chat model
chain — has to be established inside the task. Both unattended runners (the
scheduled cron agent and ad-hoc background tasks) need exactly that, so it
lives here rather than in whichever task module happened to need it first.
"""

import asyncio

import structlog

logger = structlog.get_logger()


class WorkerAgentsUnavailable(RuntimeError):
    """Raised when ``fleetmule_agents`` cannot be configured in this worker.

    The message is operator-facing: it names the settings to check, and
    callers surface it on the run record rather than to an end user.
    """


def ensure_worker_agents_configured() -> None:
    """Configure ``fleetmule_agents`` in this worker process if not already done.

    Deliberately lazy rather than hooked onto ``worker_process_init``: a
    worker that never runs an agent task never pays the configuration cost,
    and paying it once on first use is irrelevant next to a full agent run.

    Raises:
        WorkerAgentsUnavailable: configuration failed (missing API keys,
            chat disabled) — the run cannot proceed.
    """
    from src.agents_setup import (  # noqa: PLC0415
        configure_agents,
        is_agents_configured,
    )

    if is_agents_configured():
        return
    if not configure_agents():
        raise WorkerAgentsUnavailable(
            "AI agents not configured on worker — check APP_CHAT_ENABLED / "
            "APP_AGENTS_CONFIG"
        )


def build_unattended_run_model(model_spec: str):
    """Build the per-run chain: smart model first, the shared chain behind it.

    ``chain`` is built fresh via ``build_chat_model_chain()`` (NOT the
    ``lru_cache``-memoised ``get_chat_model_chain()`` accessor) because this
    coroutine may run inside a freshly-created event loop per Celery task —
    reusing a cached chain built on a different (possibly closed) loop would
    strand its httpx clients.

    Falls back to the chain alone (no smart leg) if the smart model fails to
    build (missing API key, bad spec, etc.) — a degraded run beats no run.
    """
    import httpx  # noqa: PLC0415
    from fleetmule_agents.core.config import _current_config  # noqa: PLC0415
    from fleetmule_agents.core.model_factory import (  # noqa: PLC0415
        _build_single_model,
    )
    from fleetmule_core.services.chat.empty_aware_fallback import (  # noqa: PLC0415
        EmptyAwareFallbackModel,
    )
    from fleetmule_core.services.chat.model_chain import (  # noqa: PLC0415
        build_chat_model_chain,
    )
    from fleetmule_core.services.chat.retrying_model import (  # noqa: PLC0415
        RetryingModel,
    )
    from fleetmule_core.settings import (
        get_settings as get_core_settings,  # noqa: PLC0415
    )
    from pydantic_ai.exceptions import (  # noqa: PLC0415
        ModelAPIError,
        UnexpectedModelBehavior,
    )

    chain = build_chat_model_chain()

    # Every leg the chain might fall through from must also appear in
    # RetryingModel's own retry set — keep in sync with
    # fleetmule_core.services.chat.model_chain.build_chat_model_chain().
    fallback_on = (
        ModelAPIError,
        UnexpectedModelBehavior,
        asyncio.TimeoutError,
        httpx.TimeoutException,
        httpx.ConnectError,
        httpx.RemoteProtocolError,
    )

    try:
        core_settings = get_core_settings()
        smart = RetryingModel(
            _build_single_model(_current_config(), "orchestrator", model_spec),
            # Same retry knobs as the chain legs (see build_chat_model_chain)
            # so the smart leg isn't quietly less resilient than the fallback.
            max_attempts=core_settings.CHAT_PER_MODEL_RETRIES,
            backoff_ms=core_settings.CHAT_RETRY_BACKOFF_MS,
        )
        # ``fallback_on`` above covers exceptions only, and the smart leg can
        # also fail by *returning*: a content filter comes back as an empty
        # response carrying ``finish_reason="content_filter"``, which a plain
        # ``FallbackModel`` accepts as a success and hands to the agent graph
        # to die on, with the chain behind it untried (ENG-793).
        # ``EmptyAwareFallbackModel`` is the class the inner chain is already
        # built from, and which legs it passes over is its rule, not ours.
        #
        # Two things change here, on different schedules.  The refusal skip
        # waits on the fleetmule-core pin, whose rule still keeps a refused
        # leg today.  The zero-part skip is live now, and is not a no-op: such
        # a response used to reach the agent graph, whose empty-response
        # recovery resubmitted through this same chain and so gave the smart
        # model another go.  It is now passed over instead — ``RetryingModel``
        # does not retry an empty response — and the rest of the run completes
        # on the chain's cheaper model, with ``chat_chain_leg_empty_response``
        # the only trace.  For an unattended run that is the trade we want: a
        # degraded answer beats a dead turn nobody is watching.
        #
        # Either way the last leg — ``chain`` — is never skipped, so its own
        # error still reaches the caller.
        return EmptyAwareFallbackModel(smart, chain, fallback_on=fallback_on)
    except Exception:
        logger.warning(
            "unattended_smart_model_build_failed",
            model_spec=model_spec,
            exc_info=True,
        )
        return chain


def build_enforce_model():
    """Build a single-leg model from the first usable ``enforce`` profile spec.

    Built fresh for the same reason as the run model above: the package-level
    model cache may hand back a model whose HTTP clients are bound to a loop
    that is already closed. Returns ``None`` when no spec builds, leaving the
    caller to fall back to the package default.
    """
    from fleetmule_agents.core.config import _current_config  # noqa: PLC0415
    from fleetmule_agents.core.model_factory import (  # noqa: PLC0415
        _build_single_model,
    )

    cfg = _current_config()
    for spec in cfg.enforce_models:
        try:
            return _build_single_model(cfg, "enforce", spec)
        except Exception:
            logger.warning("enforce_model_leg_skipped", spec=spec, exc_info=True)
    return None
