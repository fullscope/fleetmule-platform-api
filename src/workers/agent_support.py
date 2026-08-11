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
    """Build the per-run ``FallbackModel``: smart model first, chain fallback.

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
    from pydantic_ai.models.fallback import FallbackModel  # noqa: PLC0415

    chain = build_chat_model_chain()

    # Every leg the FallbackModel might fall through from must also appear in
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
        return FallbackModel(smart, chain, fallback_on=fallback_on)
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
