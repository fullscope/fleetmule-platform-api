from __future__ import annotations

import json
from typing import Annotated, Any

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode

#: What one web chat turn may carry. ONE source for every layer that enforces
#: it: the ``/stream`` request body (file count), the route's offer builder (bytes
#: per file) and the agents package's file-reading caps (``configure_agents``), so
#: a file the browser accepts is never refused further in. The browser's own
#: limits (``attachments.ts``) are the same two numbers.
CHAT_MAX_FILES_PER_TURN = 10
CHAT_MAX_FILE_BYTES = 25 * 1024 * 1024


class ChatSettings(BaseSettings):
    """Settings for the web chat / AI assistant feature.

    Agent/model configuration (model chains, thinking budgets, API keys) is
    consolidated into a single JSON env var ``APP_AGENTS_CONFIG``.  Fields on
    this class that are NOT inside the JSON blob are UI/API-level concerns
    (feature flag, allowed models, history limits, retry policy).
    """

    # ── Feature flag ─────────────────────────────────────────────────────
    CHAT_ENABLED: bool = False

    # ── Molly Autopilot (inbound-message triage) ─────────────────────────
    # Platform master switch, separate from the per-carrier ``enabled`` and
    # ``claim_autopilot_enabled`` columns. Those two govern what Molly is
    # allowed to *do*; this one governs whether she reads at all.
    #
    # Needed because reading is not free. Classification is a Gemini call and a
    # metered ``uc_autopilot_triage`` usage row per inbound message, on every
    # carrier, from the moment the code deploys — while the per-carrier
    # switches only gate the actions further downstream. Without this flag a
    # deploy silently bills every carrier for a feature none of them enabled.
    #
    # Defaults False so it fails closed: an environment that never sets
    # ``APP_AUTOPILOT_ENABLED`` runs no classification and spends nothing.
    # Turning it on means adding the var to the ECS task's env — the Pydantic
    # default is what runs otherwise.
    AUTOPILOT_ENABLED: bool = False

    # Which carriers Molly may read at all, on top of the platform switch above
    # and the carrier's own ``CarrierAutopilotConfig.enabled``. All three must
    # say yes; ``services/autopilot/pilot.py`` owns the question and the reason
    # each switch exists.
    #
    # Empty means **no carrier**, which is what makes it fail closed: an
    # environment that never sets it spends nothing however many carriers flip
    # their own switch. Accepts a JSON array or a comma-separated string, since
    # what an ECS task definition carries is usually the latter.
    AUTOPILOT_CARRIER_ALLOWLIST: Annotated[set[int], NoDecode] = Field(
        default_factory=set
    )

    # Which allowlisted carriers Molly may *act* on. Everyone else in the
    # allowlist is in shadow mode: classify, record the classification, record
    # an ``AutopilotActionEvent(status="suggested")`` saying what she would have
    # done, and stop — whatever the ladder says.
    #
    # Empty means **no carrier acts**, in the same direction as the allowlist
    # and for the same reason: being named once buys a read, acting has to be
    # asked for separately, so a carrier added to the pilot and forgotten here
    # stays in shadow. Naming a carrier here without allowlisting it does
    # nothing — this widens what follows a read, it never authorises one.
    AUTOPILOT_LIVE_CARRIERS: Annotated[set[int], NoDecode] = Field(default_factory=set)

    @field_validator(
        "AUTOPILOT_CARRIER_ALLOWLIST", "AUTOPILOT_LIVE_CARRIERS", mode="before"
    )
    @classmethod
    def _parse_carrier_ids(cls, value: Any) -> Any:
        """Accept ``62,17`` as well as ``[62, 17]``.

        Pydantic parses a ``set[int]`` from JSON only, and an operator setting
        an ECS environment variable writes the comma form. Without this, the
        deploy that turns the pilot on refuses to boot over a value that reads
        as perfectly ordinary — at exactly the moment somebody is enabling a
        carrier for the first time.

        ``NoDecode`` on the annotation is the half that makes this reachable:
        the env source decodes JSON for a complex type *before* any validator
        runs, so without it a comma-separated value raises ``SettingsError``
        out of the source and this function never sees the string.

        ``none`` (any case, trimmed) parses to the empty set, like a blank value.

        An entry that is not an integer fails the boot rather than being
        dropped. Skipping it would quietly shrink the allowlist — a carrier out
        of the pilot, with a log line as the only evidence — and a refusal at
        startup is read by the person who just typed the value.
        """
        if not isinstance(value, str):
            return value
        text = value.strip()
        # ``none`` is the inert sentinel: SSM cannot store an empty string, so
        # the terraform-wired parameter carries ``none`` until a human names a
        # carrier (P4R-14). It means exactly what empty means - no carrier.
        if not text or text.lower() == "none":
            return set()
        if text.startswith("["):
            # ``NoDecode`` turned the source's JSON handling off for this
            # field, so the bracket form is this function's job too.
            return json.loads(text)
        return {part.strip() for part in text.split(",") if part.strip()}

    # ── UI model picker ──────────────────────────────────────────────────
    CHAT_ALLOWED_MODELS: list[str] = Field(
        default=[
            "anthropic:claude-opus-4-5",
            "anthropic:claude-sonnet-4-5",
            "anthropic:claude-haiku-4-5",
            "google-gla:gemini-2.5-pro",
            "google-gla:gemini-2.5-flash",
            "openai:gpt-5",
            "openai:o3",
            "openai:o4-mini",
        ]
    )
    CHAT_DEFAULT_MODEL: str = "anthropic:claude-sonnet-4-5"

    # ── History limits ───────────────────────────────────────────────────
    # Counts model messages (every tool round is two), not text rows: 60 keeps
    # a tool-heavy conversation about as deep as 20 text rows were; the token
    # cap below is the real bound.
    CHAT_MAX_HISTORY_MESSAGES: int = 60
    CHAT_MAX_HISTORY_TOKENS: int = 16000

    # ── File-attachment extraction budgets ────────────────────────────────
    # Extracted-text size at which the pipeline hands off to the summarizer
    # instead of passing the full text through to the model. ~10K tokens by
    # default — small/medium files keep full fidelity, only truly large
    # ones get compressed.
    CHAT_EXTRACT_BUDGET_CHARS: int = Field(default=40000, ge=1000, le=1_000_000)
    # Soft ceiling the summarizer aims for on the compressed output.
    CHAT_SUMMARY_TARGET_CHARS: int = Field(default=4000, ge=500, le=50_000)

    # ── Turn budget for Molly web chat ───────────────────────────────────
    # Whole-turn time budget handed to the facade as ``ChatRequest.budget_seconds``.
    # Without it a web turn had no clock at all (a QA turn ran 406 s behind two
    # stalled model streams). With it ``turn_deadline`` lends each model leg a
    # shorter wall clock, a spent turn ends in the facade's tagged ``Failed`` /
    # wrap-up path, and the run claim is released. 300 s is above an ordinary
    # tool-heavy turn (tens of seconds, a few minutes for a long export) and
    # below the point a person has given up and reloaded. In-code default: no
    # env change needed in production.
    CHAT_TURN_BUDGET_SECONDS: float = Field(default=300.0, gt=0, le=1800.0)

    # ── Retry policy for Molly web chat ────────────────────────────────
    # The fallback chain itself is sourced from AgentsConfig.orchestrator_models
    # (APP_AGENTS_CONFIG). Each leg is attempted up to CHAT_PER_MODEL_RETRIES
    # times (with exponential backoff) before the chain moves to the next leg;
    # fleetmule-agents applies it (src/agents_setup.py maps it onto
    # AgentsConfig.model_leg_retries) and decides what is worth retrying.
    CHAT_PER_MODEL_RETRIES: int = Field(default=3, ge=1, le=10)
    CHAT_RETRY_BACKOFF_MS: float = Field(default=200.0, ge=0.0, le=5000.0)

    #: Run the hourly Molly digest pass. Off, no digest is built or sent,
    #: whatever anyone's preferences say; on, everyone who may approve Molly's
    #: requests gets one daily unless they chose otherwise, by email as well as
    #: in the app.
    AGENT_DIGESTS_ENABLED: bool = False
    #: Rewrite each Molly digest into a few sentences with the orchestrator's
    #: model chain before it is sent. Off, the digest's own list goes out; on, a rewrite the
    #: unattended output guard refuses, or a carrier out of credit, still gets
    #: the list. The rewrite is routed to APP_AGENT_QUEUE_NAME, so turn this on
    #: where a worker consumes that queue.
    DIGEST_LLM_POLISH: bool = False

    # ── LLM provider API keys ────────────────────────────────────────────
    # Kept as individual fields so secrets managers can inject them as
    # separate env vars.  Also accepted inside AGENTS_CONFIG JSON.
    GOOGLE_API_KEY: SecretStr | None = None
    ANTHROPIC_API_KEY: SecretStr | None = None
    OPENAI_API_KEY: SecretStr | None = None
    DEEPSEEK_API_KEY: SecretStr | None = None

    # ── Observability (Pydantic Logfire) ─────────────────────────────────
    # LOGFIRE_ENABLED turns on pydantic-ai tracing in fleetmule-agents for
    # both the API process and Celery workers.  LOGFIRE_TOKEN ships spans to
    # Logfire cloud; enabled without a token exports via the OTel SDK's
    # OTEL_EXPORTER_OTLP_ENDPOINT instead.  LOGFIRE_INCLUDE_CONTENT=false
    # strips prompts / completions / tool args from spans (PII redaction).
    # Also accepted inside AGENTS_CONFIG JSON (JSON keys take precedence).
    LOGFIRE_ENABLED: bool = False
    LOGFIRE_TOKEN: SecretStr | None = None
    LOGFIRE_INCLUDE_CONTENT: bool = True

    # ── Logfire managed variables (MV-01) ────────────────────────────────
    # Live model chain + managed evolved-guidance prompt, edited in the Logfire
    # UI. Off = no Logfire variable calls. The key needs project:read_variables.
    # Mapped onto AgentsConfig by ``agents_setup``; the same keys are also
    # accepted inside AGENTS_CONFIG JSON (these dedicated settings win).
    MANAGED_VARIABLES_ENABLED: bool = False
    LOGFIRE_VARIABLES_API_KEY: SecretStr | None = None
    MANAGED_VARIABLES_LABEL: str | None = None

    # ── Consolidated agent/model configuration ───────────────────────────
    # Single JSON env var for all agent/model settings.  Fields map 1:1
    # to ``fleetmule_agents.AgentsConfig``.  Example:
    #
    #   APP_AGENTS_CONFIG='{"orchestrator_models":["openai:gpt-5"],...}'
    #
    # When set, the individual API key fields above are merged as fallbacks
    # (JSON keys take precedence).  Computed fields (dev_mode, api_base_url,
    # redis_url) are auto-filled from other settings when not present in
    # the JSON.
    AGENTS_CONFIG: dict[str, Any] | None = None
