from datetime import datetime
from typing import Literal

from fleetmule_core.constants.application_sections import (
    InvalidApplicationSectionsError,
    normalize_for_storage,
)
from fleetmule_core.models.carrier import AuthorityStatus
from fleetmule_core.schemas.permit_auto_enroll import (  # noqa: F401
    PermitAutoEnrollSettings,
)
from fleetmule_core.schemas.pipeline import (
    VALID_STEP_IDS,
    AutoAdvanceConfig,
    HiringPipelineStepConfig,
)
from fleetmule_core.schemas.winter_chains import WinterChainsSettings  # noqa: F401
from fleetmule_core.services import assistant_settings as _assistant_settings
from fleetmule_core.services.assistant_settings import (
    DEFAULT_ALERT_NUDGE_ENABLED,
    DEFAULT_PROACTIVE_FOLLOWUPS_ENABLED,
)
from pydantic import ConfigDict, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema
from sqlmodel import Field, SQLModel

# ``telegram_bot_settings`` arrives in a ``fleetmule-core`` release later than
# the pin this ships against, and this module sits on the router import chain
# (``api.py`` → ``carriers.py`` → here), so a bare import would take the API
# process down on start for the length of that window.
#
# The literal is the one restatement the window forces. It is what
# ``admin_service.resolve_group`` has applied since core v0.66.1 and what core's
# constant carries, so nothing moves when the pin does — and the settings-read
# integration tests run against it today, at this pin, so a wrong literal is
# caught now rather than after the bump. The unit test that compares the two
# constants cannot help here: it needs the import to succeed.
#
# ``ModuleNotFoundError`` and not ``ImportError``: a module that is there and
# fails to import is a broken release, and must not be quietly defaulted.
#
# Delete the guard when the pin moves, leaving the plain import. Grepping
# ``telegram_bot_settings`` in this repo finds it and the one other shim it
# ships with, in ``api/v1/endpoints/carriers.py``.
try:
    from fleetmule_core.services.telegram_bot_settings import (
        DEFAULT_READ_ALL_MESSAGES,
    )
except ModuleNotFoundError:
    DEFAULT_READ_ALL_MESSAGES = True

# The engagement scale (ENG-1160) arrives in a core release later still, into a
# module the pin already has — so ``ImportError``, the name is what is missing.
# Same literals as core; ``_resolve_telegram_bot_settings`` in
# ``api/v1/endpoints/carriers.py`` is the other half of this shim.
try:
    from fleetmule_core.services.telegram_bot_settings import (
        DEFAULT_ENGAGEMENT_LEVEL,
        MAX_ENGAGEMENT_LEVEL,
        MIN_ENGAGEMENT_LEVEL,
    )
except ImportError:
    MIN_ENGAGEMENT_LEVEL = 0
    MAX_ENGAGEMENT_LEVEL = 5
    DEFAULT_ENGAGEMENT_LEVEL = MAX_ENGAGEMENT_LEVEL


class ClientCreate(SQLModel):
    name: str
    usdot_number: str
    mc_number: str | None = None
    address: str | None = None
    city: str | None = None
    state: str | None = None
    zip_code: str | None = None
    phone: str | None = Field(default=None, max_length=32)
    authority_status: AuthorityStatus = AuthorityStatus.active


class ClientUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    usdot_number: str | None = None
    mc_number: str | None = None
    address: str | None = None
    city: str | None = None
    state: str | None = None
    zip_code: str | None = None
    phone: str | None = Field(default=None, max_length=32)
    authority_status: AuthorityStatus | None = None
    driver_count: int | None = None
    vehicle_count: int | None = None


class ClientRead(SQLModel):
    id: int
    name: str
    usdot_number: str
    mc_number: str | None = None
    address: str | None = None
    city: str | None = None
    state: str | None = None
    zip_code: str | None = None
    phone: str | None = None
    authority_status: AuthorityStatus
    driver_count: int
    vehicle_count: int
    active_driver_count: int = 0
    active_vehicle_count: int = 0
    client_since_date: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    settings: dict | None = None


class RequiredDocumentsSettings(SQLModel):
    """Per-entity-type required document type lists."""

    #: A candidate is a driver, so this list is theirs too (ENG-947).
    driver: list[str] | None = None
    #: Deprecated input alias, accepted for one release and never stored or
    #: returned: ``update_carrier_settings`` merges it into ``driver``, which
    #: is what a client built when candidates had their own list still sends
    #: next to it.
    candidate: SkipJsonSchema[list[str] | None] = Field(default=None, exclude=True)
    vehicle: list[str] | None = None
    truck: list[str] | None = None
    trailer: list[str] | None = None
    global_driver: list[str] | None = None
    global_vehicle: list[str] | None = None
    carrier: list[str] | None = None

    @field_validator(
        "driver",
        "candidate",
        "vehicle",
        "truck",
        "trailer",
        "global_driver",
        "global_vehicle",
        "carrier",
        mode="before",
    )
    @classmethod
    def deduplicate_and_strip(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return v
        seen: set[str] = set()
        result: list[str] = []
        for item in v:
            stripped = item.strip()
            if stripped and stripped not in seen:
                seen.add(stripped)
                result.append(stripped)
        return result


class TelegramBotSettings(SQLModel):
    """Per-client Telegram bot behavior settings."""

    # Sourced from ``fleetmule-core`` rather than restated. It said ``False``
    # while ``admin_service.resolve_group`` — what the bot reads on every group
    # message — said ``True``, so the settings page showed the switch off while
    # Molly was answering in a carrier's groups unprompted, and the only way to
    # turn it off was to turn it on and off again (ENG-870).
    #
    # Once the pin carries core's resolver the settings response stops reaching
    # this default, and what still reads it is the OpenAPI schema — the
    # published answer to "what does absent mean" for every API caller, Molly
    # included, through the agent tool manifest.
    #
    # It does not decide what a PATCH stores. ``ClientSettingsUpdate`` dumps
    # with ``exclude_unset``, and pydantic propagates that into this block, so
    # ``{"telegram_bot": {}}`` stores an empty block — which resolves back to
    # this value anyway.
    read_all_messages: bool = DEFAULT_READ_ALL_MESSAGES
    # How readily Molly answers group messages that do not address her, 0-5
    # (ENG-1160). It replaced ``read_all_messages`` as the setting; the switch
    # stays in the contract as ``engagement_level > 0`` for the callers that
    # still read or send it, and the settings PATCH keeps the two in step.
    engagement_level: int = Field(
        default=DEFAULT_ENGAGEMENT_LEVEL,
        ge=MIN_ENGAGEMENT_LEVEL,
        le=MAX_ENGAGEMENT_LEVEL,
    )


class AssistantSettings(SQLModel):
    """Per-carrier assistant (Molly) behavior settings.

    Carrier-wide and surface-independent: a change here applies to every
    member of the carrier, wherever they talk to the assistant.
    """

    alert_nudge_enabled: bool = DEFAULT_ALERT_NUDGE_ENABLED
    proactive_followups_enabled: bool = DEFAULT_PROACTIVE_FOLLOWUPS_ENABLED

    # Every field a caller may set has to be declared here. The update schemas
    # in this repo carry ``extra="ignore"``, so an undeclared key is dropped in
    # silence: the PATCH answers 200, the UI re-reads the value it just sent
    # and finds it unchanged, and the gate it feeds stays shut for ever. The
    # default matches ``fleetmule-core``'s rather than restating it, so "what
    # does a carrier that never touched this get" has one answer.
    #
    # Read with ``getattr`` because this module is on the router import chain —
    # ``api.py`` → ``carriers.py`` → here — and the constant arrives in a
    # ``fleetmule-core`` release later than the pin this ships against. A bare
    # ``from ... import`` would take the whole API process down on start for
    # the length of that window, and would do it *above* the deliberate
    # ``ModuleNotFoundError`` guard in ``carriers.py``, in a module that guard
    # cannot be reached without importing. ``False`` is the same answer core
    # gives once it lands, so nothing changes when the pin moves.
    event_agents_enabled: bool = getattr(
        _assistant_settings, "DEFAULT_EVENT_AGENTS_ENABLED", False
    )

    # P4R-03: the single gate for "owned work" (assigned agent tasks, the
    # blocked-candidate sync and the flagged-screening task). It was read by
    # core but never declared here, so a PATCH carrying it answered 200 and
    # dropped it — no carrier could ever turn it on. Same ``getattr`` pattern,
    # same ``False`` default as core's constant.
    agent_tasks_enabled: bool = getattr(
        _assistant_settings, "DEFAULT_AGENT_TASKS_ENABLED", False
    )


class InsuranceNotificationSettings(SQLModel):
    """Per-carrier insurance notification configuration."""

    trigger_point: Literal["after_mvr", "after_cdl"] = "after_mvr"
    requirement_level: Literal["required", "optional", "disabled"] = "optional"
    auto_send: bool = False
    include_mvr_report: bool = True
    include_cdl_info: bool = True
    custom_message: str | None = Field(default=None, max_length=2000)


class DefaultProvidersSettings(SQLModel):
    """Per-carrier default vendors for multi-provider screening services.

    ``"disabled"`` means the carrier does not run that screening through
    Fleetmule at all; every ordering endpoint for it returns an error.
    """

    mvr: Literal["tazworks", "quest", "accusource", "starpoint", "disabled"] = (
        "tazworks"
    )
    drug_test: Literal["medstop", "quest", "accusource", "i3screen", "disabled"] = (
        "medstop"
    )


class DefaultProvidersUpdate(SQLModel):
    """Partial update for screening provider defaults (unset fields ignored)."""

    model_config = ConfigDict(extra="ignore")
    mvr: Literal["tazworks", "quest", "accusource", "starpoint", "disabled"] | None = (
        None
    )
    drug_test: (
        Literal["medstop", "quest", "accusource", "i3screen", "disabled"] | None
    ) = None


class HiringPipelineSettings(SQLModel):
    """Per-carrier hiring pipeline configuration for the settings API.

    Re-exports the core schema fields so the API can read/write
    the pipeline config within Carrier.settings["hiring_pipeline"].
    """

    steps: list[HiringPipelineStepConfig] | None = None
    enforce_order: bool = True
    auto_advance: AutoAdvanceConfig | None = None

    @field_validator("steps")
    @classmethod
    def validate_steps(
        cls,
        v: list[HiringPipelineStepConfig] | None,
    ) -> list[HiringPipelineStepConfig] | None:
        if v is None:
            return v
        ids = [s.id for s in v]
        for step_id in ids:
            if step_id not in VALID_STEP_IDS:
                raise ValueError(f"Unknown pipeline step ID: {step_id}")
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate step IDs in pipeline config")
        positions = [s.position for s in v]
        if len(positions) != len(set(positions)):
            raise ValueError("Duplicate step positions in pipeline config")
        return v


class ApplicationSectionConfig(SQLModel):
    """One section of the driver application, as a carrier saves it."""

    id: str
    enabled: bool = True
    position: int = 0


class ApplicationSectionsSettings(SQLModel):
    """The driver application's sections as this carrier asks them —
    ``Carrier.settings["application_sections"]``, see core's
    ``constants.application_sections``."""

    sections: list[ApplicationSectionConfig]

    @field_validator("sections")
    @classmethod
    def validate_sections(
        cls, v: list[ApplicationSectionConfig]
    ) -> list[ApplicationSectionConfig]:
        try:
            normalize_for_storage([s.model_dump() for s in v])
        except InvalidApplicationSectionsError as exc:
            raise ValueError(str(exc)) from None
        return v


class ApplicationSectionRead(ApplicationSectionConfig):
    label: str
    #: Required of every application; cannot be switched off.
    locked: bool


class ApplicationSectionsRead(SQLModel):
    """Every section, in this carrier's order — the default when unset."""

    sections: list[ApplicationSectionRead]


_VALID_HIRING_STEP_IDS = {
    "cdl_review",
    "mvr",
    "clearinghouse",
    "psp",
    "insurance_notification",
}


class DriverScoreWeights(SQLModel):
    """Per-carrier driver score weight configuration.

    Weights must sum to 100.  Defaults reflect Akbar's spec: 60/10/10/20.
    The ``roadside`` weight is new in F2 — existing carrier settings that
    omit it default to 0, preserving backward compatibility.  When migrating
    existing carriers, set ``roadside=20`` and reduce the others accordingly.

    Backward-compatibility note
    ---------------------------
    Old stored configs (pre-F2) contain only samsara/mvr/psp weights and
    do NOT include ``roadside_weight``.  Loading such a dict with the F2
    default of ``roadside_weight=20`` would break the ``validate_weights_sum``
    check (sum would be 120 for a 70/15/15 split).  The ``before`` validator
    below detects this case and backfills ``roadside_weight=0`` so that the
    existing sum is preserved.  Brand-new carriers that omit the entire
    ``driver_score_weights`` key get the new defaults (60/10/10/20) via field
    defaults.
    """

    samsara_weight: int = Field(default=60, ge=0, le=100)
    mvr_weight: int = Field(default=10, ge=0, le=100)
    psp_weight: int = Field(default=10, ge=0, le=100)
    roadside_weight: int = Field(default=20, ge=0, le=100)

    @model_validator(mode="before")
    @classmethod
    def backfill_roadside_weight(cls, values: object) -> object:
        """Backfill roadside_weight=0 for legacy 3-weight stored configs.

        When the input is a dict that includes at least one of the other weight
        keys (samsara_weight / mvr_weight / psp_weight) but omits
        ``roadside_weight``, inject 0.  This preserves the stored sum for
        existing carriers and prevents validate_weights_sum from raising.

        When no weight keys are present (e.g. constructing with no args),
        the field defaults kick in normally (60/10/10/20).
        """
        if not isinstance(values, dict):
            return values
        other_weight_keys = {"samsara_weight", "mvr_weight", "psp_weight"}
        if other_weight_keys & values.keys() and "roadside_weight" not in values:
            values = dict(values)
            values["roadside_weight"] = 0
        return values

    @model_validator(mode="after")
    def validate_weights_sum(self) -> "DriverScoreWeights":
        total = (
            self.samsara_weight
            + self.mvr_weight
            + self.psp_weight
            + self.roadside_weight
        )
        if total != 100:
            raise ValueError(f"Weights must sum to 100 (got {total})")
        return self


class ClientSettingsRead(SQLModel):
    """Response schema for client settings."""

    required_documents: RequiredDocumentsSettings | None = None
    telegram_bot: TelegramBotSettings | None = None
    hiring_pipeline: HiringPipelineSettings | None = None
    hiring_requirements: dict[str, str] | None = None
    insurance_notification: InsuranceNotificationSettings | None = None
    driver_score_weights: DriverScoreWeights | None = None
    default_providers: DefaultProvidersSettings | None = None
    assistant: AssistantSettings | None = None
    winter_chains: WinterChainsSettings | None = None
    permit_auto_enroll: PermitAutoEnrollSettings | None = None
    application_sections: ApplicationSectionsRead | None = None


class ClientSettingsUpdate(SQLModel):
    """Partial update schema for client settings."""

    # ``extra="ignore"`` is deliberate for everything except one key. This route
    # carries an ``agent:settings`` tag, so Molly can call it, and silently
    # dropping an unrecognised block is the right default for a settings body a
    # UI assembles — but it is exactly wrong for ``agent``: a model that composed
    # ``{"agent": {"autonomy": {...}}}`` would get a 200 and a response showing
    # the settings unchanged, and would reasonably report the change as made.
    #
    # The autonomy policy is a table of its own behind an untagged write router
    # precisely so the governed agent cannot rewrite it. Refusing the key is the
    # other half of that: 422 says the request did nothing, where "ignored" is
    # indistinguishable from success. This lives in a comment because OpenAPI
    # publishes the docstring with an agent-tagged route.
    model_config = ConfigDict(extra="ignore")
    required_documents: RequiredDocumentsSettings | None = None
    telegram_bot: TelegramBotSettings | None = None
    hiring_pipeline: HiringPipelineSettings | None = None
    hiring_requirements: dict[str, str] | None = None
    insurance_notification: InsuranceNotificationSettings | None = None
    driver_score_weights: DriverScoreWeights | None = None
    default_providers: DefaultProvidersUpdate | None = None
    assistant: AssistantSettings | None = None
    #: Whole-block replace (like ``insurance_notification``) — the UI always
    #: sends the complete winter-chains config it just rendered.
    winter_chains: WinterChainsSettings | None = None
    #: Whole-block replace, same as ``winter_chains``. Absent leaves the stored
    #: block untouched; ``null`` clears it, which resolves back to disabled.
    permit_auto_enroll: PermitAutoEnrollSettings | None = None
    #: Whole-block replace; ``null`` clears it, back to every section on.
    application_sections: ApplicationSectionsSettings | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_agent_block(cls, data):
        """Refuse an ``agent`` key outright rather than ignoring it.

        Checked in ``before`` mode because ``extra="ignore"`` has already
        discarded the key by the time an ``after`` validator runs — the value
        under test is gone, and the validator would pass on every request.
        """
        if isinstance(data, dict) and "agent" in data:
            # Molly reads this message and may repeat it, so it says who can
            # make the change and names no route.
            raise ValueError(
                "Molly's autonomy policy is not part of carrier settings and "
                "cannot be changed here. Someone with permission to manage her "
                "settings, usually the owner or an admin, can change it; Molly "
                "cannot."
            )
        return data

    @field_validator("hiring_requirements")
    @classmethod
    def validate_hiring_requirements(
        cls,
        v: dict[str, str] | None,
    ) -> dict[str, str] | None:
        if v is None:
            return v
        invalid_keys = set(v.keys()) - _VALID_HIRING_STEP_IDS
        if invalid_keys:
            raise ValueError(
                f"Invalid hiring requirement step IDs: {sorted(invalid_keys)}. "
                f"Must be one of: {sorted(_VALID_HIRING_STEP_IDS)}"
            )
        for step_id, text in v.items():
            if len(text) > 5000:
                raise ValueError(
                    f"Hiring requirement for step '{step_id}' exceeds 5000 characters"
                )
        return v
