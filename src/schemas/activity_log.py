from datetime import datetime

from fleetmule_core.services import audit_service
from pydantic import ConfigDict, ValidationInfo, model_validator
from sqlmodel import SQLModel

#: The actor name Molly's entries carry: ``audit_service.record_agent`` writes
#: it, and the task sweeps write the same name. Looked up rather than imported,
#: like ``users.is_service``: both arrive with the fleetmule-core release that
#: gave her entries of her own, and on a core without them no entry is hers.
_AGENT_ACTOR_NAME: str | None = getattr(audit_service, "AGENT_ACTOR_NAME", None)


class ActivityLogRead(SQLModel):
    """Single audit log entry for the carrier activity feed."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    actor_user_id: int | None = None
    actor_name: str | None = None
    action: str
    target_type: str
    target_id: str | None = None
    metadata_: dict | None = None
    created_at: datetime
    #: Whether Molly did this: either no acting user and her name as the actor —
    #: what ``audit_service.record_agent`` writes, and the task sweeps that open
    #: and close tasks as her — or her service account as the actor, which her
    #: unattended runs act as. The second needs ``service_account_ids`` in the
    #: validation context, and reads under her name rather than her account's
    #: address.
    performed_by_agent: bool = False
    #: The agent action Molly's entry came from, when it names one.
    agent_action_id: int | None = None

    @model_validator(mode="after")
    def _attribute_to_molly(self, info: ValidationInfo) -> "ActivityLogRead":
        service_accounts = (info.context or {}).get("service_account_ids", ())
        by_service_account = (
            self.actor_user_id is not None and self.actor_user_id in service_accounts
        )
        # A flag already set is kept: building ``ActivityLogPage`` from these
        # items runs this validator again on each — the same instance, without
        # the context.
        by_record_agent = (
            _AGENT_ACTOR_NAME is not None
            and self.actor_user_id is None
            and self.actor_name == _AGENT_ACTOR_NAME
        )
        self.performed_by_agent = (
            self.performed_by_agent or by_service_account or by_record_agent
        )
        if by_service_account and _AGENT_ACTOR_NAME is not None:
            self.actor_name = _AGENT_ACTOR_NAME
        action_id = (self.metadata_ or {}).get("agent_action_id")
        self.agent_action_id = (
            action_id
            if self.performed_by_agent
            and isinstance(action_id, int)
            and not isinstance(action_id, bool)
            else None
        )
        return self


class ActivityLogPage(SQLModel):
    """Paginated activity log response."""

    items: list[ActivityLogRead]
    total: int
    page: int
    size: int
    pages: int
