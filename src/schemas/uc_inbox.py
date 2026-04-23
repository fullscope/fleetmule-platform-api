from fleetmule_core.models.uc_inbox import UcInboxType
from pydantic import BaseModel, ConfigDict


class InboxRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    type: UcInboxType
    carrier_id: int | None = None
    greeting_enabled: bool
    enable_auto_assignment: bool
    lock_to_single_conversation: bool
    email: str | None = None
    phone_number: str | None = None
    telegram_id: str | None = None
    twiml_app_sid: str | None = None  # TODO: check if this is not shared to client
