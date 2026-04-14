from datetime import datetime

from fleetmule_core.models.user import UserRole
from pydantic import model_validator
from sqlmodel import SQLModel


class ClientUserRead(SQLModel):
    id: int
    email: str
    first_name: str
    last_name: str | None = None
    role: UserRole
    is_active: bool
    created_at: datetime


class ClientUserInvite(SQLModel):
    email: str
    first_name: str
    last_name: str | None = None
    # Only recruiter is allowed for now
    role: UserRole = UserRole.recruiter

    @model_validator(mode="after")
    def validate_role(self) -> "ClientUserInvite":
        if self.role != UserRole.recruiter:
            raise ValueError(
                "Only recruiter role is currently supported for client-level invitations"
            )
        return self
