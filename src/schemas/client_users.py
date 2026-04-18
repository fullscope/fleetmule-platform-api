from datetime import datetime

from sqlmodel import SQLModel


class ClientUserRead(SQLModel):
    id: int
    email: str
    first_name: str
    last_name: str | None = None
    # RBAC v2: str-typed so both system-role values and carrier-role keys
    # can be surfaced here.  For carrier-level invitees the system role
    # defaults to "user" and the real role shows up in ``roles``.
    role: str | None = None
    is_active: bool
    created_at: datetime
    # is_admin derives from users.system_role (super_admin or admin).
    # roles is the user's carrier-tier role list for the current carrier.
    is_admin: bool = False
    roles: list[str] = []


class ClientUserInvite(SQLModel):
    email: str
    first_name: str
    last_name: str | None = None
    # RBAC v2: carrier-tier role key (e.g. "recruiter", "driver_ops").
    # Only "recruiter" is currently supported for client-level invitations.
    carrier_role: str = "recruiter"
