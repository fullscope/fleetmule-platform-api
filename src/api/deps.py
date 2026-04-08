from collections.abc import Callable
from typing import Annotated

import jwt
import structlog
from fastapi import Depends, Header, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import ADMIN_ROLES
from src.db.models.client import Client, UserClientMembership
from src.db.models.credential import ClientCredential
from src.db.models.document import EntityDocument
from src.db.models.document_template import DocumentTemplate
from src.db.models.driver import Driver, Vehicle
from src.db.models.fleet_maintenance import DVIRReport, PMSchedule, WorkOrder
from src.db.models.insurance_contact import InsuranceContact
from src.db.models.task import Task
from src.db.models.user import User
from src.db.session import get_db
from src.services.rbac_service import get_user_permissions
from src.settings import Settings, get_settings

AsyncSessionDep = Annotated[AsyncSession, Depends(get_db)]
SettingsDep = Annotated[Settings, Depends(get_settings)]

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login", auto_error=False)
TokenDep = Annotated[str | None, Depends(oauth2_scheme)]

logger = structlog.get_logger(__name__)


async def get_current_user(
    db: AsyncSessionDep,
    token: TokenDep,
    settings: SettingsDep,
    x_telegram_user_id: str | None = Header(default=None, alias="X-Telegram-User-Id"),
    x_bot_api_key: str | None = Header(default=None, alias="X-Bot-Api-Key"),
) -> User:
    """
    Validates the JWT token and returns the current user from the DB.
    Falls back to Telegram bot auth (X-Telegram-User-Id + X-Bot-Api-Key headers).
    """
    # Path 1: JWT auth flow
    if token:
        credentials_exception = HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

        try:
            # Get secret (handling Pydantic SecretStr if necessary)
            secret = settings.SECRET_KEY
            if hasattr(secret, "get_secret_value"):
                secret = secret.get_secret_value()

            payload = jwt.decode(token, secret, algorithms=[settings.ALGORITHM])

            user_id: str = payload.get("sub")
            if user_id is None:
                raise credentials_exception

        except Exception:
            raise credentials_exception from None

        user = await User.find(db, id=int(user_id))

        if user is None:
            raise credentials_exception

        structlog.contextvars.bind_contextvars(user_id=user.id, user_email=user.email)
        return user

    # Path 2: bot/back-channel MCP auth — shared secret + caller-provided user ID.
    #
    # This path handles two surfaces that both originate from trusted backend
    # code with the shared BOT_API_KEY:
    #
    #   (a) The Telegram bot (fleetmule-agent-tgbot): the header carries a
    #       Telegram user ID (e.g. "6123456789") and we resolve it by
    #       users.telegram_chat_id.
    #   (b) The web chat feature: the fleetmule_agents UserAgentBundle always
    #       injects X-Telegram-User-Id regardless of surface, but for
    #       surface="web" it passes the user's integer PK (e.g. "1"). We fall
    #       back to a users.id lookup so MCP tool calls from the chat
    #       orchestrator authenticate as the actual web user.
    #
    # Both lookups are gated by the same BOT_API_KEY HMAC-style shared secret,
    # so this does not expand the trust boundary — only the lookup key.
    if x_telegram_user_id and x_bot_api_key:
        if x_bot_api_key != settings.BOT_API_KEY:
            logger.warning("bot_auth_invalid_key")
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid bot API key",
            )
        # (a) Telegram-linked user lookup
        result = await db.execute(
            select(User).where(User.telegram_chat_id == x_telegram_user_id)
        )
        user = result.scalars().first()
        # (b) Web-chat fallback: header is the user's integer PK
        if user is None and x_telegram_user_id.isdigit():
            user = await User.find(db, id=int(x_telegram_user_id))
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="No FleetMule account linked to this identifier",
            )
        if not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="User account is inactive",
            )
        structlog.contextvars.bind_contextvars(
            user_id=user.id,
            telegram_user_id=x_telegram_user_id,
        )
        return user

    # Path 3: MCP OAuth — resolve user from FastMCP access token (ContextVar)
    try:
        from fastmcp.server.dependencies import get_access_token as _mcp_get_token

        mcp_token = _mcp_get_token()
        if mcp_token and mcp_token.claims:
            email = mcp_token.claims.get("email")
            if email:
                result = await db.execute(select(User).where(User.email == email))
                user = result.scalars().first()
                if user and user.is_active:
                    structlog.contextvars.bind_contextvars(
                        user_id=user.id,
                        user_email=user.email,
                        auth_method="mcp_oauth",
                    )
                    return user
    except (ImportError, RuntimeError):
        pass

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Not authenticated",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def get_current_active_user(
    current_user: Annotated[User, Depends(get_current_user)],
) -> User:
    """
    Ensures the user is not only authenticated but also active.

    Raises 401 Unauthorized (not 400) so frontend auth interceptors treat
    deactivation the same as an expired/invalid token — clearing the cached
    session and redirecting to the login screen on the victim's next request.
    """
    if not current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Inactive user",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return current_user


async def get_current_inactive_user(
    current_user: Annotated[User, Depends(get_current_user)],
) -> User:
    """
    Ensures the user is authenticated and NOT active.
    """
    if current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Active user"
        )
    return current_user


CurrentAnyUser = Annotated[User, Depends(get_current_user)]
CurrentUser = Annotated[User, Depends(get_current_active_user)]
CurrentInactiveUser = Annotated[User, Depends(get_current_inactive_user)]


# ──────────────────────────────────────────────
# Permission enforcement dependencies
# ──────────────────────────────────────────────


def require_permission(permission: str) -> Callable:
    """
    Dependency factory that enforces a specific permission.
    Admin/super_admin roles bypass entirely.
    """

    async def _check(
        current_user: CurrentUser,
        db: AsyncSessionDep,
    ) -> User:
        # Admin bypass
        if current_user.role.value in ADMIN_ROLES:
            return current_user

        user_perms = await get_user_permissions(db, current_user.id)
        if permission not in user_perms:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Permission denied",
            )
        return current_user

    return _check


async def get_admin_user(current_user: CurrentUser) -> User:
    """
    Dependency that ensures the user is an admin or super_admin.
    """
    if current_user.role.value not in ADMIN_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )
    return current_user


AdminUser = Annotated[User, Depends(get_admin_user)]


async def get_client(
    client_id: int, current_user: CurrentUser, db: AsyncSessionDep
) -> Client:
    """Dependency for ensuring client access."""
    client = await Client.find(db, client_id)
    if client is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Client not found"
        )

    if current_user.is_admin:
        return client

    result = await db.execute(
        select(UserClientMembership).where(
            UserClientMembership.user_id == current_user.id,
            UserClientMembership.client_id == client_id,
        )
    )
    if result.scalar_one_or_none() is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No access to this client",
        )
    return client


ClientDep = Annotated[Client, Depends(get_client)]


async def get_driver(
    client: ClientDep,
    db: AsyncSessionDep,
    driver_id: int | None = None,
    candidate_id: int | None = None,
) -> Driver:
    """Dependency for ensuring driver exists and belongs to client."""
    target_id = driver_id if driver_id is not None else candidate_id
    if not target_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="driver_id or candidate_id required",
        )

    driver = await Driver.find(db, target_id)
    if driver is None or driver.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Driver not found"
        )
    return driver


DriverDep = Annotated[Driver, Depends(get_driver)]


async def get_vehicle(
    client: ClientDep,
    db: AsyncSessionDep,
    vehicle_id: int,
) -> Vehicle:
    """Dependency for ensuring vehicle exists and belongs to client."""
    vehicle = await Vehicle.find(db, vehicle_id)
    if vehicle is None or vehicle.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Vehicle not found"
        )
    if vehicle.archived_at is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Vehicle is archived"
        )
    return vehicle


VehicleDep = Annotated[Vehicle, Depends(get_vehicle)]


async def get_document(
    client: ClientDep, db: AsyncSessionDep, document_id: int
) -> EntityDocument:
    """Dependency for ensuring document exists and belongs to client."""
    document = await EntityDocument.find(db, document_id)
    if document is None or document.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    return document


DocumentDep = Annotated[EntityDocument, Depends(get_document)]


async def get_task(
    client: ClientDep,
    db: AsyncSessionDep,
    task_id: int,
) -> Task:
    """Dependency for ensuring task exists and belongs to client."""
    task = await Task.find(db, task_id)
    if task is None or task.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Task not found"
        )
    return task


TaskDep = Annotated[Task, Depends(get_task)]


async def get_credential(
    client: ClientDep,
    db: AsyncSessionDep,
    credential_id: int,
) -> ClientCredential:
    """Dependency for ensuring credential exists and belongs to client."""
    credential = await ClientCredential.find(db, credential_id)
    if credential is None or credential.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Credential not found"
        )
    return credential


CredentialDep = Annotated[ClientCredential, Depends(get_credential)]


# ──────────────────────────────────────────────
# Fleet Maintenance dependencies
# ──────────────────────────────────────────────


async def get_pm_schedule(
    client: ClientDep,
    db: AsyncSessionDep,
    pm_schedule_id: int,
) -> PMSchedule:
    """Dependency for ensuring PM schedule exists and belongs to client."""
    schedule = await PMSchedule.find(db, pm_schedule_id)
    if schedule is None or schedule.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="PM schedule not found",
        )
    return schedule


PMScheduleDep = Annotated[PMSchedule, Depends(get_pm_schedule)]


async def get_work_order(
    client: ClientDep,
    db: AsyncSessionDep,
    work_order_id: int,
) -> WorkOrder:
    """Dependency for ensuring work order exists and belongs to client."""
    wo = await WorkOrder.find(db, work_order_id)
    if wo is None or wo.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Work order not found",
        )
    return wo


WorkOrderDep = Annotated[WorkOrder, Depends(get_work_order)]


async def get_dvir_report(
    client: ClientDep,
    db: AsyncSessionDep,
    dvir_id: int,
) -> DVIRReport:
    """Dependency for ensuring DVIR report exists and belongs to client."""
    dvir = await DVIRReport.find(db, dvir_id)
    if dvir is None or dvir.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="DVIR report not found",
        )
    return dvir


DVIRReportDep = Annotated[DVIRReport, Depends(get_dvir_report)]


# ──────────────────────────────────────────────
# Insurance Contact dependency
# ──────────────────────────────────────────────


async def get_insurance_contact(
    client: ClientDep,
    db: AsyncSessionDep,
    contact_id: int,
) -> InsuranceContact:
    """Dependency for ensuring insurance contact exists and belongs to client."""
    contact = await InsuranceContact.find(db, contact_id)
    if contact is None or contact.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Insurance contact not found",
        )
    return contact


InsuranceContactDep = Annotated[InsuranceContact, Depends(get_insurance_contact)]


# ──────────────────────────────────────────────
# Document Template dependency
# ──────────────────────────────────────────────


async def get_document_template(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    template_id: int,
) -> DocumentTemplate:
    """Dependency for ensuring document template exists.

    Does NOT filter by client_id since templates can be global.
    """
    template = await DocumentTemplate.find(db, template_id)
    if template is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document template not found",
        )
    return template


DocumentTemplateDep = Annotated[DocumentTemplate, Depends(get_document_template)]
