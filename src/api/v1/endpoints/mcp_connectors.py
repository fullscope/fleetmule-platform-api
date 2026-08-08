"""Per-user custom MCP server connections.

Mounted at ``/users/me/mcp-connectors`` — user-scoped like billing and the
Google connections: no carrier context, a user manages only their own
connectors. Deliberately carries no ``agent:*`` tags — Molly must never be
able to create, list, reconfigure, or delete the servers it is later handed
tools from, so none of these routes may reach the MCP tool surface.

``auth-headers`` is the one non-browser route: it serves the composed wire
headers for ONE connector to the Telegram bot (whose container holds no
encryption key), and requires the Tier-2 bot key on top of the resolved
user — a browser JWT alone is rejected, so a user can never read a stored
secret back out through the API.
"""

import hmac
from typing import Annotated, Any

import structlog
from fastapi import APIRouter, Depends, Header, HTTPException, status
from fleetmule_core.models.user_mcp_connector import UserMcpConnector
from fleetmule_core.services import mcp_connector_service
from fleetmule_core.services.mcp_connector_service import (
    ConnectorSecretUnavailable,
    ConnectorValidationError,
)
from pydantic_ai.mcp import MCPServerStreamableHTTP
from sqlalchemy.exc import IntegrityError

from src.api.deps import AsyncSessionDep, CurrentUser
from src.schemas.mcp_connector import (
    McpConnectorAuthHeaders,
    McpConnectorCreate,
    McpConnectorRead,
    McpConnectorTestResult,
    McpConnectorUpdate,
)
from src.settings import get_settings

router = APIRouter()
logger = structlog.get_logger(__name__)

_TEST_TIMEOUT_SECONDS = 15.0
_MAX_TEST_TOOL_NAMES = 200


def _allow_insecure_url() -> bool:
    """Dev/test may point at local plain-http servers; prod/staging never."""
    return get_settings().ENV not in ("prod", "staging")


def _read(connector: UserMcpConnector) -> McpConnectorRead:
    return McpConnectorRead(
        id=connector.id,
        name=connector.name,
        description=connector.description,
        url=connector.url,
        auth_type=connector.auth_type,
        auth_header_name=connector.auth_header_name,
        has_auth_secret=bool(connector.auth_secret),
        allowed_tools=connector.allowed_tools,
        enabled=connector.enabled,
        created_at=connector.created_at,
        updated_at=connector.updated_at,
    )


async def _get_owned_connector(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    connector_id: int,
) -> UserMcpConnector:
    connector = await mcp_connector_service.get_connector(
        db, current_user.id, connector_id
    )
    if connector is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Connector not found",
        )
    return connector


def require_bot_key(
    x_bot_api_key: Annotated[str | None, Header()] = None,
) -> None:
    """Admit only Tier-2 service callers holding the shared bot key.

    ``CurrentUser`` alone would also accept an ordinary browser JWT, and this
    route returns secret material (the composed wire headers) — so the bot
    key is required in addition to the resolved user, not as an alternative.
    """
    expected = get_settings().BOT_API_KEY.get_secret_value()
    if (
        not expected
        or not x_bot_api_key
        or not hmac.compare_digest(x_bot_api_key, expected)
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bot credentials required",
        )


@router.get("", response_model=list[McpConnectorRead])
async def list_my_mcp_connectors(
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> Any:
    """All custom MCP connectors for the authenticated user."""
    connectors = await mcp_connector_service.list_connectors(db, current_user.id)
    return [_read(c) for c in connectors]


@router.post("", response_model=McpConnectorRead, status_code=status.HTTP_201_CREATED)
async def create_my_mcp_connector(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    connector_in: McpConnectorCreate,
) -> Any:
    """Add a custom MCP server. The auth secret is encrypted at rest."""
    try:
        connector = await mcp_connector_service.create_connector(
            db,
            current_user.id,
            name=connector_in.name,
            description=connector_in.description,
            url=connector_in.url,
            auth_type=connector_in.auth_type,
            auth_header_name=connector_in.auth_header_name,
            auth_secret=connector_in.auth_secret,
            allowed_tools=connector_in.allowed_tools,
            enabled=connector_in.enabled,
            allow_insecure_url=_allow_insecure_url(),
        )
    except ConnectorValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e)
        ) from None
    except IntegrityError:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"A connector named '{connector_in.name}' already exists",
        ) from None
    await db.commit()
    logger.info(
        "mcp_connector_api_created",
        user_id=current_user.id,
        connector_id=connector.id,
    )
    return _read(connector)


@router.patch("/{connector_id}", response_model=McpConnectorRead)
async def update_my_mcp_connector(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    connector_id: int,
    connector_in: McpConnectorUpdate,
) -> Any:
    """Update a connector. Omitting the secret keeps the stored one."""
    connector = await _get_owned_connector(db, current_user, connector_id)
    changes = connector_in.model_dump(exclude_unset=True)
    try:
        connector = await mcp_connector_service.update_connector(
            db,
            connector,
            changes=changes,
            allow_insecure_url=_allow_insecure_url(),
        )
    except ConnectorValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e)
        ) from None
    except IntegrityError:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A connector with that name already exists",
        ) from None
    await db.commit()
    return _read(connector)


@router.delete("/{connector_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_my_mcp_connector(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    connector_id: int,
) -> None:
    """Delete a connector. Its stored secret is unrecoverable afterwards."""
    connector = await _get_owned_connector(db, current_user, connector_id)
    await mcp_connector_service.delete_connector(db, connector)
    await db.commit()
    logger.info(
        "mcp_connector_api_deleted",
        user_id=current_user.id,
        connector_id=connector_id,
    )


@router.post("/{connector_id}/test", response_model=McpConnectorTestResult)
async def test_my_mcp_connector(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    connector_id: int,
) -> Any:
    """Live handshake: connect to the server and list its tools.

    Never raises for a server-side failure — the result carries ``ok=False``
    plus a bounded error string so the UI can render the outcome inline.
    """
    connector = await _get_owned_connector(db, current_user, connector_id)
    try:
        headers = mcp_connector_service.build_auth_headers(connector)
    except ConnectorSecretUnavailable:
        return McpConnectorTestResult(
            ok=False, error="The stored secret could not be read — re-enter it."
        )

    server = MCPServerStreamableHTTP(
        url=connector.url,
        headers=headers or None,
        timeout=_TEST_TIMEOUT_SECONDS,
        read_timeout=_TEST_TIMEOUT_SECONDS,
        max_retries=1,
    )
    try:
        async with server:
            tools = await server.list_tools()
    except Exception as e:
        logger.info(
            "mcp_connector_test_failed",
            user_id=current_user.id,
            connector_id=connector_id,
            error=str(e)[:200],
        )
        return McpConnectorTestResult(
            ok=False, error=f"{type(e).__name__}: {str(e)[:200]}"
        )

    names = sorted(tool.name for tool in tools)[:_MAX_TEST_TOOL_NAMES]
    return McpConnectorTestResult(ok=True, tool_count=len(tools), tools=names)


@router.get(
    "/{connector_id}/auth-headers",
    response_model=McpConnectorAuthHeaders,
    dependencies=[Depends(require_bot_key)],
    include_in_schema=False,
)
async def get_my_mcp_connector_auth_headers(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    connector_id: int,
) -> Any:
    """Composed wire headers for one connector — Tier-2 bot consumption only."""
    connector = await _get_owned_connector(db, current_user, connector_id)
    try:
        headers = mcp_connector_service.build_auth_headers(connector)
    except ConnectorSecretUnavailable:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No usable credentials for this connector",
        ) from None
    return McpConnectorAuthHeaders(headers=headers)
