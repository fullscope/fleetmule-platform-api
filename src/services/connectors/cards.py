"""Builds the ``ConnectorCatalogRead`` response: catalog + this user's state."""

from __future__ import annotations

from typing import Any

from fleetmule_core.connectors.catalog import connector_availability, list_connectors
from fleetmule_core.connectors.types import (
    CATEGORY_LABELS,
    ConnectorAuthKind,
    ConnectorAvailability,
    ConnectorDefinition,
)
from fleetmule_core.models.carrier_integration import CarrierIntegration
from fleetmule_core.services import user_connection_service
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.schemas.connector_catalog import (
    CarrierIntegrationStatusRead,
    ConnectorCard,
    ConnectorCatalogRead,
    ConnectorCategoryRead,
    ConnectorConnectionRead,
)
from src.services.connectors.env import connector_env

_INTEGRATION_STATUS = {
    "active": "connected",
    "error": "error",
    "inactive": "not_connected",
}


def _value(x: Any) -> str:
    return str(getattr(x, "value", x))


async def _integration_statuses(db: AsyncSession, client_id: int) -> dict[str, str]:
    result = await db.exec(
        select(CarrierIntegration).where(CarrierIntegration.client_id == client_id)
    )
    return {
        _value(row.provider): _INTEGRATION_STATUS.get(
            _value(row.status), "not_connected"
        )
        for row in result.all()
    }


def _card(
    defn: ConnectorDefinition,
    availability: ConnectorAvailability,
    connection: Any,
    integrations: dict[str, str] | None,
) -> ConnectorCard:
    kind = defn.auth_kind
    if kind == ConnectorAuthKind.CARRIER_INTEGRATION:
        state = ConnectorConnectionRead(status="carrier_managed")
    elif kind == ConnectorAuthKind.PLATFORM_KEY:
        state = ConnectorConnectionRead(
            status="built_in"
            if availability == ConnectorAvailability.AVAILABLE
            else "not_connected"
        )
    elif connection is not None:
        state = ConnectorConnectionRead(
            status=_value(connection.status),  # type: ignore[arg-type]
            external_account_email=connection.external_account_email,
            connected_at=connection.created_at,
            last_used_at=connection.last_used_at,
            last_error=connection.last_error,
        )
    else:
        state = ConnectorConnectionRead()

    integration = None
    if integrations is not None and defn.carrier_integration_provider:
        integration = CarrierIntegrationStatusRead(
            provider=defn.carrier_integration_provider,
            status=integrations.get(defn.carrier_integration_provider, "not_connected"),  # type: ignore[arg-type]
        )
    return ConnectorCard(
        slug=defn.slug,
        name=defn.name,
        description=defn.description,
        molly_hint=defn.molly_hint,
        category=_value(defn.category),
        logo=defn.logo,
        vendor_domain=defn.vendor_domain,
        auth_kind=_value(kind),  # type: ignore[arg-type]
        availability=_value(availability),  # type: ignore[arg-type]
        docs_url=defn.docs_url,
        api_key_label=defn.api_key.label if defn.api_key else None,
        api_key_help_url=defn.api_key.help_url if defn.api_key else None,
        connection=state,
        carrier_integration=integration,
    )


async def build_card(
    db: AsyncSession, user_id: int, defn: ConnectorDefinition
) -> ConnectorCard:
    connection = await user_connection_service.get_connection(db, user_id, defn.slug)
    return _card(defn, connector_availability(defn, connector_env()), connection, None)


async def build_catalog(
    db: AsyncSession, user_id: int, client_id: int | None = None
) -> ConnectorCatalogRead:
    env = connector_env()
    rows = {
        _value(c.provider): c
        for c in await user_connection_service.list_connections(db, user_id)
    }
    integrations = (
        await _integration_statuses(db, client_id) if client_id is not None else None
    )
    definitions = list_connectors()
    cards = [
        _card(d, connector_availability(d, env), rows.get(d.slug), integrations)
        for d in definitions
    ]
    seen: list[Any] = []
    for d in definitions:
        if d.category not in seen:
            seen.append(d.category)
    return ConnectorCatalogRead(
        categories=[
            ConnectorCategoryRead(key=_value(c), label=CATEGORY_LABELS[c]) for c in seen
        ],
        connectors=cards,
    )
