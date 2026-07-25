"""Shared helpers for MedStop API endpoints."""

from __future__ import annotations

from datetime import date
from typing import Any

import structlog
from fastapi import HTTPException
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.integrations.medstop.auth import resolve_medstop_session_cache
from fleetmule_core.integrations.medstop.client import (
    MedStopApiError,
    MedStopLoginError,
)
from fleetmule_core.integrations.medstop.credentials import MedStopCredentialsError
from fleetmule_core.integrations.medstop.session_cache import MedStopSessionCache
from fleetmule_core.services.provider_defaults import require_drug_test_provider

logger = structlog.get_logger(__name__)


def ensure_medstop_is_selected(client: Any) -> str:
    """Reject MedStop actions when the carrier selected a different drug-test vendor."""
    try:
        return require_drug_test_provider(
            getattr(client, "settings", None),
            expected="medstop",
        )
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def medstop_session_cache_from_settings(settings: Any) -> MedStopSessionCache | None:
    """Return the shared Redis session cache configured at app startup."""
    redis_url = getattr(settings, "REDIS_URL", None)
    try:
        return resolve_medstop_session_cache(redis_url=redis_url)
    except Exception as exc:  # noqa: BLE001
        logger.warning("medstop_session_cache_unavailable", error=str(exc))
        return None


def parse_iso_date(value: str | None, field_name: str) -> date:
    if value is None or not str(value).strip():
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} is required (YYYY-MM-DD)",
        )
    try:
        return date.fromisoformat(str(value).strip()[:10])
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {field_name}: use YYYY-MM-DD",
        ) from exc


def parse_optional_iso_date(value: str | None, field_name: str) -> date | None:
    if value is None or not str(value).strip():
        return None
    return parse_iso_date(value, field_name)


def medstop_error_response(
    exc: MedStopCredentialsError | MedStopLoginError | MedStopApiError,
    response_cls: type,
) -> Any:
    """Map MedStop integration errors to a standard ``success=False`` response."""
    return response_cls(
        success=False,
        message=exc.summary.detail,
        category=exc.summary.category,
    )
