from typing import Any

import httpx
import structlog
from fastapi import APIRouter, HTTPException
from fleetmule_core.integrations.fmcsa.fmcsa_service import get_fmcsa_service

from src.api.deps import CurrentUser
from src.schemas.research import CarrierDossier

logger = structlog.get_logger()

router = APIRouter()


def _log_fmcsa_failure(event: str, exc: Exception, **extra: Any) -> None:
    log_kwargs: dict[str, Any] = {
        "error": str(exc),
        "error_type": type(exc).__name__,
        **extra,
    }
    if isinstance(exc, httpx.HTTPStatusError):
        log_kwargs["status_code"] = exc.response.status_code
    logger.error(event, **log_kwargs)


@router.get(
    "/carrier",
    response_model=CarrierDossier,
    tags=["agent:compliance"],
    operation_id="research_carrier_by_dot",
)
async def get_carrier(
    current_user: CurrentUser, dot: str | None = None, mc: str | None = None
) -> Any:
    """
    Look up a motor carrier by DOT number or MC number.
    Returns carrier dossier with aggregated stats.
    """
    if not dot and not mc:
        raise HTTPException(
            status_code=400, detail="Must provide either dot or mc query parameter"
        )
    try:
        if dot:
            return await get_fmcsa_service().get_carrier_by_dot(dot)
        return await get_fmcsa_service().get_carrier_by_mc(mc)
    except HTTPException:
        raise
    except Exception as e:
        _log_fmcsa_failure("fmcsa_carrier_lookup_failed", e, dot=dot, mc=mc)
        raise HTTPException(
            status_code=502, detail="Failed to fetch data from FMCSA"
        ) from e


@router.get(
    "/carriers/name/{name}",
    response_model=list[CarrierDossier],
    tags=["agent:compliance"],
    operation_id="research_carriers_by_name",
)
async def get_carriers_by_name(current_user: CurrentUser, name: str) -> Any:
    """
    Search for carriers by name.
    """
    try:
        return await get_fmcsa_service().get_carriers_by_name(name)
    except HTTPException:
        raise
    except Exception as e:
        _log_fmcsa_failure("fmcsa_carrier_search_failed", e, name=name)
        raise HTTPException(
            status_code=502, detail="Failed to fetch data from FMCSA"
        ) from e


# No agent:* tag on the two routes below, unlike their siblings: QCMobile
# serves neither dataset, so both are stubs that answer with an empty list for
# every carrier. A tag would give an agent a tool named for inspection or
# crash history that reports "none on record" about carriers that have both,
# and an empty list carries nothing to mark it as a stub — the caller cannot
# tell a clean record from an unimplemented one. Tag them when a real source
# is wired up, not before.
@router.get(
    "/carrier/{dot}/inspections",
    response_model=list[Any],
)
async def get_carrier_inspections(current_user: CurrentUser, dot: str) -> Any:
    """
    Get carrier inspection history. (Not supported directly by FMCSA public QCMobile API)
    """
    return []


@router.get(
    "/carrier/{dot}/crashes",
    response_model=list[Any],
)
async def get_carrier_crashes(current_user: CurrentUser, dot: str) -> Any:
    """
    Get carrier crash records. (Not supported directly by FMCSA public QCMobile API)
    """
    return []


@router.get(
    "/carrier/{dot}/basics",
    response_model=Any,
    tags=["agent:compliance"],
    operation_id="research_carrier_basics",
)
async def get_carrier_basics(current_user: CurrentUser, dot: str) -> Any:
    """
    Get SMS BASIC scores for a carrier.
    """
    try:
        return await get_fmcsa_service().get_carrier_basics(dot)
    except HTTPException:
        raise
    except Exception as e:
        _log_fmcsa_failure("fmcsa_carrier_basics_failed", e, dot=dot)
        raise HTTPException(
            status_code=502, detail="Failed to fetch data from FMCSA"
        ) from e
