from typing import Any

import httpx
import structlog
from fastapi import APIRouter, HTTPException
from fleetmule_core.integrations.fmcsa.fmcsa_service import get_fmcsa_service

from src.api.agent_action import agent_brief
from src.api.deps import CurrentUser
from src.schemas.research import CarrierDossier

logger = structlog.get_logger()

# Authenticated-only, with no permission gate — the state these routes have
# always been in, and not one a gate can be added to in isolation. They read
# the public FMCSA registry rather than carrier rows, so there is no carrier
# in the path for ``require_carrier_permission`` to resolve; the carrier-tier
# ``research.view`` key exists in the seed but cannot be required here,
# because the flow that needs these routes most is looking a carrier up
# *before* creating it, when the caller holds no carrier membership at all.
# The system tier does not separate the populations either: every system role
# down to ``user`` carries ``system.carriers.create``, so a gate on it would
# admit exactly the callers already admitted while reading like a restriction.
#
# Closing it properly means giving the registry lookups a carrier-scoped path
# and leaving onboarding its own narrower one, which changes the routes the
# web app calls. Until then the exposure is bounded by authentication, and an
# agent turn adds nothing to it: the per-run tool-call limit caps how many
# lookups one turn can spend.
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
    openapi_extra=agent_brief(
        "Looks up any motor carrier in the public FMCSA registry by DOT or MC number: status, fleet, safety stats, contact. Send one. By name: research_carriers_by_name.",
        params={
            "dot": "USDOT number, digits only, e.g. '1234567'. Used when both are sent.",
            "mc": "MC (docket) number, digits only, e.g. '123456'. Used only when dot is omitted.",
        },
    ),
)
async def get_carrier(
    current_user: CurrentUser, dot: str | None = None, mc: str | None = None
) -> Any:
    """
    Look up a motor carrier by DOT number or MC number.
    Returns carrier dossier with aggregated stats, or 404 when the registry
    has no carrier with that number.
    """
    if not dot and not mc:
        raise HTTPException(
            status_code=400, detail="Must provide either dot or mc query parameter"
        )
    service = get_fmcsa_service()
    # Without a web key every lookup comes back empty, which would otherwise
    # read as "no such carrier" below.
    if not service.web_key:
        raise HTTPException(status_code=503, detail="FMCSA lookup is not configured")
    try:
        if dot:
            dossier = await service.get_carrier_by_dot(dot)
        else:
            dossier = await service.get_carrier_by_mc(mc)
    except HTTPException:
        raise
    except Exception as e:
        _log_fmcsa_failure("fmcsa_carrier_lookup_failed", e, dot=dot, mc=mc)
        raise HTTPException(
            status_code=502, detail="Failed to fetch data from FMCSA"
        ) from e
    # QCMobile answers an unknown number with 200 and no content, which
    # core turns into a dossier holding only the number that was asked
    # for. Every registered carrier has a legal name.
    legal_name = (
        dossier.get("legal_name")
        if isinstance(dossier, dict)
        else getattr(dossier, "legal_name", None)
    )
    if not legal_name:
        raise HTTPException(
            status_code=404,
            detail="No carrier with that number in the FMCSA registry",
        )
    return dossier


@router.get(
    "/carriers/name/{name}",
    response_model=list[CarrierDossier],
    tags=["agent:compliance"],
    operation_id="research_carriers_by_name",
    openapi_extra=agent_brief(
        "Searches the public FMCSA registry for motor carriers by company name; returns possible matches with DOT numbers. To pin one down use research_carrier_by_dot.",
        params={
            "name": "Company name or part of it, e.g. 'Acme Trucking'.",
        },
    ),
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


@router.get(
    "/carrier/{dot}/basics",
    response_model=Any,
    tags=["agent:compliance"],
    operation_id="research_carrier_basics",
    openapi_extra=agent_brief(
        "Public FMCSA SMS BASIC scores for ANY carrier by DOT number. For this carrier's own scores and totals use get_basic_scores.",
        params={
            "dot": "USDOT number of the carrier to look up, digits only, e.g. '1234567'.",
        },
    ),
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
