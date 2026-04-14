from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fleetmule_core.auth.permissions import PERMISSIONS
from fleetmule_core.integrations.fmcsa.fmcsa_service import fmcsa_service_instance

from src.api.deps import CurrentUser, require_permission
from src.schemas.research import CarrierDossier

router = APIRouter()


@router.get(
    "/carrier",
    response_model=CarrierDossier,
    dependencies=[Depends(require_permission(PERMISSIONS.RESEARCH_VIEW))],
)
async def get_carrier(
    current_user: CurrentUser, dot: str | None = None, mc: str | None = None
) -> Any:
    """
    Look up a motor carrier by DOT number or MC number.
    Returns carrier dossier with aggregated stats.
    """
    if dot:
        return await fmcsa_service_instance.get_carrier_by_dot(dot)
    elif mc:
        return await fmcsa_service_instance.get_carrier_by_mc(mc)
    else:
        raise HTTPException(
            status_code=400, detail="Must provide either dot or mc query parameter"
        )


@router.get(
    "/carriers/name/{name}",
    response_model=list[CarrierDossier],
    dependencies=[Depends(require_permission(PERMISSIONS.RESEARCH_VIEW))],
)
async def get_carriers_by_name(current_user: CurrentUser, name: str) -> Any:
    """
    Search for carriers by name.
    """
    return await fmcsa_service_instance.get_carriers_by_name(name)


@router.get(
    "/carrier/{dot}/inspections",
    response_model=list[Any],
    dependencies=[Depends(require_permission(PERMISSIONS.RESEARCH_VIEW))],
)
async def get_carrier_inspections(current_user: CurrentUser, dot: str) -> Any:
    """
    Get carrier inspection history. (Not supported directly by FMCSA public QCMobile API)
    """
    return []


@router.get(
    "/carrier/{dot}/crashes",
    response_model=list[Any],
    dependencies=[Depends(require_permission(PERMISSIONS.RESEARCH_VIEW))],
)
async def get_carrier_crashes(current_user: CurrentUser, dot: str) -> Any:
    """
    Get carrier crash records. (Not supported directly by FMCSA public QCMobile API)
    """
    return []


@router.get(
    "/carrier/{dot}/basics",
    response_model=Any,
    dependencies=[Depends(require_permission(PERMISSIONS.RESEARCH_VIEW))],
)
async def get_carrier_basics(current_user: CurrentUser, dot: str) -> Any:
    """
    Get SMS BASIC scores for a carrier.
    """
    return await fmcsa_service_instance.get_carrier_basics(dot)
