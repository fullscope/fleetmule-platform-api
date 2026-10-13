"""Response envelopes for the read-only telematics endpoints.

The row shapes (``VehicleLocation``, ``HosClock`` ...) are fleetmule-core's, so
the API, the service and the tests agree on one definition; this module only
gives each envelope a concrete name so the OpenAPI schema (and the agent tool
manifest generated from it) reads ``HosClocksResponse`` rather than a generic.

Every envelope carries ``connected_providers`` (empty when the carrier has no
telematics integration), ``warnings`` (a provider that could not be read, with
the reason) and ``hint`` (what to tell the user when there is nothing to show).
"""

from fleetmule_core.schemas.telematics import (
    DvirReport,
    FaultCode,
    FleetAssetSearchResult,
    HosClock,
    HosLogEntry,
    TelematicsResult,
    VehicleLocation,
)


class VehicleLocationsResponse(TelematicsResult[VehicleLocation]):
    """Last known position per vehicle."""


class HosClocksResponse(TelematicsResult[HosClock]):
    """Remaining drive / shift / cycle time per driver."""


class HosLogsResponse(TelematicsResult[HosLogEntry]):
    """Duty-status entries for one driver over a bounded window."""


class DvirsResponse(TelematicsResult[DvirReport]):
    """Driver vehicle inspection reports, newest first."""


class FaultCodesResponse(TelematicsResult[FaultCode]):
    """Engine fault codes."""


class FleetAssetSearchResponse(TelematicsResult[FleetAssetSearchResult]):
    """Drivers / trucks / trailers matching a search."""
