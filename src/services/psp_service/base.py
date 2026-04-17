"""Provider-agnostic PSP service interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from src.db.models.driver import Driver


@dataclass
class PspOrderResult:
    """Returned by every provider's order_psp() — provider-agnostic.

    ``status`` is normalized: "pending"|"clear"|"review"|"error"|"not-found"
    Aggregate stats are populated immediately for synchronous providers (e.g. FMCSA).
    """

    order_id: str
    status: str
    report_url: str | None = None
    auth_code: str | None = None
    inspection_count: int | None = None  # 3 years of roadside inspections
    violation_count: int | None = None
    crash_count: int | None = None  # 5 years of crashes
    oos_rate: float | None = None  # out-of-service rate percentage
    raw: dict = field(default_factory=dict)


class BasePSPService(ABC):
    """Provider-agnostic PSP service interface.

    To add a new provider:
    1. Create ``<provider>_provider.py`` implementing this class.
    2. Add a ``<Provider>Config`` model to ``third_party.py``.
    3. Add a singleton getter and an ``elif`` branch in ``__init__.py``.
    4. Set ``APP_PSP_DEFAULT_PROVIDER=<provider>`` in the environment.
    """

    def is_configured(self) -> bool:
        """Return True if the provider has sufficient credentials to operate.

        Override in concrete providers to check their required config fields.
        """
        return True

    @abstractmethod
    async def order_psp(self, driver: Driver, *, dot_number: str) -> PspOrderResult:
        """Submit a PSP check for a driver.

        ``dot_number`` is the carrier's USDOT number, required by the FMCSA
        PSP API to associate the query with the requesting motor carrier.

        Implementations must call the provider API and return a normalized
        ``PspOrderResult``. Because FMCSA PSP is synchronous, results
        (status, counts, OOS rate) are available immediately.
        """

    async def get_order_status(self, order_id: str) -> dict:
        """Fetch the current status of an order (optional — async providers only).

        Raises ``NotImplementedError`` by default. Override in providers
        that support status polling (not needed for synchronous FMCSA PSP).
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support order status polling"
        )
