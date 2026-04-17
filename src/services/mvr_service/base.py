"""Provider-agnostic MVR service interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.db.models.driver import Driver


@dataclass
class MvrOrderResult:
    """Returned by every provider's order_mvr() — provider-agnostic.

    ``applicant_id`` is optional — not all providers have a separate
    applicant/subject record concept (TazWorks does; others may not).
    """

    order_id: str
    applicant_id: str | None = None


class BaseMVRService(ABC):
    """Provider-agnostic MVR service interface.

    To add a new provider:
    1. Create ``<provider>_provider.py`` implementing this class.
    2. Add a ``<Provider>Config`` model to ``third_party.py``.
    3. Add a singleton getter and an ``elif`` branch in ``__init__.py``.
    4. Set ``APP_MVR_DEFAULT_PROVIDER=<provider>`` in the environment.
    """

    def is_configured(self) -> bool:
        """Return True if the provider has sufficient credentials to operate.

        Override in concrete providers to check their required config fields.
        """
        return True

    @abstractmethod
    async def order_mvr(
        self, driver: Driver, *, ssn: str | None = None
    ) -> MvrOrderResult:
        """Submit an MVR check for a driver.

        Implementations must handle all provider-specific steps
        (e.g., create applicant then place order) and return a
        standardised ``MvrOrderResult`` with at minimum an ``order_id``
        that can later be matched against webhook callbacks.

        ``ssn`` is the decrypted Social Security Number — some providers
        (e.g., TazWorks) require it in the applicant payload.
        """

    async def get_order_status(self, order_id: str) -> dict:
        """Fetch the current status of an order (optional — poll-based providers).

        Raises ``NotImplementedError`` by default. Override in providers
        that support status polling.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support order status polling"
        )

    async def get_order_report_pdf(self, order_id: str) -> bytes | None:
        """Fetch the completed report as a PDF binary (optional).

        Returns the raw PDF bytes on success, or ``None`` if the report is
        unavailable, the provider does not support PDF retrieval, or any
        network / validation error occurs.  Implementations must never raise.
        """
        return None
