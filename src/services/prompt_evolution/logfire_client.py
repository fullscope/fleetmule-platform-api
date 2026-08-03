"""Read-only Logfire query client for bug-candidate enrichment.

Traces expire under Logfire's retention window, so a filed bug must carry
the exception type/message *in its body* — a bare trace link goes stale.
This client pulls that detail at filing time.

Scope guard: the query API is capped at a 14-day window, so nothing here
may feed trend history or bullet grading — those read ``usage_records``
in Postgres. This client only drills into *recent* failures.

Every method is best-effort: enrichment failing must never sink the pass,
so errors log a warning and return empty.
"""

from __future__ import annotations

from typing import Any

import httpx
import structlog

logger = structlog.get_logger(__name__)

LOGFIRE_API = "https://logfire-api.pydantic.dev"

_MAX_TRACE_IDS = 10
_QUERY_TIMEOUT_SECONDS = 20.0


class LogfireQueryClient:
    """Thin wrapper over Logfire's ``/v1/query`` (DataFusion SQL) endpoint."""

    def __init__(
        self,
        read_token: str,
        *,
        base_url: str = LOGFIRE_API,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self._token = read_token
        self._base_url = base_url
        self._http = http or httpx.AsyncClient(timeout=_QUERY_TIMEOUT_SECONDS)
        self._owns_http = http is None

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def query(self, sql: str) -> list[dict[str, Any]]:
        """Run one SQL query, returning row dicts. Empty list on any failure.

        The response parsing lives inside the same guard as the request:
        this is enrichment for an issue body, so an unexpected payload shape
        must degrade to "no detail" exactly like a network error would.
        Letting a shape surprise escape would take the whole bug-filing
        stage down with it.
        """
        try:
            response = await self._http.get(
                f"{self._base_url}/v1/query",
                params={"sql": sql},
                headers={
                    "Authorization": f"Bearer {self._token}",
                    "Accept": "application/json",
                },
            )
            response.raise_for_status()
            payload = response.json()

            if not isinstance(payload, dict):
                logger.warning(
                    "logfire_query_unexpected_payload", kind=type(payload).__name__
                )
                return []

            # Column-oriented: {"columns": [{"name": ..., "values": [...]}]}
            columns = payload.get("columns")
            if isinstance(columns, list) and columns:
                names = [col.get("name", "") for col in columns]
                value_lists = [col.get("values", []) for col in columns]
                return [
                    dict(zip(names, values, strict=False))
                    for values in zip(*value_lists, strict=False)
                ]
            rows = payload.get("rows")
            if isinstance(rows, list):
                return [row for row in rows if isinstance(row, dict)]
            return []
        except Exception:
            logger.warning("logfire_query_failed", exc_info=True)
            return []

    async def exception_details(self, trace_ids: list[str]) -> list[dict[str, Any]]:
        """Exception spans for the given traces: span name and message.

        Returns ``[]`` when there is nothing to find — including when the
        traces already expired, which is exactly why callers must copy the
        result into the issue body rather than rely on the link.
        """
        clean = [t for t in trace_ids if t.isalnum()][:_MAX_TRACE_IDS]
        if not clean:
            return []
        id_list = ", ".join(f"'{t}'" for t in clean)
        sql = (
            "SELECT trace_id, span_name, message, otel_status_message "
            "FROM records "
            f"WHERE trace_id IN ({id_list}) AND is_exception "
            "LIMIT 50"
        )
        return await self.query(sql)
