"""The web chat's ``ChatSurface`` for ``fleetmule_agents.Molly`` (CS-22).

What the web channel supplies and nothing more: the response-style prompt, the
page context, and the host actions a tool needs an *answer* from
(attachment lookup, the Google connector token, the spreadsheet export). Files arrive
as ``data-file-card`` events (no ``deliver_file``); the portal-login form is asked for by
declaring ``CAP_CREDENTIAL_PROMPT`` (agents then emits a ``CredentialPromptEvent``,
sent as a transient ``data-credential-prompt`` chunk and never persisted).

``export_rows`` (Molly Query's spreadsheet, the same host action Telegram has) builds
the XLSX, stores it under the carrier's prefix, signs a download link and keeps the
file card on ``deps.metadata[EXPORT_CARDS_KEY]``. A host action has no run context to
emit from, so ``TurnRecorder`` stores the card with the assistant row (the browser
shows it on the refetch after the turn), and a tool that can ``emit_event`` may show
it live too (the recorder keeps one card per link).

One surface object serves every conversation: per-request state travels on the
turn's ``PlatformDeps`` (``deps.user``, ``deps.client_id``, ``deps.metadata``).
"""

from __future__ import annotations

import asyncio
import io
import re
from typing import Any
from uuid import UUID, uuid4

import structlog
from fleetmule_agents import CAP_CREDENTIAL_PROMPT, BaseChatSurface
from fleetmule_core.db.session import AsyncSessionPool
from fleetmule_core.integrations.s3 import get_s3_service

from src.services.chat.attachments import ChatFileOffer, resolve_reference

logger = structlog.get_logger(__name__)

WEB_CHAT_PROMPT_PREFIX = """\
Response style (web interface):
- Be concise and direct. Use markdown for structure.
- ALWAYS wrap code in fenced code blocks with a language tag, e.g.
  ```python
  def example():
      return 42
  ```
  This applies to ANY code snippet — Python, SQL, JSON, YAML, shell, config
  files — even one-liners. Never paste code as plain prose, and never use
  4-space indented code blocks.
- Use inline `backticks` for identifiers, file paths, env vars, and short
  expressions mentioned inside a sentence.
- Never dump raw JSON — summarise data in human-readable form.
- If someone says "Hi" or similar, reply very briefly. Do NOT delegate.
"""

#: ``deps.metadata`` keys the route sets for the surface.
FILE_OFFERS_KEY = "web_chat_file_offers"
#: ``deps.metadata`` key the surface fills: file cards (``{"filename", "mime",
#: "signed_url"}``) for the spreadsheets built this turn.
EXPORT_CARDS_KEY = "web_chat_export_file_cards"

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
#: Same ceiling as Telegram's export; checked before openpyxl allocates a cell.
MAX_EXPORT_ROWS = 10_000
#: Same size ceiling as a chat upload (25 MiB).
MAX_EXPORT_BYTES = 25 * 1024 * 1024
_EXPORT_URL_SECONDS = 3600

# Excel runs a cell starting with one of these as a formula, so a driver named
# ``=HYPERLINK(...)`` would execute. A leading apostrophe keeps it text.
_FORMULA_LEADERS = frozenset("=+-@\t\r")
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9._ -]+")


def _metadata(deps: Any) -> dict[str, Any]:
    metadata = getattr(deps, "metadata", None)
    return metadata if isinstance(metadata, dict) else {}


def _neutralize_formula(text: str) -> str:
    return f"'{text}" if text[:1] in _FORMULA_LEADERS else text


def build_xlsx(columns: list[str], rows: list[dict[str, Any]]) -> bytes:
    """Rows as a workbook. Missing keys are empty cells, other types go through
    ``str()``, and text that would run as a formula is neutralised."""
    from openpyxl import Workbook  # noqa: PLC0415

    def cell(row: dict[str, Any], col: str) -> Any:
        val = row.get(col)
        if val is None:
            return ""
        if isinstance(val, (int, float, bool)):
            return val
        return _neutralize_formula(val if isinstance(val, str) else str(val))

    wb = Workbook()
    ws = wb.active
    ws.append([_neutralize_formula(str(c)) for c in columns])
    for r in rows:
        ws.append([cell(r, c) for c in columns])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _export_filename(name: str) -> str:
    stem = _UNSAFE_NAME_CHARS.sub("_", name.strip()).strip(" .") or "export"
    return stem if stem.lower().endswith(".xlsx") else f"{stem}.xlsx"


def unavailable_connector_slugs() -> frozenset[str] | None:
    """Catalog slugs this deployment cannot connect right now.

    Availability is computed from the Settings-backed env mapping (this API
    reads ``.env`` through pydantic settings, not ``os.environ``). ``None``
    when the pinned core has no connectors catalog.
    """
    try:
        from fleetmule_core.connectors.catalog import (  # noqa: PLC0415
            connector_availability,
            list_connectors,
        )
        from fleetmule_core.connectors.types import (  # noqa: PLC0415
            ConnectorAvailability,
        )

        from src.services.connectors.env import connector_env  # noqa: PLC0415
    except ImportError:
        return None
    env = connector_env()
    return frozenset(
        d.slug
        for d in list_connectors()
        if connector_availability(d, env) != ConnectorAvailability.AVAILABLE
    )


def attach_unavailable_connectors(deps: Any) -> bool:
    """Tell Molly which connectors are not set up (guarded for older agents)."""
    if not hasattr(deps, "unavailable_connectors"):
        return False
    slugs = unavailable_connector_slugs()
    if slugs is None:
        return False
    try:
        deps.unavailable_connectors = slugs
    except (AttributeError, TypeError):
        return False
    return True


class WebSurface(BaseChatSurface):
    """See the module docstring."""

    name = "web"
    supported_capabilities = frozenset({CAP_CREDENTIAL_PROMPT})
    system_prompt_prefix = WEB_CHAT_PROMPT_PREFIX

    # ── host actions ─────────────────────────────────────────────────────

    async def resolve_attachment(
        self, deps: Any, ref: str
    ) -> tuple[bytes, str, str] | None:
        """A chat upload's reference to ``(bytes, name, mime)``, this conversation only."""
        try:
            conversation_id = UUID(str(_metadata(deps).get("conversation_id")))
        except ValueError:
            return None
        offers: dict[str, ChatFileOffer] = _metadata(deps).get(FILE_OFFERS_KEY) or {}
        return await resolve_reference(
            ref, conversation_id=conversation_id, in_turn=offers
        )

    async def export_rows(
        self,
        deps: Any,
        filename: str,
        columns: list[str],
        rows: list[dict[str, Any]],
    ) -> str:
        """Build a spreadsheet from ``rows`` and hand it to the person.

        Same contract as Telegram's: the ack starts ``Sent '`` when the file is
        on its way (the model reads that as "it landed") and an ``[ERROR:...]``
        sentinel otherwise. The file goes to S3 under the carrier's prefix and
        its file card is left on ``deps.metadata[EXPORT_CARDS_KEY]``.
        """
        if not rows:
            return "[ERROR:EXPORT_EMPTY] no rows to export."
        if len(rows) > MAX_EXPORT_ROWS:
            return (
                f"[ERROR:EXPORT_TOO_LARGE] {len(rows)} rows exceeds the "
                f"{MAX_EXPORT_ROWS}-row export cap. Narrow the filter and try again."
            )
        metadata = _metadata(deps)
        client_id = getattr(deps, "client_id", None)
        if client_id is None:
            return "[ERROR:EXPORT_FAILED] no company is selected for this file."
        name = _export_filename(filename)
        content = await asyncio.to_thread(build_xlsx, columns, rows)
        if len(content) > MAX_EXPORT_BYTES:
            return (
                f"[ERROR:EXPORT_TOO_LARGE] {len(content) // 1024 // 1024} MB exceeds "
                f"the {MAX_EXPORT_BYTES // 1024 // 1024} MB file cap. "
                "Narrow the filter and try again."
            )
        scope = str(metadata.get("conversation_id") or "export")
        key = f"clients/{client_id}/chat-exports/{scope}/{uuid4().hex}/{name}"
        url: str | None = None
        try:
            s3 = get_s3_service()
            if await asyncio.to_thread(s3.upload_file, content, key, XLSX_MIME):
                url = await asyncio.to_thread(
                    s3.get_presigned_download_url,
                    key,
                    _EXPORT_URL_SECONDS,
                    name,
                    XLSX_MIME,
                    "attachment",
                )
        except Exception:
            logger.warning("web_export_rows.storage_failed", exc_info=True)
        if not url:
            return "[ERROR:EXPORT_FAILED] Could not store the file. Try again."
        metadata.setdefault(EXPORT_CARDS_KEY, []).append(
            {"filename": name, "mime": XLSX_MIME, "signed_url": url}
        )
        logger.info(
            "web_export_rows.stored",
            client_id=client_id,
            row_count=len(rows),
            size_bytes=len(content),
        )
        return f"Sent '{name}' ({len(rows)} rows) to the chat."

    async def connector_token(self, deps: Any, provider: str) -> str | None:
        """A short-lived Google access token for this user.

        Opens its OWN session: the run's session is owned by concurrently
        executing agent tools, and an AsyncSession is not safe to share.
        """
        user_id = getattr(getattr(deps, "user", None), "id", None)
        if user_id is None:
            return None
        from fleetmule_core.models.user_connection import (  # noqa: PLC0415
            ConnectorProvider,
        )

        from src.services import connector_token_service  # noqa: PLC0415

        try:
            provider_enum = ConnectorProvider(provider)
        except ValueError:
            return None
        async with AsyncSessionPool() as token_db:
            token = await connector_token_service.get_access_token(
                token_db, user_id, provider_enum
            )
            await token_db.commit()
            return token

    async def connector_headers_for_slug(
        self, deps: Any, slug: str
    ) -> dict[str, str] | None:
        """Wire headers for catalog connector *slug*, minted in-process.

        ``None`` = the user has no connection (or the connector is unknown /
        unconfigured). Raises ``ConnectorReconnectRequired`` when the grant is
        dead; any other exception means "unavailable" to the agent. Opens its
        OWN session (the run's session is shared by concurrent tools).
        """
        user_id = getattr(getattr(deps, "user", None), "id", None)
        if user_id is None:
            return None
        from src.services.connectors import credentials  # noqa: PLC0415
        from src.services.connectors.errors import (  # noqa: PLC0415
            ConnectorUnavailable,
            NotConnected,
            ReconnectRequired,
        )

        try:
            from fleetmule_agents.connectors import (  # noqa: PLC0415
                ConnectorReconnectRequired,
            )
        except ImportError:  # pinned agents predates the exception
            ConnectorReconnectRequired = ReconnectRequired  # noqa: N806

        async with AsyncSessionPool() as token_db:
            try:
                headers = await credentials.headers_for(token_db, user_id, slug)
                await token_db.commit()
                return headers
            except (NotConnected, ConnectorUnavailable):
                await token_db.rollback()
                return None
            except ReconnectRequired as exc:
                # headers_for already committed the error flag.
                raise ConnectorReconnectRequired(slug) from exc
            except Exception:
                await token_db.rollback()
                raise
