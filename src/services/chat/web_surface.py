"""The web chat's ``ChatSurface`` for ``fleetmule_agents.Molly`` (CS-22).

What the web channel supplies and nothing more: the response-style prompt, the
page context, and the host actions a tool needs an *answer* from
(attachment lookup, the Google connector token). Files arrive
as ``data-file-card`` events (no ``deliver_file``); the portal-login form is asked for by
declaring ``CAP_CREDENTIAL_PROMPT`` (agents then emits a ``CredentialPromptEvent``,
sent as a transient ``data-credential-prompt`` chunk and never persisted).

One surface object serves every conversation: per-request state travels on the
turn's ``PlatformDeps`` (``deps.user``, ``deps.client_id``, ``deps.metadata``).
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

import structlog
from fleetmule_agents import CAP_CREDENTIAL_PROMPT, BaseChatSurface
from fleetmule_core.db.session import AsyncSessionPool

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


def _metadata(deps: Any) -> dict[str, Any]:
    metadata = getattr(deps, "metadata", None)
    return metadata if isinstance(metadata, dict) else {}


async def connector_headers_for_user(user_id: int, slug: str) -> dict[str, str]:
    """Wire headers for catalog connector *slug*, minted in-process.

    Opens its OWN session (the run's session is shared by concurrently running
    tools). Returns ``{}`` when the user has no working connection, so the
    agent side can answer "not connected" without an exception crossing the
    boundary.
    """
    from src.services.connectors import credentials  # noqa: PLC0415
    from src.services.connectors.errors import ConnectorError  # noqa: PLC0415

    async with AsyncSessionPool() as token_db:
        try:
            return await credentials.headers_for(token_db, user_id, slug)
        except ConnectorError:
            return {}
        finally:
            await token_db.commit()


def attach_connector_headers(deps: Any) -> bool:
    """Give *deps* the in-process ``connector_headers_for_slug`` provider.

    The field arrives with the ``fleetmule-agents`` release carrying the
    generic connector runtime; at an older pin the deps object does not know
    it, so this is a guarded no-op there (``False``) and nothing breaks before
    the pin bump.
    """
    user_id = getattr(getattr(deps, "user", None), "id", None)
    if user_id is None or not hasattr(deps, "connector_headers_for_slug"):
        return False

    async def _provider(slug: str) -> dict[str, str]:
        return await connector_headers_for_user(user_id, slug)

    try:
        deps.connector_headers_for_slug = _provider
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
