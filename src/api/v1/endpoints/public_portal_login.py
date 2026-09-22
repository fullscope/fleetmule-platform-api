"""The single-use page a portal sign-in can be typed into — no login, one token.

Mounted at ``/public/portal-login``. The other half of
``fleetmule-agents``' ``start_portal_login_setup``: Molly opens a setup session
and the surface hands the person a link, so the password can be typed into a
browser and never cross a chat transport at all. The Telegram bot's in-chat
prompt is the sibling route; both end in the same
``portal_login_service.submit_secrets``, which is the only door into the vault
from either.

Four rules govern the module, and three are borrowed from ``public_binder``
because they are the same problem:

**The token is the whole of the authority.** Nothing here reads a session or a
user. ``portal_login_service`` stores only a SHA-256 of the token, so a dump of
that table is not a set of working links.

**Say nothing about a token that does not resolve.** Expired, already used,
cancelled, never-existed, ground past the attempt cap, and belonging to a
carrier that has since been deleted all collapse to one 404 with one message —
the base ``PortalLoginSetupError`` is caught, so a refusal the service grows
later joins them rather than escaping as a 500. Distinguishing them would
confirm to somebody holding a guessed string that a setup for *some* carrier
exists, and the next step is identical in every case: ask for a new link.

A **422 is different**, and deliberately says more: the token resolved, so the
holder already knows it was real, and the only question left is what they typed.
That is why the attempt which reaches the cap says so in its 422 rather than
leaving the caller to discover it on a retry whose one outcome is the 404.

**Never echo what was sent.** The response names the portal and whether a login
was created; it never repeats a value, and neither does a refusal — a message
quoting the password back is the one leak a careful handler still leaves open.

**Deliberately untagged.** No ``agent:*`` tag, so this never becomes an agent
tool: the request body carries the password this whole feature exists to keep
away from a model. ``tests/unit/test_agent_credential_exposure.py`` fails on
its own if anyone adds one, without needing to have heard of this file.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

# ``import a.b.c as c`` rather than ``from a.b import c``: the second raises
# ``ImportError`` for a submodule that is not there, and the pin-window rule
# this repo enforces — see ``tests/unit/test_src_imports_at_the_pin.py`` —
# allows only ``ModuleNotFoundError``, which this form gives.
import fleetmule_core.services.portal_login_service as portal_login_service
import structlog
from fastapi import APIRouter, HTTPException, Request, status
from fleetmule_core.integrations.permits import registry as permit_registry
from fleetmule_core.integrations.permits.registry import portal_display_name
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import AsyncSessionDep
from src.api.v1.endpoints.auth import limiter
from src.settings import get_settings

if TYPE_CHECKING:  # annotation only, and the module is absent before the pin
    from fleetmule_core.models.portal_login_setup import PortalLoginSetupSession

#: Read off the registry rather than imported from it. The name postdates the
#: pinned release, and ``from ... import`` of a name a module does not carry
#: raises ``ImportError`` — which no ``ModuleNotFoundError`` guard catches, and
#: which ``tests/unit/test_src_imports_at_the_pin.py`` refuses for exactly that
#: reason: it would take this module, and every guard in it, down at any pin.
#: The ``portal_login_service`` import above is the one that fails in the
#: window, as the ``ModuleNotFoundError`` that file allows, and ``api.py`` does
#: not import this module then anyway — so ``None`` is never called. Drop this
#: back to a plain import with the pin bump;
#: ``test_the_registry_name_this_router_reads_is_really_there`` is what fails
#: if the name is renamed instead of arriving.
PortalLoginField = getattr(permit_registry, "PortalLoginField", None)

router = APIRouter()
logger = structlog.get_logger()

#: The single message every failed resolution returns. See module docstring.
_GONE = (
    "This setup link is no longer valid. Ask Molly to send you a new one, or "
    "add the login under Settings → Credentials."
)


class PortalLoginSetupRead(BaseModel):
    """What the page needs to render, and nothing that could identify anyone.

    No carrier name and no user: a link is a bearer token, and whoever holds
    one should learn no more from it than which portal they are being asked to
    sign in to.
    """

    portal: str
    permit_type: str
    #: The secret fields this portal's sign-in needs, in the order it asks for
    #: them — read from the registry beside the automation rather than mirrored
    #: here, so a portal that gains a second factor needs no change on this side.
    fields: list[str]
    expires_at: str


class PortalLoginSubmit(BaseModel):
    """The values the person typed, keyed by the field they were asked for.

    A mapping rather than named fields so this schema does not become a second
    list of which portals need what — the service refuses a key the portal's
    sign-in does not use, rather than dropping it, so an extra value is an
    error and never a silently discarded one.

    The ceiling is on the map as a whole, not only on each value: the service
    bounds the length of every *secret* it stores, and a body of ten thousand
    keys is bounded by neither of those. Four is comfortably above the three a
    portal's sign-in has ever needed.
    """

    values: dict[str, str] = Field(min_length=1, max_length=4)


class PortalLoginSubmitResult(BaseModel):
    portal: str
    #: True when the carrier had no login for this portal and one was created;
    #: False when an existing one was rotated. Nothing else is reported: a
    #: credential id would be a fact about the vault, to a caller holding only
    #: a link.
    created: bool


async def _resolve_or_404(db: AsyncSession, token: str) -> PortalLoginSetupSession:
    session = await portal_login_service.open_session_for_token(db, token)
    if session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_GONE)
    return session


@router.get(
    "/{token}",
    response_model=PortalLoginSetupRead,
    operation_id="get_portal_login_setup",
)
# The public *read* limit, borrowed from the binder rather than given a knob of
# its own: this answers a page load and needs no tighter bound than the other
# anonymous reads. The write below takes the submit limit, which is the one
# that matters.
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_BINDER)
async def get_portal_login_setup(
    request: Request,  # noqa: ARG001 — required by the rate limiter's key func
    db: AsyncSessionDep,
    token: str,
) -> Any:
    """What this link is for: which portal, and which values it needs."""
    session = await _resolve_or_404(db, token)
    return PortalLoginSetupRead(
        portal=portal_display_name(session.permit_type),
        permit_type=session.permit_type.value,
        fields=[
            field.value
            for field in portal_login_service.secret_fields_for(session.permit_type)
        ],
        expires_at=session.expires_at.isoformat(),
    )


@router.post(
    "/{token}",
    response_model=PortalLoginSubmitResult,
    operation_id="submit_portal_login_setup",
)
@limiter.limit(lambda: get_settings().PUBLIC_RATE_LIMIT_SUBMIT)
async def submit_portal_login_setup(
    request: Request,  # noqa: ARG001 — required by the rate limiter's key func
    db: AsyncSessionDep,
    token: str,
    payload: PortalLoginSubmit,
) -> Any:
    """Store the sign-in this link was minted for, and retire the link.

    A value that cannot be stored answers 422 with the reason and costs the
    session one of its attempts. The attempt that reaches the cap closes the
    link and says so in that same 422 — the token has already resolved by then,
    so there is nothing left to withhold. Every request after it resolves to
    the same neutral 404 as any other dead token; see the module docstring for
    where that line is drawn and why.
    """
    session = await _resolve_or_404(db, token)

    try:
        secrets = {
            PortalLoginField(name): value for name, value in payload.values.items()
        }
    except ValueError:
        # A field name that is not a login field at all. Named without echoing
        # a value — the *keys* are the caller's too, but they are field names
        # by construction and useless without what they point at.
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="That is not a sign-in field this portal uses.",
        ) from None

    try:
        result = await portal_login_service.submit_secrets(db, session, secrets)
    except portal_login_service.InvalidSecret as exc:
        # Charged to the session and committed on its own: the refusal did not
        # roll anything back, and an attempt that is not recorded is a link
        # that can be ground against for ever.
        await portal_login_service.record_failed_attempt(db, session)
        await db.commit()
        detail = exc.reason
        if not portal_login_service.is_open(session):
            # The attempt that reached the cap closed the link. Saying so here
            # costs nothing — a 422 has already confirmed the token was real,
            # which is the only thing the neutral 404 withholds — and without
            # it the page invites a retry whose single outcome is the "expired"
            # message, one step later.
            detail += " That was the last try on this link; ask for a new one."
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=detail
        ) from None
    except portal_login_service.PortalLoginSetupError as exc:
        # It was open when this request resolved it and is not now — another
        # submission won the race, the attempt before this one hit the cap and
        # closed the link, or the carrier has been deleted since. Same answer
        # as an unknown token, on purpose: the next step is identical, and a
        # distinct code here would confirm to somebody holding a guessed string
        # that the token was real. The *reason* goes to the log, which is where
        # support can tell the cases apart.
        logger.info(
            "portal_login_setup_link_refused",
            session_id=session.id,
            client_id=session.client_id,
            reason=type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=_GONE
        ) from None

    await db.commit()
    logger.info(
        "portal_login_setup_submitted_via_link",
        session_id=session.id,
        client_id=session.client_id,
        permit_type=session.permit_type.value,
        created=result.created,
        # ``.keys()`` spelled out rather than relying on iteration order over a
        # field that happens to be called ``values``: these are field *names*,
        # and the next reader must not have to work that out.
        fields=sorted(payload.values.keys()),
    )
    return PortalLoginSubmitResult(portal=result.portal, created=result.created)
