import asyncio
import html
import json
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import HTMLResponse
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission
from fleetmule_core.services.uc_inbox_defaults import ensure_carrier_default
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import CurrentUser, UcCarrierScope, get_uc_db, uc_scope_filter
from src.schemas.uc_inbox import (
    ChannelDefaultsMap,
    ChannelRolePermissions,
    ChannelUpdateBody,
    EmailOAuthAuthorizeRead,
    EmailOAuthAuthorizeRequest,
    EmailOAuthProvidersRead,
    InboxChannelsRead,
    InboxChannelsUpdate,
    InboxRead,
    InboxReadWithChannels,
    RingCentralConnectionRead,
)
from src.services.unifiedchat_service import email_oauth
from src.services.unifiedchat_service.calls.initialize import provision_voice_for_inbox
from src.services.unifiedchat_service.contact_resolver import normalize_email
from src.services.unifiedchat_service.inbox_channels import (
    CHANNEL_EMAIL,
    CHANNEL_PHONE,
    CHANNEL_TELEGRAM,
    PHONE_PROVIDER_RINGCENTRAL,
    clear_email_mailbox,
    get_channels_view,
    get_phone_provider,
    set_channel_config,
)
from src.services.unifiedchat_service.inbox_identifiers import (
    InboxIdentifierTaken,
    assert_identifiers_available,
    identifier_held_elsewhere,
    identifiers_of,
)
from src.services.unifiedchat_service.providers import resolve_oauth_account_email
from src.services.unifiedchat_service.ringcentral_calls.connection_status import (
    check_ringcentral_connection,
)
from src.services.unifiedchat_service.ringcentral_calls.subscription import (
    provision_ringcentral_subscription,
    release_ringcentral_subscription,
)
from src.settings import get_settings

_MANAGE_PERMISSION = "inboxes.manage"

logger = structlog.get_logger(__name__)
router = APIRouter()


class InboxCreate(SQLModel):
    model_config = {"extra": "ignore"}

    name: str
    # ``type`` is deliberately absent — callers always create ``custom``
    # inboxes; the ``primary`` inbox is provisioned by uc_initialize() at
    # startup and is a singleton.
    carrier_id: int | None = None
    greeting_enabled: bool = False
    greeting_message: str | None = None
    enable_auto_assignment: bool = True
    lock_to_single_conversation: bool = False
    email: str | None = None
    phone_number: str | None = None
    telegram_id: str | None = None
    # Per-channel preferences merged into ``additional_attributes.channel_defaults``.
    channel_defaults: ChannelDefaultsMap | None = None
    # Per-channel, per-role send+view access merged into
    # ``additional_attributes.channel_role_permissions``. Owner/admin always
    # have full access (via ``inboxes.manage``); every other role is disabled
    # by default until toggled on here.
    channel_role_permissions: ChannelRolePermissions | None = None
    # Per-channel config (SMTP / Twilio / Telegram bot creds) applied
    # atomically with the create — saves the modal a second round-trip.
    channels: InboxChannelsUpdate | None = None


class InboxUpdate(SQLModel):
    model_config = {"extra": "ignore"}

    name: str | None = None
    carrier_id: int | None = None
    email: str | None = None
    phone_number: str | None = None
    telegram_id: str | None = None
    greeting_enabled: bool | None = None
    greeting_message: str | None = None
    enable_auto_assignment: bool | None = None
    lock_to_single_conversation: bool | None = None
    # Per-channel preferences merged into ``additional_attributes.channel_defaults``
    # so toggling one channel doesn't clobber the others or the encrypted
    # channel config that lives in the same JSON column.
    channel_defaults: ChannelDefaultsMap | None = None
    # Per-channel, per-role send+view access merged (not clobbered) into
    # ``additional_attributes.channel_role_permissions``.
    channel_role_permissions: ChannelRolePermissions | None = None
    # Same per-channel config payload accepted on create — apply atomically
    # so the settings modal can save the whole form in one PATCH.
    channels: InboxChannelsUpdate | None = None


@router.get("/", response_model=list[InboxRead])
async def list_inboxes(
    current_user: CurrentUser,
    scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """List inboxes the caller can see.

    Carrier users see only the custom inboxes for carriers they hold a
    ``user_carrier_roles`` role in.  ``super_admin``/``admin`` additionally
    see the platform primary inbox (``carrier_id IS NULL``).
    """
    where = uc_scope_filter(UcInbox.carrier_id, scope)
    if where is None:
        return []
    stmt = select(UcInbox).where(where)
    result = await db.exec(stmt)
    inboxes = list(result.all())

    logger.info("inboxes_listed", user_id=current_user.id, count=len(inboxes))
    return inboxes


@router.post(
    "/", response_model=InboxReadWithChannels, status_code=status.HTTP_201_CREATED
)
async def create_inbox(
    body: InboxCreate,
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Create a new (``custom``) inbox.

    All users must supply ``carrier_id`` and hold ``inboxes.manage`` on
    that carrier (i.e. ``carrier_owner`` or ``carrier_admin``).

    Optionally accepts ``channel_defaults`` and a ``channels`` payload
    (per-channel SMTP / Twilio / Telegram config) so the settings modal
    can submit the whole form in a single round-trip.

    If the inbox is voice-capable (``phone_number`` + ``carrier_id``),
    provisions a per-carrier Twilio TwiML App and stores its SID on the
    row. Provisioning failures are logged but don't abort the create.
    """
    if body.carrier_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="carrier_id is required",
        )
    allowed = await has_carrier_permission(
        db, current_user, body.carrier_id, _MANAGE_PERMISSION
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No inbox management permission for this carrier",
        )

    # Carriers may have multiple custom inboxes — each is its own named
    # bundle of channels. Inbound routing keys off the channel identifier
    # (email address / Telegram chat / phone number), not the carrier, so
    # distinct inboxes coexist as long as their channel identifiers differ.

    payload = body.model_dump(exclude_unset=True)
    incoming_defaults = payload.pop("channel_defaults", None)
    incoming_role_perms = payload.pop("channel_role_permissions", None)
    incoming_channels = payload.pop("channels", None)

    inbox = UcInbox(type=UcInboxType.custom, **payload)
    _merge_channel_defaults(inbox, incoming_defaults)
    _merge_channel_role_permissions(inbox, incoming_role_perms)
    channels_touched = _apply_channel_updates(inbox, incoming_channels)
    await assert_identifiers_available(db, inbox)

    await inbox.save(db)

    # A carrier that owns any inbox always has exactly one default, so the
    # first one created claims it. The default is where the carrier's PEV /
    # insurance mail is sent from.
    await ensure_carrier_default(db, inbox.carrier_id)
    await db.commit()
    await db.refresh(inbox)

    logger.info(
        "inbox_created",
        inbox_id=inbox.id,
        carrier_id=inbox.carrier_id,
        is_default=inbox.is_default,
        channels_touched=sorted(channels_touched),
    )

    await _provision_if_applicable(db, inbox)
    return _to_inbox_with_channels(inbox)


class TelegramConfigRead(SQLModel):
    """Public, non-sensitive Telegram bot info for the inbox settings UI."""

    bot_username: str


@router.get("/telegram-config", response_model=TelegramConfigRead)
async def get_telegram_config(current_user: CurrentUser) -> Any:
    """Return the platform Telegram bot's public @handle.

    Surfaced so the inbox settings modal can tell operators which bot to add
    to their group/channel before configuring a Telegram inbox. The value is
    public (a bot username), so no carrier scoping is needed — any
    authenticated user may read it.

    Registered *before* ``/{inbox_id}`` so the static path wins over the int
    path param.
    """
    settings = get_settings()
    return TelegramConfigRead(
        bot_username=settings.unifiedchat.telegram.bot_username,
    )


@router.get("/email-oauth/providers", response_model=EmailOAuthProvidersRead)
async def list_email_oauth_providers(current_user: CurrentUser) -> Any:
    """Return the mailbox providers this environment can connect in one click.

    Non-sensitive (provider keys and display labels only), so any
    authenticated user may read it — the settings modal calls this to decide
    which Connect buttons to render, and falls back to the manual IMAP/SMTP
    form when the list is empty.

    Registered *before* ``/{inbox_id}`` so the static path wins over the int
    path param.
    """
    return EmailOAuthProvidersRead(
        providers=email_oauth.available_providers(),
        callback_origin=email_oauth.callback_origin(),
    )


@router.get("/email-oauth/callback", include_in_schema=False)
async def email_oauth_callback(
    state: str = "",
    code: str = "",
    error: str = "",
    db: AsyncSession = Depends(get_uc_db),
) -> HTMLResponse:
    """Complete a mailbox consent and store the grant on the inbox.

    Unauthenticated by necessity — the provider redirects the browser here
    with no bearer token — so every authorization decision hangs off the
    signed ``state``: it names the inbox and the user who started the flow,
    and we re-check that that user still holds ``inboxes.manage`` before
    writing anything. An expired or forged state stores nothing.

    Always answers with a small page rather than a redirect: the flow runs in
    a popup opened by the settings modal, so the page reports the result back
    to the opener and closes itself, leaving the operator's half-filled form
    intact behind it.
    """
    if error:
        # User declined at the provider, or the provider rejected the request.
        return _oauth_result_page(False, "Mailbox connection was cancelled.")

    try:
        payload = email_oauth.decode_state(state)
    except email_oauth.EmailOAuthError:
        return _oauth_result_page(False, "This connection link has expired.")

    if not code:
        return _oauth_result_page(False, "The provider returned no authorization code.")

    inbox_id = int(payload.get("inbox_id") or 0)
    user_id = int(payload.get("user_id") or 0)
    provider_key = str(payload.get("provider") or "")

    inbox = await UcInbox.find(db, inbox_id)
    user = await User.find(db, user_id)
    if not inbox or not user or not user.is_active:
        return _oauth_result_page(False, "This inbox is no longer available.")
    if inbox.carrier_id is None or not await has_carrier_permission(
        db, user, inbox.carrier_id, _MANAGE_PERMISSION
    ):
        return _oauth_result_page(
            False, "You no longer have permission to manage this inbox."
        )

    try:
        tokens = await email_oauth.exchange_code(provider_key=provider_key, code=code)
    except Exception:
        # Catch-all rather than just EmailOAuthError: a network blip or a
        # malformed provider response must still close the popup with a
        # readable message instead of rendering a 500 page inside it.
        logger.warning(
            "email_oauth_exchange_failed",
            inbox_id=inbox_id,
            provider=provider_key,
            exc_info=True,
        )
        return _oauth_result_page(
            False, "The mail provider rejected the connection. Please try again."
        )

    if not tokens.get("refresh_token"):
        # Without a refresh token the connection dies at the first expiry —
        # better to fail loudly now than to look connected and stop polling
        # an hour later.
        return _oauth_result_page(
            False,
            "The provider didn't grant offline access. Remove Fleetmule from "
            "the account's connected apps and try again.",
        )

    # Both providers resolve this with an API call, so it can hit the network —
    # keep it off the event loop.
    account_email = await asyncio.to_thread(
        resolve_oauth_account_email, provider_key, tokens
    )
    # Nothing is stored for a mailbox another inbox already receives on: the
    # grant would make this one a second receiver of that carrier's mail.
    # Re-authorising the mailbox the inbox already has is not a new claim.
    if (
        account_email
        and normalize_email(account_email) != identifiers_of(inbox).email
        and await identifier_held_elsewhere(
            db, "email", account_email, inbox_id=inbox.id
        )
    ):
        return _oauth_result_page(False, f"{InboxIdentifierTaken('email').detail}.")
    email_oauth.store_tokens(
        inbox,
        provider_key=provider_key,
        tokens=tokens,
        account_email=account_email,
    )
    await inbox.save(db)
    logger.info(
        "email_oauth_connected",
        inbox_id=inbox.id,
        carrier_id=inbox.carrier_id,
        provider=provider_key,
        account_email_resolved=bool(account_email),
        user_id=user_id,
    )
    if not account_email:
        # The grant is kept — mail still flows — but an inbox with no address
        # can't be a carrier's default and won't match its own replies, and
        # saying "connected" flatly would hide that until something misfires.
        logger.warning(
            "email_oauth_account_email_unresolved",
            inbox_id=inbox.id,
            provider=provider_key,
        )
        return _oauth_result_page(
            True,
            "Connected, but the mailbox address couldn't be read. Reconnect and "
            "approve every permission the sign-in asks for.",
            inbox_id=inbox.id,
        )
    return _oauth_result_page(True, f"Connected {account_email}.", inbox_id=inbox.id)


def _oauth_result_page(
    ok: bool, message: str, *, inbox_id: int | None = None
) -> HTMLResponse:
    """Render the popup's closing page.

    The result is handed to the opener via ``postMessage`` targeted at the
    configured frontend origin, and the window closes itself. If the popup was
    opened in a way that leaves no opener, the message stays on screen so the
    operator can close the tab and refresh the modal manually.
    """
    settings = get_settings()
    origin = (settings.FRONTEND_BASE_URL or "").rstrip("/")
    safe_message = html.escape(message)
    payload = json.dumps(
        {
            "source": "fleetmule-email-oauth",
            "status": "connected" if ok else "error",
            "message": message,
            "inbox_id": inbox_id,
        }
    )
    body = f"""<!doctype html>
<meta charset="utf-8">
<title>{"Mailbox connected" if ok else "Connection failed"}</title>
<body style="font-family:system-ui,sans-serif;padding:2rem;text-align:center">
  <p>{safe_message}</p>
  <p style="color:#666;font-size:.875rem">You can close this window.</p>
  <script>
    (function () {{
      var payload = {payload};
      try {{
        if (window.opener) {{
          window.opener.postMessage(payload, {json.dumps(origin or "*")});
        }}
      }} catch (e) {{}}
      setTimeout(function () {{ window.close(); }}, 400);
    }})();
  </script>
</body>"""
    return HTMLResponse(content=body)


@router.get("/{inbox_id}", response_model=InboxRead)
async def get_inbox(
    inbox_id: int,
    current_user: CurrentUser,
    scope: UcCarrierScope,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Get a single inbox by ID, scoped by the caller's carrier access."""
    inbox = await UcInbox.find(db, inbox_id)
    if not inbox:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inbox not found"
        )
    in_scope = (
        inbox.carrier_id in scope.carrier_ids
        if inbox.carrier_id is not None
        else scope.include_null
    )
    if not in_scope:
        # 404 rather than 403 — don't leak existence across tenants.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inbox not found"
        )
    return inbox


@router.patch("/{inbox_id}", response_model=InboxReadWithChannels)
async def update_inbox(
    inbox_id: int,
    body: InboxUpdate,
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Update an existing inbox.

    All users can update only inboxes whose ``carrier_id`` they hold
    ``inboxes.manage`` on, and cannot move an inbox to a different carrier.

    Optionally accepts a ``channels`` payload (per-channel SMTP / Twilio /
    Telegram config) so the settings modal can save the whole form in
    one PATCH.

    Re-runs voice provisioning when ``phone_number`` or ``carrier_id``
    changes, when the phone channel config is touched, or when the inbox
    is voice-capable but still missing a ``twiml_app_sid`` (typically
    recovers from a prior failure).
    """
    inbox = await UcInbox.find(db, inbox_id)
    if not inbox:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inbox not found"
        )

    # Permission gate: primary inboxes (carrier_id IS NULL) are managed
    # via the residual super_admin/admin privilege over NULL-carrier rows.
    # Carrier-scoped inboxes require `inboxes.manage` on the owning carrier
    # for every user — no admin bypass per RBAC v2.
    if inbox.carrier_id is None:
        if current_user.role not in (
            SystemRoleEnum.super_admin,
            SystemRoleEnum.admin,
        ):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Inbox not found"
            )
    else:
        allowed = await has_carrier_permission(
            db, current_user, inbox.carrier_id, _MANAGE_PERMISSION
        )
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="No inbox management permission for this carrier",
            )

    # Reassigning an inbox to a different carrier is not supported via
    # this endpoint — applies uniformly to every user.
    updates_preview = body.model_dump(exclude_unset=True)
    if (
        "carrier_id" in updates_preview
        and updates_preview["carrier_id"] != inbox.carrier_id
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot change the carrier of an inbox",
        )

    previous_phone = inbox.phone_number
    previous_carrier_id = inbox.carrier_id
    previous_identifiers = identifiers_of(inbox)

    updates = body.model_dump(exclude_unset=True)
    incoming_defaults = updates.pop("channel_defaults", None)
    incoming_role_perms = updates.pop("channel_role_permissions", None)
    incoming_channels = updates.pop("channels", None)

    _merge_channel_defaults(inbox, incoming_defaults)
    _merge_channel_role_permissions(inbox, incoming_role_perms)

    for field, value in updates.items():
        setattr(inbox, field, value)

    channels_touched = _apply_channel_updates(inbox, incoming_channels)
    await assert_identifiers_available(db, inbox, before=previous_identifiers)

    await inbox.save(db)
    logger.info(
        "inbox_updated",
        inbox_id=inbox.id,
        channels_touched=sorted(channels_touched),
    )

    voice_identity_changed = (
        inbox.phone_number != previous_phone or inbox.carrier_id != previous_carrier_id
    )
    needs_provisioning = (
        voice_identity_changed
        or CHANNEL_PHONE in channels_touched
        or (inbox.phone_number and not inbox.twiml_app_sid)
    )
    if needs_provisioning:
        await _provision_if_applicable(db, inbox)
    return _to_inbox_with_channels(inbox)


@router.delete("/{inbox_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_inbox(
    inbox_id: int,
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
) -> None:
    """Delete a custom carrier inbox.

    Gated like the channel/update endpoints: the caller must hold
    ``inboxes.manage`` on the owning carrier. The platform primary inbox
    (``carrier_id IS NULL`` / ``type == primary``) is a singleton and cannot
    be deleted here. Child rows (conversations, messages, channel configs)
    cascade via their ``ondelete=CASCADE`` foreign keys.
    """
    inbox = await _load_inbox_for_manage(inbox_id, current_user, db)

    if inbox.carrier_id is None or inbox.type == UcInboxType.primary:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The platform primary inbox cannot be deleted",
        )

    carrier_id = inbox.carrier_id
    await inbox.delete(db)

    # Deleting the default must not leave the carrier without one — re-home it
    # onto the oldest remaining inbox (a no-op when none are left).
    promoted = await ensure_carrier_default(db, carrier_id)
    await db.commit()

    # The RingCentral subscription was made for this inbox alone; a Twilio
    # number's webhook, a mailbox or a Telegram group may still be the
    # carrier's elsewhere and is left as it is.
    await release_ringcentral_subscription(inbox)

    logger.info(
        "inbox_deleted",
        inbox_id=inbox_id,
        carrier_id=carrier_id,
        user_id=current_user.id,
        promoted_default_inbox_id=promoted.id if promoted else None,
    )


@router.post("/{inbox_id}/set-default", response_model=InboxReadWithChannels)
async def set_default_inbox(
    inbox_id: int,
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Make this inbox the carrier's default, clearing the previous one.

    The default is the address the carrier's compliance mail (PEV requests,
    new-hire insurance notices) is sent from, which also decides where the
    replies thread. Gated like the other management endpoints.
    """
    inbox = await _load_inbox_for_manage(inbox_id, current_user, db)

    if inbox.carrier_id is None or inbox.type == UcInboxType.primary:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The platform primary inbox cannot be a carrier default",
        )

    await ensure_carrier_default(db, inbox.carrier_id, prefer_inbox_id=inbox.id)
    await db.commit()
    await db.refresh(inbox)

    logger.info(
        "inbox_default_set",
        inbox_id=inbox.id,
        carrier_id=inbox.carrier_id,
        user_id=current_user.id,
    )
    return _to_inbox_with_channels(inbox)


_VALID_CHANNELS = {CHANNEL_EMAIL, CHANNEL_TELEGRAM, CHANNEL_PHONE}

# Email-channel keys owned by the OAuth flow. Clients never write these — see
# the strip in :func:`update_inbox_channel`.
_EMAIL_OAUTH_KEYS = frozenset(
    {
        "auth_method",
        "oauth_provider",
        "oauth_access_token",
        "oauth_refresh_token",
        "oauth_expires_at",
        "oauth_account_email",
        "oauth_connected_at",
        "oauth_scopes",
    }
)


async def _load_inbox_for_manage(
    inbox_id: int,
    current_user: Any,
    db: AsyncSession,
) -> UcInbox:
    """Load an inbox and assert the caller can manage its channels.

    Mirrors the gating in :func:`update_inbox`: primary inboxes
    (``carrier_id IS NULL``) are managed via the residual
    super_admin/admin privilege; carrier-scoped inboxes require
    ``inboxes.manage`` on the owning carrier for every user — no admin
    bypass per RBAC v2.
    """
    inbox = await UcInbox.find(db, inbox_id)
    if not inbox:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Inbox not found"
        )

    if inbox.carrier_id is None:
        if current_user.role not in (
            SystemRoleEnum.super_admin,
            SystemRoleEnum.admin,
        ):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Inbox not found"
            )
        return inbox

    allowed = await has_carrier_permission(
        db, current_user, inbox.carrier_id, _MANAGE_PERMISSION
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No inbox management permission for this carrier",
        )
    return inbox


@router.get("/{inbox_id}/channels", response_model=InboxChannelsRead)
async def get_inbox_channels(
    inbox_id: int,
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Return per-channel configuration with sensitive fields masked."""
    inbox = await _load_inbox_for_manage(inbox_id, current_user, db)
    view = get_channels_view(inbox)
    return InboxChannelsRead(
        email=view.get(CHANNEL_EMAIL),
        telegram=view.get(CHANNEL_TELEGRAM),
        phone=view.get(CHANNEL_PHONE),
    )


@router.put("/{inbox_id}/channels/{channel}", response_model=InboxChannelsRead)
async def update_inbox_channel(
    inbox_id: int,
    channel: str,
    body: ChannelUpdateBody,
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Update a single channel's configuration.

    The body may either be a flat object of fields *or* an envelope with a
    ``config`` key — both shapes are accepted to keep the front-end side
    flexible.  Sensitive fields are encrypted server-side; the response
    re-renders the masked view for all three channels.
    """
    if channel not in _VALID_CHANNELS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown channel '{channel}'",
        )

    inbox = await _load_inbox_for_manage(inbox_id, current_user, db)

    # Accept ``{ ...fields }`` or ``{ "config": {...} }`` for ergonomics.
    payload: dict[str, Any] = body.model_dump(exclude_unset=True)
    if "config" in payload and isinstance(payload["config"], dict):
        incoming = payload["config"]
    else:
        incoming = {k: v for k, v in payload.items() if k != "config"}

    if channel == CHANNEL_EMAIL:
        # This body is deliberately schema-free (``extra="allow"``), so drop
        # the OAuth-managed keys explicitly — a mailbox grant is only ever
        # written by the consent callback and cleared by the disconnect route.
        incoming = {k: v for k, v in incoming.items() if k not in _EMAIL_OAUTH_KEYS}

    previous_identifiers = identifiers_of(inbox)
    set_channel_config(inbox, channel, incoming)

    # Email channel mutation can change ``inbox.email`` (forwarding address)
    # and may need voice provisioning if the operator updates phone metadata.
    if channel == CHANNEL_PHONE:
        # Mirror the provider-specific number into the canonical column so
        # existing voice provisioning continues to work without a schema
        # change. The RC field wins when present (the operator just edited
        # an RC inbox); otherwise we fall back to the Twilio field.
        new_phone = incoming.get("ringcentral_phone_number") or incoming.get(
            "twilio_phone_number"
        )
        if isinstance(new_phone, str) and new_phone:
            inbox.phone_number = new_phone

    await assert_identifiers_available(db, inbox, before=previous_identifiers)
    await inbox.save(db)
    logger.info(
        "inbox_channel_updated",
        inbox_id=inbox.id,
        channel=channel,
        carrier_id=inbox.carrier_id,
    )

    # Re-provision Twilio whenever the phone channel is touched — the
    # operator may have edited credentials, the phone number, or both.
    # ``provision_voice_for_inbox`` is idempotent so repeated saves
    # without changes are no-ops on Twilio.
    if channel == CHANNEL_PHONE:
        await _provision_if_applicable(db, inbox)

    view = get_channels_view(inbox)
    return InboxChannelsRead(
        email=view.get(CHANNEL_EMAIL),
        telegram=view.get(CHANNEL_TELEGRAM),
        phone=view.get(CHANNEL_PHONE),
    )


@router.post(
    "/{inbox_id}/channels/email/oauth/authorize",
    response_model=EmailOAuthAuthorizeRead,
)
async def start_email_oauth(
    inbox_id: int,
    body: EmailOAuthAuthorizeRequest,
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Begin a one-click mailbox connection and return the consent URL.

    The caller opens the returned URL in a popup; the provider redirects back
    to the unauthenticated callback, which carries the caller's identity in the
    signed ``state`` this mints. Consent is bound to a carrier-scoped inbox, so
    the platform primary inbox is out of scope.
    """
    inbox = await _load_inbox_for_manage(inbox_id, current_user, db)
    if inbox.carrier_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The platform primary inbox cannot connect a carrier mailbox",
        )
    if not email_oauth.provider_configured(body.provider):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="This mail provider is not available on this environment",
        )

    state = email_oauth.build_state(
        inbox_id=inbox.id, user_id=current_user.id, provider=body.provider
    )
    try:
        url = email_oauth.build_authorization_url(
            provider_key=body.provider, state=state
        )
    except email_oauth.EmailOAuthError as exc:
        logger.warning(
            "email_oauth_authorize_unavailable",
            provider=body.provider,
            reason=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="This mail provider is not available on this environment",
        ) from exc

    logger.info(
        "email_oauth_authorize_started",
        inbox_id=inbox.id,
        carrier_id=inbox.carrier_id,
        provider=body.provider,
        user_id=current_user.id,
    )
    return EmailOAuthAuthorizeRead(authorization_url=url)


@router.delete("/{inbox_id}/channels/email/oauth", response_model=InboxChannelsRead)
async def disconnect_email_oauth(
    inbox_id: int,
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Drop the inbox's mailbox grant *and* the configuration it came with.

    Disconnecting leaves the email channel unconfigured rather than pre-filling
    the manual form from the connection being removed — see
    :func:`clear_email_mailbox`.  Revocation at the provider is attempted first
    but never blocks: the local grant is cleared either way, so a provider
    outage can't strand an operator on a connection they're trying to remove.
    """
    inbox = await _load_inbox_for_manage(inbox_id, current_user, db)

    await asyncio.to_thread(email_oauth.revoke_tokens, inbox)
    clear_email_mailbox(inbox)
    await inbox.save(db)

    logger.info(
        "email_oauth_disconnected",
        inbox_id=inbox.id,
        carrier_id=inbox.carrier_id,
        user_id=current_user.id,
    )
    view = get_channels_view(inbox)
    return InboxChannelsRead(
        email=view.get(CHANNEL_EMAIL),
        telegram=view.get(CHANNEL_TELEGRAM),
        phone=view.get(CHANNEL_PHONE),
    )


@router.get(
    "/{inbox_id}/channels/phone/ringcentral/status",
    response_model=RingCentralConnectionRead,
)
async def get_ringcentral_connection_status(
    inbox_id: int,
    current_user: CurrentUser,
    db: AsyncSession = Depends(get_uc_db),
) -> Any:
    """Ask RingCentral whether this inbox's saved connection is live.

    Saving the phone channel never fails on a RingCentral problem (see
    :func:`_provision_if_applicable`), so this is how the settings modal finds
    out whether the credentials are accepted and the webhook is registered.
    Each call signs in to RingCentral, so it is fetched on demand, not polled.
    """
    inbox = await _load_inbox_for_manage(inbox_id, current_user, db)
    return await check_ringcentral_connection(inbox)


def _merge_channel_defaults(inbox: UcInbox, incoming: dict[str, Any] | None) -> None:
    """Merge ``incoming`` channel defaults into ``additional_attributes``.

    ``channel_defaults`` is a virtual field that lives inside the
    ``additional_attributes`` JSON column, so we merge in rather than
    overwriting to keep the encrypted channel config under
    ``additional_attributes["channels"]`` and any sibling defaults intact.
    """
    if not incoming:
        return
    attrs = dict(inbox.additional_attributes or {})
    existing_defaults = dict(attrs.get("channel_defaults") or {})
    for channel_name, channel_prefs in incoming.items():
        if channel_prefs is None:
            continue
        existing_defaults[channel_name] = {
            **(existing_defaults.get(channel_name) or {}),
            **channel_prefs,
        }
    attrs["channel_defaults"] = existing_defaults
    inbox.additional_attributes = attrs


def _merge_channel_role_permissions(
    inbox: UcInbox, incoming: dict[str, Any] | None
) -> None:
    """Merge ``incoming`` per-role channel access into ``additional_attributes``.

    ``channel_role_permissions`` is a ``{channel: {role_name: bool}}`` map that
    lives inside the ``additional_attributes`` JSON column, so we merge per
    channel rather than overwriting — toggling one channel leaves the others
    (and the encrypted channel config under ``["channels"]``) untouched.
    """
    if not incoming:
        return
    attrs = dict(inbox.additional_attributes or {})
    existing = dict(attrs.get("channel_role_permissions") or {})
    for channel_name, role_map in incoming.items():
        if role_map is None:
            continue
        existing[channel_name] = {
            **(existing.get(channel_name) or {}),
            **role_map,
        }
    attrs["channel_role_permissions"] = existing
    inbox.additional_attributes = attrs


def _apply_channel_updates(inbox: UcInbox, incoming: dict[str, Any] | None) -> set[str]:
    """Apply per-channel config blocks from a combined create/update body.

    Returns the set of channel names that were touched so callers can
    decide whether to (re-)provision Twilio.  The phone number is mirrored
    onto ``inbox.phone_number`` whenever the phone channel is set so the
    canonical column stays in sync.
    """
    if not incoming:
        return set()
    touched: set[str] = set()
    for channel in (CHANNEL_EMAIL, CHANNEL_TELEGRAM, CHANNEL_PHONE):
        cfg = incoming.get(channel)
        if cfg is None:
            continue
        set_channel_config(inbox, channel, cfg)
        touched.add(channel)
        if channel == CHANNEL_PHONE:
            # Either provider's phone field can drive the canonical column.
            new_phone = cfg.get("ringcentral_phone_number") or cfg.get(
                "twilio_phone_number"
            )
            if isinstance(new_phone, str) and new_phone:
                inbox.phone_number = new_phone
    return touched


def _to_inbox_with_channels(inbox: UcInbox) -> InboxReadWithChannels:
    """Build the combined response (inbox row + masked channels view)."""
    inbox_data = InboxRead.model_validate(inbox).model_dump()
    view = get_channels_view(inbox)
    channels = InboxChannelsRead(
        email=view.get(CHANNEL_EMAIL),
        telegram=view.get(CHANNEL_TELEGRAM),
        phone=view.get(CHANNEL_PHONE),
    )
    return InboxReadWithChannels(**inbox_data, channels=channels)


async def _provision_if_applicable(db: AsyncSession, inbox: UcInbox) -> None:
    """Provision voice for the inbox's active phone provider.

    Best-effort: all errors are swallowed and logged so a provider outage
    doesn't block inbox CRUD. The inbox row is saved with whatever
    provisioning state was resolved; the operator can re-save to retry.
    """
    settings = get_settings()
    base_url = settings.API_BASE_URL
    if not base_url:
        logger.info(
            "inbox_voice_provision_skipped",
            reason="API_BASE_URL not set",
            inbox_id=inbox.id,
        )
        return

    if get_phone_provider(inbox) == PHONE_PROVIDER_RINGCENTRAL:
        await provision_ringcentral_subscription(
            db=db,
            inbox=inbox,
            settings=settings,
            base_url=base_url,
        )
        return

    await provision_voice_for_inbox(
        db=db,
        inbox=inbox,
        settings=settings,
        base_url=base_url,
    )
