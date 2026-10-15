"""RingCentral provider — JWT auth, SMS, voice (RingOut + WebRTC), webhook subscriptions.

RC-side equivalent of ``twilio_provider.py``. Unlike Twilio there is no
platform-level RC account: the service **must** be bound to a custom
``UcInbox`` carrying the carrier's own JWT credentials in the phone
channel config. Provider selection happens upstream via
``inbox_channels.get_phone_provider``.
"""

from __future__ import annotations

import json
import time
from typing import Any
from urllib.parse import urlsplit

import httpx
import structlog
from fleetmule_core.integrations.sms.base import BaseSmsService
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType

logger = structlog.get_logger()

_PLACEHOLDER_VALUES = {"", "PLACEHOLDER", "placeholder", "your_value_here"}
_DEFAULT_TIMEOUT = httpx.Timeout(15.0, connect=5.0)

# Webhook event filters. RingCentral rejects the ENTIRE subscription with
# CMN-101 if any single filter is invalid, so this list must contain only
# filters the account/app actually supports. Verified against the live API:
#   - ``message-store/instant?type=MMS`` is NOT a valid instant type (MMS is
#     delivered through the SMS/message-store events), and
#   - ``account/~/recording`` is not a valid standalone event filter
#     (recording availability rides along on the telephony/sessions event).
# Both were rejected with CMN-101 and have been removed. The remaining three
# cover inbound SMS, the full call lifecycle, and detailed presence.
DEFAULT_EVENT_FILTERS: tuple[str, ...] = (
    "/restapi/v1.0/account/~/extension/~/message-store/instant?type=SMS",
    "/restapi/v1.0/account/~/extension/~/telephony/sessions",
    "/restapi/v1.0/account/~/extension/~/presence?detailedTelephonyState=true",
)


class RingCentralServiceError(Exception):
    """Base exception for all RingCentral failures (voice and SMS)."""


class RingCentralNotConfiguredError(RingCentralServiceError):
    """Raised when RC credentials are missing or contain placeholder values."""


class RingCentralAuthenticationError(RingCentralServiceError):
    """Raised when RC rejects the JWT or the access token expires."""


class RingCentralInvalidNumberError(RingCentralServiceError):
    """Raised when the destination phone number is invalid or unreachable."""


class RingCentralDeliveryError(RingCentralServiceError):
    """Catch-all for other RC API errors."""


def _is_filled(value: str | None) -> bool:
    return bool(value) and value not in _PLACEHOLDER_VALUES


def has_ringcentral_phone_config(inbox: UcInbox) -> bool:
    """Return True when a custom inbox has its own RingCentral credentials.

    The RC equivalent of ``twilio_provider.has_phone_config``. The primary
    inbox always reports False because it falls back to platform settings.
    """
    if inbox.type == UcInboxType.primary:
        return False

    from src.services.unifiedchat_service.inbox_channels import (
        get_ringcentral_credentials,
    )

    creds = get_ringcentral_credentials(inbox)
    return (
        _is_filled(creds.get("ringcentral_client_id"))
        and _is_filled(creds.get("ringcentral_client_secret"))
        and _is_filled(creds.get("ringcentral_jwt"))
    )


class RingCentralService:
    """REST adapter for RingCentral SMS + Voice over JWT auth.

    Always bound to a custom ``UcInbox``. There is no platform-level RC
    account — primary inboxes never use this service. Access tokens are
    cached in-memory per instance until shortly before they expire
    (RingCentral access tokens TTL is one hour).
    """

    def __init__(self, inbox: UcInbox) -> None:
        if inbox.type == UcInboxType.primary:
            raise RingCentralNotConfiguredError(
                "RingCentral is only available on custom inboxes; the "
                "primary inbox has no per-carrier credentials."
            )
        self._inbox: UcInbox = inbox
        self._access_token: str | None = None
        self._access_token_expires_at: float = 0.0
        self._creds_cache: dict[str, str] | None = None

    # ------------------------------------------------------------------
    # Credential resolution
    # ------------------------------------------------------------------
    def _resolve_credentials(self) -> dict[str, str]:
        if self._creds_cache is not None:
            return self._creds_cache
        from src.services.unifiedchat_service.inbox_channels import (
            get_ringcentral_credentials,
        )

        creds = get_ringcentral_credentials(self._inbox)
        self._creds_cache = creds
        return creds

    def is_configured(self) -> bool:
        creds = self._resolve_credentials()
        return all(
            _is_filled(creds.get(k))
            for k in (
                "ringcentral_server_url",
                "ringcentral_client_id",
                "ringcentral_client_secret",
                "ringcentral_jwt",
            )
        )

    @property
    def server_url(self) -> str:
        return (self._resolve_credentials().get("ringcentral_server_url") or "").rstrip(
            "/"
        )

    @property
    def from_number(self) -> str:
        return self._resolve_credentials().get("ringcentral_phone_number") or ""

    @property
    def extension(self) -> str:
        return self._resolve_credentials().get("ringcentral_extension") or "~"

    @property
    def webhook_verification_token(self) -> str:
        return (
            self._resolve_credentials().get("ringcentral_webhook_verification_token")
            or ""
        )

    # ------------------------------------------------------------------
    # Auth
    # ------------------------------------------------------------------
    async def _get_access_token(self) -> str:
        # Refresh 30 seconds before expiry to ride out clock skew.
        if self._access_token and time.time() < self._access_token_expires_at - 30:
            return self._access_token

        creds = self._resolve_credentials()
        if not self.is_configured():
            raise RingCentralNotConfiguredError(
                "RingCentral credentials are not configured for this inbox."
            )

        client_id = creds["ringcentral_client_id"]
        client_secret = creds["ringcentral_client_secret"]
        jwt = creds["ringcentral_jwt"]

        url = f"{self.server_url}/restapi/oauth/token"
        async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
            response = await client.post(
                url,
                auth=(client_id, client_secret),
                data={
                    "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                    "assertion": jwt,
                },
                headers={"Accept": "application/json"},
            )

        # A wrong client id/secret is a 401 (``invalid_client``). A JWT RC no
        # longer honours (revoked, expired, issued for another app) is an OAuth
        # ``invalid_grant`` / ``unauthorized_client``, which a token endpoint
        # answers with 400 (RFC 6749 §5.2). Either way RC refused the credentials.
        if response.status_code in (400, 401, 403):
            logger.error(
                "rc_auth_failed",
                status=response.status_code,
                body=response.text[:200],
            )
            raise RingCentralAuthenticationError(
                f"RingCentral JWT authentication failed: {response.status_code}"
            )
        if response.status_code >= 400:
            logger.error(
                "rc_token_request_failed",
                status=response.status_code,
                body=response.text[:200],
            )
            raise RingCentralDeliveryError(
                f"RingCentral token request failed: {response.status_code}"
            )

        payload = response.json()
        token = payload.get("access_token")
        expires_in = int(payload.get("expires_in") or 3600)
        if not token:
            raise RingCentralDeliveryError(
                "RingCentral token response missing access_token"
            )
        self._access_token = token
        self._access_token_expires_at = time.time() + expires_in
        return token

    async def authenticate(self) -> None:
        """Sign in with the stored credentials, raising if RC won't issue a token.

        ``RingCentralAuthenticationError`` means RC refused them; any other
        failure means RC could not be asked. The token is kept on the instance,
        so a request made right after reuses it.
        """
        await self._get_access_token()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: Any | None = None,
        params: dict[str, Any] | None = None,
    ) -> httpx.Response:
        token = await self._get_access_token()
        url = f"{self.server_url}{path}"
        async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
            return await client.request(
                method,
                url,
                json=json,
                params=params,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                },
            )

    # ------------------------------------------------------------------
    # SMS
    # ------------------------------------------------------------------
    async def send_sms(
        self,
        to_phone: str,
        body: str,
        from_phone: str | None = None,
    ) -> dict[str, Any]:
        """Send an outbound SMS. Returns the parsed RC message resource.

        The resource looks like::
            {"id": "1234567", "uri": "...", "type": "SMS", ...}

        Mirrors the contract of ``TwilioService.send_sms`` so the caller can
        treat the returned object as having an ``.id`` /``.sid`` we record
        on the UcMessage.
        """
        if not to_phone:
            raise RingCentralInvalidNumberError("No destination phone number provided")

        from_number = from_phone or self.from_number
        if not _is_filled(from_number):
            raise RingCentralNotConfiguredError(
                "RingCentral from-number is not configured."
            )

        formatted_to = BaseSmsService.format_phone_number(to_phone)
        formatted_from = BaseSmsService.format_phone_number(from_number)

        path = f"/restapi/v1.0/account/~/extension/{self.extension}/sms"
        payload = {
            "from": {"phoneNumber": formatted_from},
            "to": [{"phoneNumber": formatted_to}],
            "text": body,
        }
        response = await self._request("POST", path, json=payload)
        return self._handle_response(response, action="sms_send", to=formatted_to)

    async def send_mms(
        self,
        to_phone: str,
        body: str,
        attachments: list[tuple[str, bytes, str]],
        from_phone: str | None = None,
    ) -> dict[str, Any]:
        """Send an outbound MMS via the multipart ``/mms`` endpoint.

        ``attachments`` is a list of ``(filename, content, mime_type)``.
        RingCentral caps a message at 1.5 MB total across at most 10
        attachments. Returns the parsed RC message resource (same shape as
        :meth:`send_sms`).
        """
        if not to_phone:
            raise RingCentralInvalidNumberError("No destination phone number provided")
        if not attachments:
            raise RingCentralDeliveryError("No media attachments provided for MMS")

        from_number = from_phone or self.from_number
        if not _is_filled(from_number):
            raise RingCentralNotConfiguredError(
                "RingCentral from-number is not configured."
            )

        formatted_to = BaseSmsService.format_phone_number(to_phone)
        formatted_from = BaseSmsService.format_phone_number(from_number)

        request_payload = json.dumps(
            {
                "from": {"phoneNumber": formatted_from},
                "to": [{"phoneNumber": formatted_to}],
                "text": body or "",
            }
        )
        # RC multipart/form-data: a JSON ``request`` part plus one ``attachment``
        # part per file (matches the documented cURL ``-F`` form).
        files: list[tuple[str, tuple[str | None, bytes | str, str]]] = [
            ("request", (None, request_payload, "application/json")),
        ]
        for filename, content, mime in attachments:
            files.append(
                ("attachment", (filename, content, mime or "application/octet-stream"))
            )

        token = await self._get_access_token()
        path = f"/restapi/v1.0/account/~/extension/{self.extension}/mms"
        url = f"{self.server_url}{path}"
        async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
            response = await client.post(
                url,
                files=files,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                },
            )
        return self._handle_response(response, action="mms_send", to=formatted_to)

    async def fetch_attachment_media(self, uri: str) -> bytes:
        """Download an inbound MMS attachment's bytes from its RC ``uri``.

        ``uri`` is the absolute, account-scoped URL RC provides on the message
        attachment; only the bearer token is required.
        """
        token = await self._get_access_token()
        async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
            response = await client.get(
                uri, headers={"Authorization": f"Bearer {token}"}
            )
        if response.status_code >= 400:
            raise RingCentralDeliveryError(
                f"RingCentral attachment fetch failed: {response.status_code}"
            )
        return response.content

    # ------------------------------------------------------------------
    # Voice — RingOut (server-initiated) and WebRTC (browser-initiated)
    # ------------------------------------------------------------------
    async def initiate_ringout(
        self,
        to_phone: str,
        from_phone: str | None = None,
        caller_id: str | None = None,
    ) -> dict[str, Any]:
        """Place a server-initiated 2-leg call via RingOut.

        RC will first dial ``from_phone`` (the operator's phone) then bridge
        to ``to_phone`` (the contact) when the operator picks up. Returned
        payload contains an ``id`` that we record on the UcMessage. Used as
        a fallback when the operator's browser has no active WebRTC session.
        """
        if not to_phone:
            raise RingCentralInvalidNumberError("No destination phone number provided")

        from_number = from_phone or self.from_number
        if not _is_filled(from_number):
            raise RingCentralNotConfiguredError(
                "RingCentral from-number is not configured."
            )

        formatted_to = BaseSmsService.format_phone_number(to_phone)
        formatted_from = BaseSmsService.format_phone_number(from_number)
        formatted_caller_id = BaseSmsService.format_phone_number(
            caller_id or formatted_from
        )

        path = f"/restapi/v1.0/account/~/extension/{self.extension}/ring-out"
        payload = {
            "from": {"phoneNumber": formatted_from},
            "to": {"phoneNumber": formatted_to},
            "callerId": {"phoneNumber": formatted_caller_id},
            "playPrompt": False,
        }
        response = await self._request("POST", path, json=payload)
        return self._handle_response(
            response, action="ringout_initiate", to=formatted_to
        )

    async def transfer_call(
        self,
        session_id: str,
        party_id: str,
        *,
        extension_number: str | None = None,
        phone_number: str | None = None,
    ) -> dict[str, Any]:
        """Blind-transfer one party of a live telephony session (Call Control).

        This is the RingCentral analogue of Twilio's mid-call "switch": all
        operators on an inbox register softphones against the *same* RC
        extension, so transferring the **caller** party back to that extension
        (or the inbox DID) re-rings every other registered device — RC forks
        the fresh INVITE — while the operator who initiated the transfer drops
        out of the bridge. ``party_id`` is the inbound caller party we stamped
        on the message at ring time (``content_attributes.data.party_id``).

        Exactly one of ``extension_number`` / ``phone_number`` must be given.
        """
        if not session_id or not party_id:
            raise RingCentralInvalidNumberError(
                "Missing telephony session or party id for transfer"
            )
        target: dict[str, str] = {}
        if extension_number:
            target["extensionNumber"] = extension_number
        elif phone_number:
            target["phoneNumber"] = BaseSmsService.format_phone_number(phone_number)
        else:
            raise RingCentralInvalidNumberError("No transfer target provided")

        path = (
            f"/restapi/v1.0/account/~/telephony/sessions/{session_id}"
            f"/parties/{party_id}/transfer"
        )
        response = await self._request("POST", path, json=target)
        return self._handle_response(response, action="call_transfer")

    async def provision_sip(self) -> dict[str, Any]:
        """Provision SIP credentials for the RingCentral Web Phone SDK.

        Calls ``POST /restapi/v1.0/client-info/sip-provision`` requesting a
        WebSocket (WSS) transport. The response's ``sipInfo[0]`` carries the
        domain, authorization id, SIP password and WSS proxy the browser's
        ``ringcentral-web-phone`` needs to register a softphone — an OAuth
        bearer token alone is **not** sufficient for the WebRTC SDK.

        RingCentral lets the browser reuse the returned ``sipInfo`` for a
        long time without re-provisioning, so this is effectively a
        per-session bootstrap rather than a value that rotates hourly.
        """
        path = "/restapi/v1.0/client-info/sip-provision"
        payload = {"sipInfo": [{"transport": "WSS"}]}
        response = await self._request("POST", path, json=payload)
        return self._handle_response(response, action="sip_provision")

    async def create_webrtc_credentials(self) -> dict[str, Any]:
        """Mint everything the RC Web Phone SDK needs to register a softphone.

        Returns the SIP provisioning payload (``sip_info`` = the WSS
        ``sipInfo[0]`` entry) alongside the OAuth token and inbox metadata.
        The browser constructs ``new WebPhone({ sipInfo })`` from
        ``sip_info``; the token is only incidental (the SDK doesn't need a
        long-living REST token once provisioned).
        """
        await self._get_access_token()
        provision = await self.provision_sip()
        sip_info_list = provision.get("sipInfo") or []
        sip_info = sip_info_list[0] if sip_info_list else {}
        return {
            "access_token": self._access_token,
            "expires_at": self._access_token_expires_at,
            "server_url": self.server_url,
            "from_number": self.from_number,
            "extension": self.extension,
            "sip_info": sip_info,
        }

    # ------------------------------------------------------------------
    # Subscriptions (auto-registered when the operator saves RC creds)
    # ------------------------------------------------------------------
    async def create_subscription(
        self,
        delivery_address: str,
        event_filters: tuple[str, ...] = DEFAULT_EVENT_FILTERS,
    ) -> dict[str, Any]:
        """Create a webhook subscription pointing at ``delivery_address``.

        Returns the parsed subscription resource; the caller should persist
        ``resource["id"]`` on the inbox so we can later delete or refresh
        the subscription.
        """
        path = "/restapi/v1.0/subscription"
        payload = {
            "eventFilters": list(event_filters),
            "deliveryMode": {
                "transportType": "WebHook",
                "address": delivery_address,
                **(
                    {"verificationToken": self.webhook_verification_token}
                    if self.webhook_verification_token
                    else {}
                ),
            },
            "expiresIn": 60 * 60 * 24 * 7,  # 7 days; RC max is 7 days
        }
        response = await self._request("POST", path, json=payload)
        return self._handle_response(response, action="subscription_create")

    async def get_subscription(self, subscription_id: str) -> dict[str, Any] | None:
        """Read a webhook subscription as RC currently holds it.

        The resource's ``status`` is ``Active`` while RC is delivering, and
        ``Suspended`` or ``Blacklisted`` once it has stopped (a webhook that
        keeps failing gets blacklisted). Returns ``None`` when RC no longer has
        the subscription (404), which is also how an expired one reads.
        """
        if not subscription_id:
            return None
        path = f"/restapi/v1.0/subscription/{subscription_id}"
        response = await self._request("GET", path)
        if response.status_code == 404:
            return None
        return self._handle_response(response, action="subscription_get")

    async def delete_subscription(self, subscription_id: str) -> None:
        if not subscription_id:
            return
        path = f"/restapi/v1.0/subscription/{subscription_id}"
        response = await self._request("DELETE", path)
        # RC returns 204 No Content; tolerate 404 as already-gone.
        if response.status_code not in (204, 404):
            logger.warning(
                "rc_subscription_delete_unexpected",
                status=response.status_code,
                body=response.text[:200],
            )

    async def renew_subscription(self, subscription_id: str) -> dict[str, Any] | None:
        """Extend an existing subscription's expiration by another 7 days.

        Returns the updated resource on success, or ``None`` when RC reports
        the subscription is gone (404) — callers should re-create in that
        case. Other failures raise so the renewal job can retry next tick.
        """
        if not subscription_id:
            return None
        path = f"/restapi/v1.0/subscription/{subscription_id}/renew"
        response = await self._request("POST", path)
        if response.status_code == 404:
            logger.info(
                "rc_subscription_renew_missing", subscription_id=subscription_id
            )
            return None
        return self._handle_response(response, action="subscription_renew")

    # ------------------------------------------------------------------
    # Recording / transcript fetch (full Twilio Voice Intelligence parity)
    # ------------------------------------------------------------------
    def recording_content_uri(self, recording_id: str) -> str:
        """Build the absolute media URL for a recording id.

        The telephony/sessions webhook only hands us the recording ``id``
        (on the party's ``recordings`` array), not a ``contentUri``. RC
        serves the audio at the account-scoped ``/recording/{id}/content``
        endpoint, which ``fetch_recording_media`` then GETs with a bearer
        token.
        """
        return (
            f"{self.server_url}/restapi/v1.0/account/~/recording/{recording_id}/content"
        )

    async def fetch_recording_media(self, recording_uri: str) -> bytes:
        """Download a recording's audio bytes from the RC ``contentUri``.

        ``recording_uri`` is the absolute URL RC sends in the webhook
        payload (``content`` field on the recording resource). It already
        contains the account scope so we only attach the bearer token.

        Callers read it off the call message's ``content_attributes``, which a
        message sent before the send route refused these keys may carry as its
        sender wrote them, so the URL is checked before a token is minted for
        it: the bearer token goes to RingCentral or nowhere.
        """
        if not self._is_own_media_url(recording_uri):
            raise RingCentralDeliveryError(
                "Refusing to fetch a recording from outside RingCentral"
            )
        token = await self._get_access_token()
        async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
            response = await client.get(
                recording_uri,
                headers={"Authorization": f"Bearer {token}"},
            )
        if response.status_code >= 400:
            raise RingCentralDeliveryError(
                f"RingCentral recording fetch failed: {response.status_code}"
            )
        return response.content

    def _is_own_media_url(self, url: str) -> bool:
        """RingCentral's own host over HTTPS: its API server, or its media host."""
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        server_host = (urlsplit(self.server_url).hostname or "").lower()
        return parts.scheme == "https" and (
            host.endswith(".ringcentral.com")
            or (bool(server_host) and host == server_host)
        )

    async def fetch_call_transcript(self, recording_id: str) -> dict[str, Any]:
        """Fetch the AI-generated transcript for a recording, if available.

        RingCentral's transcription product exposes the result at
        ``/restapi/v1.0/account/~/recording/{id}/transcription``. Returns
        the parsed resource or ``{}`` when the transcript isn't ready yet.
        """
        if not recording_id:
            return {}
        path = f"/restapi/v1.0/account/~/recording/{recording_id}/transcription"
        response = await self._request("GET", path)
        if response.status_code == 404:
            return {}
        return self._handle_response(response, action="transcript_fetch")

    # ------------------------------------------------------------------
    # Response handling
    # ------------------------------------------------------------------
    @staticmethod
    def _handle_response(
        response: httpx.Response, *, action: str, to: str | None = None
    ) -> dict[str, Any]:
        if response.status_code in (401, 403):
            raise RingCentralAuthenticationError(
                f"RingCentral authentication failed during {action}: "
                f"{response.status_code}"
            )
        if response.status_code == 400:
            body = response.text[:200]
            lowered = body.lower()
            if "phone" in lowered or "destination" in lowered:
                raise RingCentralInvalidNumberError(
                    f"Invalid or unreachable phone number {to or ''}: {body}".strip()
                )
        if response.status_code >= 400:
            logger.error(
                "rc_request_failed",
                action=action,
                status=response.status_code,
                body=response.text[:200],
            )
            raise RingCentralDeliveryError(
                f"RingCentral {action} failed: {response.status_code} "
                f"{response.text[:200]}"
            )
        if not response.content:
            return {}
        try:
            return response.json()
        except ValueError as exc:
            raise RingCentralDeliveryError(
                f"RingCentral {action} returned non-JSON response"
            ) from exc


def build_ringcentral_service_for_inbox(inbox: UcInbox) -> RingCentralService:
    """Build a RingCentral service bound to ``inbox``'s credentials.

    Not cached — credentials live on the inbox row, so a stale instance
    would silently keep using old creds after the operator edits them in
    the settings modal.
    """
    return RingCentralService(inbox=inbox)


__all__ = [
    "DEFAULT_EVENT_FILTERS",
    "RingCentralAuthenticationError",
    "RingCentralDeliveryError",
    "RingCentralInvalidNumberError",
    "RingCentralNotConfiguredError",
    "RingCentralService",
    "RingCentralServiceError",
    "build_ringcentral_service_for_inbox",
    "has_ringcentral_phone_config",
]
