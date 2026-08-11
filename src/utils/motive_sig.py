"""Motive webhook signature verification and OAuth state signing.

Two unrelated cryptographic concerns, both small enough to share a module:

1. ``verify_motive_signature`` — inbound webhook authentication. Motive signs
   with **HMAC-SHA1** (weaker than the SHA-256 used by Checkr/AgentMail, but
   it is what Motive specifies).
2. ``sign_state`` / ``verify_state`` — CSRF protection for the OAuth
   redirect, which leaves and re-enters the app.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time

import structlog

logger = structlog.get_logger(__name__)

#: An OAuth round trip is interactive but bounded — Motive's authorization
#: code itself expires in 10 minutes, so anything older is already useless.
STATE_TTL_SECONDS = 600


def verify_motive_signature(
    raw_body: bytes, signature: str | None, secret: str
) -> bool:
    """Verify the ``X-KT-Webhook-Signature`` header.

    Motive computes the HMAC-SHA1 hex digest of the raw JSON payload using
    the shared secret. Compared with ``hmac.compare_digest`` to avoid timing
    leaks.

    Args:
        raw_body:  Exact request bytes — never a re-serialised dict, which
                   would change whitespace and break the digest.
        signature: Header value, or None when absent.
        secret:    The 20-character shared secret stored for this carrier.
    """
    if not signature or not secret:
        return False
    expected = hmac.new(secret.encode(), raw_body, hashlib.sha1).hexdigest()
    return hmac.compare_digest(expected, signature.strip())


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _b64url_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + padding)


def sign_state(payload: dict, secret: str) -> str:
    """Sign an OAuth ``state`` payload.

    The state carries the carrier and user ids across the redirect. It is
    signed (not encrypted) — it holds no secret, but it MUST be tamper-proof
    so a third party cannot swap the carrier id and bind their Motive account
    to someone else's carrier.

    A random ``nonce`` is included so two otherwise-identical requests produce
    distinct states, which is what makes single-use enforcement meaningful.
    """
    body = dict(payload)
    body["iat"] = int(time.time())
    body["nonce"] = secrets.token_urlsafe(16)

    encoded = _b64url_encode(json.dumps(body, separators=(",", ":")).encode())
    signature = hmac.new(secret.encode(), encoded.encode(), hashlib.sha256).hexdigest()
    return f"{encoded}.{signature}"


def verify_state(state: str, secret: str) -> dict | None:
    """Verify a signed OAuth state and return its payload.

    Returns None when the state is malformed, has a bad signature, or is
    older than ``STATE_TTL_SECONDS``.

    Replay: this checks authenticity and freshness, NOT single use — the same
    state could be presented twice inside its TTL. That is acceptable here
    because the paired authorization code is single-use at Motive, so a
    replayed (state, code) pair fails at the token endpoint, and the callback
    upserts rather than duplicating the integration. If a future flow makes
    replay consequential, add a server-side spent-nonce set keyed on
    ``payload["nonce"]``.
    """
    if not state or "." not in state:
        return None

    encoded, _, signature = state.rpartition(".")
    expected = hmac.new(secret.encode(), encoded.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, signature):
        logger.warning("motive_oauth_state_bad_signature")
        return None

    try:
        payload = json.loads(_b64url_decode(encoded))
    except (ValueError, TypeError):
        logger.warning("motive_oauth_state_malformed")
        return None

    issued_at = payload.get("iat")
    if not isinstance(issued_at, int):
        return None
    if time.time() - issued_at > STATE_TTL_SECONDS:
        logger.warning("motive_oauth_state_expired")
        return None

    return payload
