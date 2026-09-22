"""Shared Svix-style webhook signature verification.

Resend signs every webhook (both transactional events and inbound
``email.received`` events) using the Svix protocol. The signature is sent
in the ``svix-signature`` header as space-separated ``v1,<base64_hmac>``
entries. See https://docs.svix.com/receiving/verifying-payloads/how

Lives at the package-neutral ``src/utils`` level so both the transactional
webhook endpoint and the UnifiedChat inbound webhook endpoint can share it
without importing across sibling endpoint modules.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import time

from src.utils.secret_compare import secrets_equal

# Reject deliveries whose timestamp is more than this many seconds off from
# now, to prevent replay attacks.
SVIX_TOLERANCE_SECONDS = 300  # 5 minutes


def verify_svix_signature(
    body: bytes,
    *,
    svix_id: str,
    svix_timestamp: str,
    svix_signature: str,
    secret: str,
) -> bool:
    """Verify a Svix-style webhook signature (used by Resend).

    *secret* is the raw signing key from the provider dashboard, typically
    prefixed with ``whsec_``.  The prefix is stripped before decoding the
    base64 key material.

    Returns ``True`` when at least one ``v1`` signature entry matches the
    expected HMAC-SHA256 over ``{svix_id}.{svix_timestamp}.{body}``.
    Also rejects stale timestamps (> 5 min) to prevent replay attacks.
    """
    # Validate timestamp freshness
    try:
        ts = int(svix_timestamp)
    except (ValueError, TypeError):
        return False
    if abs(time.time() - ts) > SVIX_TOLERANCE_SECONDS:
        return False

    # Decode the signing key (strip optional whsec_ prefix)
    raw_secret = secret.removeprefix("whsec_")
    try:
        key = base64.b64decode(raw_secret)
    except Exception:
        return False
    if len(key) < 16:
        # Reject misconfigured secrets with insufficient key material
        # (e.g. operator pasted just "whsec_" without the base64 payload)
        return False

    # Compute expected signature
    signed_content = f"{svix_id}.{svix_timestamp}.".encode() + body
    expected = base64.b64encode(
        hmac.new(key, signed_content, hashlib.sha256).digest()
    ).decode()

    # Check each v1 entry in the comma-separated signature header
    for entry in svix_signature.split(" "):
        parts = entry.split(",", 1)
        if len(parts) == 2 and parts[0] == "v1":
            if secrets_equal(parts[1], expected):
                return True
    return False


__all__ = ["SVIX_TOLERANCE_SECONDS", "verify_svix_signature"]
