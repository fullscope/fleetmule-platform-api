"""HMAC-SHA1 verification for Motive's ``X-KT-Webhook-Signature`` header."""

from __future__ import annotations

import hashlib
import hmac

from src.utils.secret_compare import secrets_equal


def verify_motive_signature(
    raw_body: bytes, signature: str | None, secret: str
) -> bool:
    """True when ``signature`` is the HMAC-SHA1 hex digest of ``raw_body``."""
    if not signature or not secret:
        return False
    expected = hmac.new(secret.encode(), raw_body, hashlib.sha1).hexdigest()
    return secrets_equal(signature.strip(), expected)
