import functools
import hashlib
import secrets
import string
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

import jwt
import structlog
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from fleetmule_core.auth.permissions import ADMIN_ROLES  # noqa: F401  re-export
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher
from pydantic import BaseModel

from src.settings import Settings, get_settings

logger = structlog.get_logger()


class Token(BaseModel):
    access_token: str
    token_type: str


class TokenData(BaseModel):
    username: str | None = None


password_hash = PasswordHash((Argon2Hasher(),))


def verify_password(plain_password, hashed_password) -> bool:
    # A Google-only account has no stored hash, and pwdlib raises TypeError on
    # None — a 500 out of the login route instead of the wrong-password 401.
    if not hashed_password:
        return False
    return password_hash.verify(plain_password, hashed_password)


@functools.cache
def _dummy_hash() -> str:
    return password_hash.hash(secrets.token_urlsafe(16))


def spend_password_check(plain_password: str) -> None:
    """Take as long as checking a password against a real stored hash.

    For the login branches that have no hash to check — unknown address,
    service account, Google-only account — so that response time does not
    say which addresses are registered.
    """
    password_hash.verify(plain_password, _dummy_hash())


_MIN_PASSWORD_LENGTH = 8


def validate_password_strength(password: str) -> None:
    """Raise ValueError if the password does not meet complexity requirements.

    Rules:
    - At least 8 characters long
    - Contains at least one uppercase letter
    - Contains at least one lowercase letter
    - Contains at least one digit
    """
    if len(password) < _MIN_PASSWORD_LENGTH:
        raise ValueError(
            f"Password must be at least {_MIN_PASSWORD_LENGTH} characters long"
        )
    if not any(c.isupper() for c in password):
        raise ValueError("Password must contain at least one uppercase letter")
    if not any(c.islower() for c in password):
        raise ValueError("Password must contain at least one lowercase letter")
    if not any(c.isdigit() for c in password):
        raise ValueError("Password must contain at least one digit")


def get_password_hash(password: str) -> str:
    return password_hash.hash(password)


def generate_password(length: int = 16) -> str:
    """Generate a random password guaranteed to meet complexity requirements.

    The password will contain at least one uppercase letter, one lowercase
    letter, and one digit, with the remainder drawn from the full printable
    alphabet.
    """
    if length < _MIN_PASSWORD_LENGTH:
        length = _MIN_PASSWORD_LENGTH
    alphabet = string.ascii_letters + string.digits + string.punctuation
    # Guarantee at least one character from each required class.
    required = [
        secrets.choice(string.ascii_uppercase),
        secrets.choice(string.ascii_lowercase),
        secrets.choice(string.digits),
    ]
    rest = [secrets.choice(alphabet) for _ in range(length - len(required))]
    combined = required + rest
    secrets.SystemRandom().shuffle(combined)
    return "".join(combined)


class TokenPurpose(StrEnum):
    """What a key derived from ``SECRET_KEY`` signs; each has its own key.

    One key for every token meant a token minted for one purpose verified for
    every other, so only a ``type`` claim — which each verifier had to
    remember to check — stood between a password-reset link and a session.
    With a key per purpose a token signed for one does not verify for another
    at all (CASA 4.1.3, ENG-1085).
    """

    ACCESS = "access"
    MFA = "mfa"
    PASSWORD_RESET = "password_reset"
    CONNECTOR_OAUTH_STATE = "connector_oauth_state"
    CONNECTOR_GENERIC_OAUTH_STATE = "connector_generic_oauth_state"
    EMAIL_OAUTH_STATE = "uc_email_oauth_state"
    SESSION_COOKIE = "session_cookie"


def _secret_key(settings: Settings | None = None) -> str:
    secret = (settings or get_settings()).SECRET_KEY
    if hasattr(secret, "get_secret_value"):
        secret = secret.get_secret_value()
    return secret


def signing_key(purpose: TokenPurpose, settings: Settings | None = None) -> str:
    """The key for *purpose*: HKDF-SHA256 of ``SECRET_KEY``, as hex.

    Derived rather than configured, so every task computes the same keys from
    the one secret it already holds and nothing is added to deploy.
    """
    return (
        HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=None,
            info=f"fleetmule-api/{purpose.value}".encode(),
        )
        .derive(_secret_key(settings).encode("utf-8"))
        .hex()
    )


def create_access_token(subject: str | Any, expires_delta: timedelta | None = None):
    s = get_settings()
    if expires_delta:
        expire = datetime.now(UTC) + expires_delta
    else:
        expire = datetime.now(UTC) + timedelta(minutes=s.ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode = {"exp": expire, "sub": str(subject), "type": "access"}
    return jwt.encode(
        to_encode, signing_key(TokenPurpose.ACCESS), algorithm=s.ALGORITHM
    )


#: After this instant an access token signed with ``SECRET_KEY`` itself is
#: refused. It must fall at least ``ACCESS_TOKEN_EXPIRE_MINUTES`` (7 days) after
#: the ENG-1085 release reaches production, or a session minted before it ends
#: early; one deployed later than that signs those sessions out once, nothing
#: worse.
LEGACY_ACCESS_TOKENS_ACCEPTED_UNTIL = datetime(2026, 12, 1, tzinfo=UTC)


def decode_access_token(
    token: str, settings: Settings | None = None, *, now: datetime | None = None
) -> dict:
    """Validate an access token and return its claims.

    Raises ``jwt.InvalidTokenError`` (or a subclass) if the token is expired,
    malformed, signed for another purpose, or not of type ``access``.

    A token signed with ``SECRET_KEY`` itself is one minted before access
    tokens had a key of their own, and is accepted while it lasts so the
    release signs nobody out. That grants nothing new: whoever holds
    ``SECRET_KEY`` can derive every purpose's key anyway, and the ``type``
    check below is what keeps the other tokens that secret signed — an MFA
    step, a reset link — from passing. No such token outlives
    ``ACCESS_TOKEN_EXPIRE_MINUTES`` after the release, so the fallback ends at
    :data:`LEGACY_ACCESS_TOKENS_ACCEPTED_UNTIL`. Each acceptance logs
    ``legacy_access_token_accepted``; once that stops, delete the fallback.
    """
    s = settings or get_settings()
    try:
        payload = jwt.decode(
            token, signing_key(TokenPurpose.ACCESS, s), algorithms=[s.ALGORITHM]
        )
    except jwt.InvalidSignatureError:
        if (now or datetime.now(UTC)) >= LEGACY_ACCESS_TOKENS_ACCEPTED_UNTIL:
            raise
        payload = jwt.decode(token, _secret_key(s), algorithms=[s.ALGORITHM])
        logger.info("legacy_access_token_accepted", user_id=payload.get("sub"))
    if payload.get("type") != "access":
        raise jwt.InvalidTokenError("Not an access token")
    return payload


# Short window between entering the correct password and the 2FA code.
MFA_TOKEN_EXPIRE_MINUTES = 5


def create_mfa_token(subject: str | Any) -> str:
    """Mint a short-lived token proving the password step passed.

    It is NOT an access token — it carries ``type="mfa"`` and is only accepted
    by the login-verify endpoint, which exchanges it for a real access token
    once the TOTP/backup code checks out.
    """
    s = get_settings()
    expire = datetime.now(UTC) + timedelta(minutes=MFA_TOKEN_EXPIRE_MINUTES)
    to_encode = {"exp": expire, "sub": str(subject), "type": "mfa"}
    return jwt.encode(to_encode, signing_key(TokenPurpose.MFA), algorithm=s.ALGORITHM)


def decode_mfa_token(token: str) -> int:
    """Validate an MFA token and return the user id it was issued for.

    Raises ``jwt.InvalidTokenError`` (or a subclass) if the token is expired,
    malformed, or not of type ``mfa``.
    """
    s = get_settings()
    payload = jwt.decode(token, signing_key(TokenPurpose.MFA), algorithms=[s.ALGORITHM])
    if payload.get("type") != "mfa":
        raise jwt.InvalidTokenError("Not an MFA token")
    return int(payload["sub"])


def email_fingerprint(email: str | None) -> str:
    """Short SHA-256 of a trimmed, lowercased email.

    The auth routes log what was *typed*, which is sometimes a password pasted
    into the wrong box, so the raw value never goes to a log. The fingerprint
    still lets one person's attempts be followed across log lines, and keys
    the per-account sign-in lock (``services/login_throttle``).
    """
    normalized = (email or "").strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def password_reset_fingerprint(hashed_password: str | None) -> str:
    """Short SHA-256 fingerprint of a stored password hash.

    Embedded as the ``pwh`` claim in reset tokens so that rotating the stored
    hash invalidates every outstanding reset token for the account.  We hash
    the full stored value rather than slicing its prefix because PHC-formatted
    hashes (Argon2, bcrypt) share a fixed algorithm header — a prefix slice
    would collide across every user.
    """
    if not hashed_password:
        return ""
    return hashlib.sha256(hashed_password.encode("utf-8")).hexdigest()[:16]


def create_password_reset_token(user_id: int, hashed_password: str | None) -> str:
    s = get_settings()
    expire = datetime.now(UTC) + timedelta(
        minutes=s.PASSWORD_RESET_TOKEN_EXPIRE_MINUTES
    )
    to_encode = {
        "exp": expire,
        "sub": str(user_id),
        "type": "password_reset",
        "pwh": password_reset_fingerprint(hashed_password),
    }
    return jwt.encode(
        to_encode, signing_key(TokenPurpose.PASSWORD_RESET), algorithm=s.ALGORITHM
    )


def decode_password_reset_token(token: str) -> tuple[int, str]:
    """Validate a password-reset token and return ``(user_id, pwh_claim)``.

    The caller looks up the user, then compares ``pwh_claim`` against
    :func:`password_reset_fingerprint` of the loaded hash — that fingerprint
    check is what enforces single-use semantics once the hash rotates.
    """
    s = get_settings()
    payload = jwt.decode(
        token, signing_key(TokenPurpose.PASSWORD_RESET), algorithms=[s.ALGORITHM]
    )
    if payload.get("type") != "password_reset":
        raise jwt.InvalidTokenError("Not a password reset token")
    return int(payload["sub"]), payload.get("pwh", "")
