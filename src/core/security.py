import functools
import hashlib
import secrets
import string
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from fleetmule_core.auth.permissions import ADMIN_ROLES  # noqa: F401  re-export
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher
from pydantic import BaseModel

from src.settings import get_settings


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


def create_access_token(
    subject: str | Any,
    expires_delta: timedelta | None = None,
    *,
    mfa: bool = False,
):
    """Mint an access token for *subject*.

    ``mfa`` is true only where a TOTP or backup code was checked on the way to
    this token (``/auth/login/verify`` and ``/auth/login/enroll``). It puts the
    ``mfa`` claim in the token, which is what the admin gates in
    ``api/deps.py`` require; without it an admin's token reaches no admin route.
    """
    s = get_settings()
    if expires_delta:
        expire = datetime.now(UTC) + expires_delta
    else:
        expire = datetime.now(UTC) + timedelta(minutes=s.ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode = {"exp": expire, "sub": str(subject), "type": "access"}
    if mfa:
        to_encode["mfa"] = True
    secret = s.SECRET_KEY
    if hasattr(secret, "get_secret_value"):
        secret = secret.get_secret_value()
    encoded_jwt = jwt.encode(to_encode, secret, algorithm=s.ALGORITHM)
    return encoded_jwt


# Short window between entering the correct password and the 2FA code.
MFA_TOKEN_EXPIRE_MINUTES = 5


def _jwt_secret() -> str:
    s = get_settings()
    secret = s.SECRET_KEY
    if hasattr(secret, "get_secret_value"):
        secret = secret.get_secret_value()
    return secret


def create_mfa_token(subject: str | Any) -> str:
    """Mint a short-lived token proving the password step passed.

    It is NOT an access token — it carries ``type="mfa"`` and is only accepted
    by the login-verify endpoint, which exchanges it for a real access token
    once the TOTP/backup code checks out.
    """
    s = get_settings()
    expire = datetime.now(UTC) + timedelta(minutes=MFA_TOKEN_EXPIRE_MINUTES)
    to_encode = {"exp": expire, "sub": str(subject), "type": "mfa"}
    return jwt.encode(to_encode, _jwt_secret(), algorithm=s.ALGORITHM)


def decode_mfa_token(token: str) -> int:
    """Validate an MFA token and return the user id it was issued for.

    Raises ``jwt.InvalidTokenError`` (or a subclass) if the token is expired,
    malformed, or not of type ``mfa``.
    """
    s = get_settings()
    payload = jwt.decode(token, _jwt_secret(), algorithms=[s.ALGORITHM])
    if payload.get("type") != "mfa":
        raise jwt.InvalidTokenError("Not an MFA token")
    return int(payload["sub"])


# Longer than the code step's window: setting 2FA up can mean installing an
# authenticator app first, and a token that lapses after the QR was scanned
# sends the admin round again for a new secret the app does not have.
MFA_ENROLLMENT_TOKEN_EXPIRE_MINUTES = 15


def create_mfa_enrollment_token(subject: str | Any) -> str:
    """Mint a short-lived token for an admin who must set up 2FA to sign in.

    Issued in place of an access token when the password or Google step passed
    for an admin account without 2FA. Its own ``type`` keeps it out of
    ``/auth/login/verify`` and every authenticated route: it is accepted only
    by ``/auth/login/enroll/*``, which turns 2FA on and only then mints an
    access token.
    """
    s = get_settings()
    expire = datetime.now(UTC) + timedelta(minutes=MFA_ENROLLMENT_TOKEN_EXPIRE_MINUTES)
    to_encode = {"exp": expire, "sub": str(subject), "type": "mfa_enroll"}
    return jwt.encode(to_encode, _jwt_secret(), algorithm=s.ALGORITHM)


def decode_mfa_enrollment_token(token: str) -> int:
    """Validate an enrolment token and return the user id it was issued for.

    Raises ``jwt.InvalidTokenError`` if it is expired, malformed, or not of
    type ``mfa_enroll``.
    """
    s = get_settings()
    payload = jwt.decode(token, _jwt_secret(), algorithms=[s.ALGORITHM])
    if payload.get("type") != "mfa_enroll":
        raise jwt.InvalidTokenError("Not an MFA enrolment token")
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
    return jwt.encode(to_encode, _jwt_secret(), algorithm=s.ALGORITHM)


def decode_password_reset_token(token: str) -> tuple[int, str]:
    """Validate a password-reset token and return ``(user_id, pwh_claim)``.

    The caller looks up the user, then compares ``pwh_claim`` against
    :func:`password_reset_fingerprint` of the loaded hash — that fingerprint
    check is what enforces single-use semantics once the hash rotates.
    """
    s = get_settings()
    payload = jwt.decode(token, _jwt_secret(), algorithms=[s.ALGORITHM])
    if payload.get("type") != "password_reset":
        raise jwt.InvalidTokenError("Not a password reset token")
    return int(payload["sub"]), payload.get("pwh", "")
