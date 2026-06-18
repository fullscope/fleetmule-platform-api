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
    return password_hash.verify(plain_password, hashed_password)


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


def create_access_token(subject: str | Any, expires_delta: timedelta | None = None):
    s = get_settings()
    if expires_delta:
        expire = datetime.now(UTC) + expires_delta
    else:
        expire = datetime.now(UTC) + timedelta(minutes=s.ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode = {"exp": expire, "sub": str(subject), "type": "access"}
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
