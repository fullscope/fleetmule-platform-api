"""A token minted for one purpose fails verification for every other (ENG-1085).

Every JWT, and the session cookie, used to be signed with ``SECRET_KEY``
itself, so a password-reset link verified as an MFA step and an MFA step as a
session wherever a verifier forgot to check ``type``. Each purpose now signs
with a key of its own derived from that secret. These tests mint each token
through the function production mints it with and hand it to every other
verifier.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import jwt
import pytest

from src.core import security
from src.core.security import TokenPurpose, signing_key
from src.services import connector_token_service
from src.services.connectors import oauth_flow
from src.services.unifiedchat_service import email_oauth
from src.settings import get_settings


def _mint() -> dict[str, str]:
    return {
        "access": security.create_access_token(7),
        "mfa": security.create_mfa_token(7),
        "password_reset": security.create_password_reset_token(7, "hash"),
        "connector_state": connector_token_service.create_state_token(7),
        "generic_state": oauth_flow.create_state(7, "notion", "settings", None),
        "email_state": email_oauth.build_state(
            inbox_id=3, user_id=7, provider="google"
        ),
    }


def _verify_email_state(token: str) -> None:
    try:
        email_oauth.decode_state(token)
    except email_oauth.EmailOAuthError as e:
        raise jwt.InvalidTokenError(str(e)) from e


#: The verifier production calls for each token.
_VERIFIERS = {
    "access": security.decode_access_token,
    "mfa": security.decode_mfa_token,
    "password_reset": security.decode_password_reset_token,
    "connector_state": connector_token_service.decode_state_token,
    "generic_state": oauth_flow.decode_state,
    "email_state": _verify_email_state,
}

_PAIRS = [(m, v) for m in _VERIFIERS for v in _VERIFIERS if m != v]


def test_every_token_verifies_for_its_own_purpose():
    tokens = _mint()
    assert set(tokens) == set(_VERIFIERS)
    for name, verify in _VERIFIERS.items():
        verify(tokens[name])


@pytest.mark.parametrize(("minted", "verifier"), _PAIRS)
def test_a_token_fails_every_other_purpose(minted, verifier):
    with pytest.raises(jwt.InvalidTokenError):
        _VERIFIERS[verifier](_mint()[minted])


#: The key each verifier's tokens are signed with.
_PURPOSES = {
    "access": TokenPurpose.ACCESS,
    "mfa": TokenPurpose.MFA,
    "password_reset": TokenPurpose.PASSWORD_RESET,
    "connector_state": TokenPurpose.CONNECTOR_OAUTH_STATE,
    "generic_state": TokenPurpose.CONNECTOR_GENERIC_OAUTH_STATE,
    "email_state": TokenPurpose.EMAIL_OAUTH_STATE,
}


@pytest.mark.parametrize(
    ("verifier", "other"),
    [(v, p) for v in _VERIFIERS for p in TokenPurpose if p != _PURPOSES[v]],
)
def test_the_right_claims_under_another_purposes_key_fail(verifier, other):
    """The key is what separates them, not only the ``type`` claim: a token
    carrying exactly the claims this verifier accepts, signed with any other
    purpose's key, is refused."""
    claims = jwt.decode(_mint()[verifier], options={"verify_signature": False})
    forged = jwt.encode(claims, signing_key(other), algorithm="HS256")
    with pytest.raises(jwt.InvalidTokenError):
        _VERIFIERS[verifier](forged)


def test_every_purpose_has_a_key_of_its_own():
    keys = {signing_key(purpose) for purpose in TokenPurpose}
    raw = get_settings().SECRET_KEY.get_secret_value()
    assert len(keys) == len(TokenPurpose)
    assert raw not in keys


def test_a_purpose_key_is_the_same_on_every_call():
    """Every task derives it from the one secret; nothing is configured."""
    assert signing_key(TokenPurpose.ACCESS) == signing_key(TokenPurpose.ACCESS)


def test_the_session_cookie_is_signed_with_its_own_key():
    from starlette.middleware.sessions import SessionMiddleware

    from src.main import app
    from src.main import settings as app_settings

    (session,) = [m for m in app.user_middleware if m.cls is SessionMiddleware]
    expected = signing_key(TokenPurpose.SESSION_COOKIE, app_settings)
    assert session.kwargs["secret_key"] == expected
    assert expected != app_settings.SECRET_KEY.get_secret_value()


class TestTokensSignedBeforePurposeKeys:
    """Signed with ``SECRET_KEY`` itself, as every token was before."""

    @staticmethod
    def _legacy(token_type: str) -> str:
        settings = get_settings()
        payload = {
            "sub": "7",
            "exp": datetime.now(UTC) + timedelta(minutes=5),
            "type": token_type,
        }
        return jwt.encode(
            payload, settings.SECRET_KEY.get_secret_value(), algorithm="HS256"
        )

    def test_an_access_token_still_signs_its_holder_in(self):
        """The release must not sign everybody out."""
        assert security.decode_access_token(self._legacy("access"))["sub"] == "7"

    @pytest.mark.parametrize("token_type", ["mfa", "password_reset"])
    def test_another_token_does_not_pass_as_access(self, token_type):
        """The fallback keeps the ``type`` check that protected these."""
        with pytest.raises(jwt.InvalidTokenError):
            security.decode_access_token(self._legacy(token_type))

    def test_only_access_tokens_have_the_fallback(self):
        """The others live minutes; an in-flight one is simply re-requested."""
        with pytest.raises(jwt.InvalidTokenError):
            security.decode_mfa_token(self._legacy("mfa"))
        with pytest.raises(jwt.InvalidTokenError):
            security.decode_password_reset_token(self._legacy("password_reset"))

    def test_a_token_under_neither_key_is_refused(self):
        payload = {
            "sub": "7",
            "exp": datetime.now(UTC) + timedelta(minutes=5),
            "type": "access",
        }
        forged = jwt.encode(payload, "x" * 64, algorithm="HS256")
        with pytest.raises(jwt.InvalidSignatureError):
            security.decode_access_token(forged)

    def test_the_fallback_ends_on_its_date(self):
        """Nothing else would ever remove it."""
        token = self._legacy("access")
        last = security.LEGACY_ACCESS_TOKENS_ACCEPTED_UNTIL - timedelta(seconds=1)

        assert security.decode_access_token(token, now=last)["sub"] == "7"
        with pytest.raises(jwt.InvalidSignatureError):
            security.decode_access_token(
                token, now=security.LEGACY_ACCESS_TOKENS_ACCEPTED_UNTIL
            )

    def test_each_acceptance_is_logged(self):
        from structlog.testing import capture_logs

        with capture_logs() as logs:
            security.decode_access_token(self._legacy("access"))
            security.decode_access_token(security.create_access_token(subject=7))

        accepted = [e for e in logs if e["event"] == "legacy_access_token_accepted"]
        assert [e["user_id"] for e in accepted] == ["7"]

    def test_an_expired_legacy_token_is_refused(self):
        settings = get_settings()
        payload = {
            "sub": "7",
            "exp": datetime.now(UTC) - timedelta(minutes=1),
            "type": "access",
        }
        token = jwt.encode(
            payload, settings.SECRET_KEY.get_secret_value(), algorithm="HS256"
        )
        with pytest.raises(jwt.ExpiredSignatureError):
            security.decode_access_token(token)
