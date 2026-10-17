"""A caller-supplied credential is refused, never compared into an exception.

Every comparison below has a caller on one side — a header, a signature, an
address someone emailed — and two things raise rather than refuse on what a
caller can send. ``hmac.compare_digest`` takes two ``str`` only while both are
ASCII; and ``str.encode()``, the obvious way around that, raises on a lone
surrogate, which ``json.loads`` produces from a literal ``\\ud800``.  Either
turns "wrong credential" into a 500, or into a delivery a worker dropped.

The reply-address parser has a third, one line above its comparison: an id
that ``str.isdigit()`` accepts and ``int()`` does not.  Pinned here too, since
it is the same failure out of the same worker.

Both premises are pinned below, so a Python release that changed one would
fail here rather than quietly making the fix pointless.
"""

from __future__ import annotations

import ast
import base64
import functools
import hmac
import json
import pathlib
import time

import pytest

from src.utils.secret_compare import secrets_equal

#: A credential with a non-ASCII character, spelled the way the server actually
#: receives one: a client puts UTF-8 bytes on the wire and ASGI decodes headers
#: as latin-1, so a caller typing "café" arrives as this.  The mojibake is the
#: point — it is what the comparison is handed.  No "-", because one of the
#: callers below splits its signature off a tag on that character.
NON_ASCII = "wrongkeycafÃ©"

#: A string Python can hold but cannot UTF-8 encode by default.  Built the way
#: one really arrives — out of a JSON body — rather than written as a literal.
LONE_SURROGATE = json.loads('"\\ud800abc"')


def test_non_ascii_raises_through_compare_digest_directly():
    """First premise: comparing two str is what the helper exists to stop."""
    with pytest.raises(TypeError):
        hmac.compare_digest(NON_ASCII, "expected-secret")


def test_a_lone_surrogate_raises_through_plain_encode():
    """Second premise: which is why the helper does not just call ``encode()``."""
    with pytest.raises(UnicodeEncodeError):
        LONE_SURROGATE.encode()


class TestSecretsEqual:
    def test_equal_secrets_match(self):
        assert secrets_equal("s3cret-value", "s3cret-value") is True

    def test_different_secrets_do_not_match(self):
        assert secrets_equal("s3cret-value", "other-value") is False

    @pytest.mark.parametrize(
        ("provided", "expected"),
        [
            (NON_ASCII, "expected-secret"),
            ("expected-secret", NON_ASCII),
            (NON_ASCII, NON_ASCII + "-different"),
        ],
        ids=["provided", "expected", "both"],
    )
    def test_non_ascii_is_refused_not_raised(self, provided, expected):
        assert secrets_equal(provided, expected) is False

    def test_a_lone_surrogate_is_refused_not_raised(self):
        """``json.loads('"\\ud800"')`` yields one, and plain ``encode()``
        raises on it — so without ``surrogatepass`` this only traded the
        ``TypeError`` for a ``UnicodeEncodeError``.  Reachable wherever a
        credential is read out of a JSON body rather than a header."""
        assert secrets_equal(LONE_SURROGATE, "expected-secret") is False

    def test_a_lone_surrogate_still_matches_itself(self):
        """Refusing everything would be a different bug."""
        assert secrets_equal(LONE_SURROGATE, LONE_SURROGATE) is True

    def test_a_surrogate_does_not_collide_with_a_real_string(self):
        """The encoding has to stay injective, or equality stops meaning it."""
        assert secrets_equal(LONE_SURROGATE, LONE_SURROGATE[1:]) is False

    def test_non_ascii_still_matches_itself(self):
        """Refusing must not mean refusing everything: a configured secret with
        a non-ASCII character is still a secret somebody can present."""
        assert secrets_equal(NON_ASCII, NON_ASCII) is True

    @pytest.mark.parametrize(
        ("provided", "expected"),
        [(None, "s"), ("s", None), ("", "s"), ("s", ""), ("", ""), (None, None)],
    )
    def test_absent_or_empty_is_never_equal(self, provided, expected):
        """Including empty-against-empty: an unconfigured secret must not be
        satisfiable by sending nothing."""
        assert secrets_equal(provided, expected) is False


class TestVerifiersRefuseANonAsciiSignature:
    """Every signature verifier reads its signature off the caller.

    Each of these returns ``False`` for a wrong signature; before the fix the
    non-ASCII one raised ``TypeError`` instead, from inside a webhook handler
    or a Celery task where it surfaces as a 500 or a lost delivery.
    """

    def test_checkr(self):
        from src.api.v1.endpoints.webhooks import _verify_checkr_signature

        assert (
            _verify_checkr_signature(b"body", f"sha256={NON_ASCII}", "secret") is False
        )

    def test_samsara(self):
        from src.api.v1.endpoints.webhooks import _verify_samsara_signature

        assert (
            _verify_samsara_signature(
                b"body",
                str(int(time.time())),
                f"v1={NON_ASCII}",
                base64.b64encode(b"secret").decode(),
            )
            is False
        )

    def test_agentmail(self, monkeypatch):
        from src.api.v1.endpoints import uc_webhook_agentmail

        monkeypatch.setattr(
            uc_webhook_agentmail, "_get_webhook_secret", lambda: "secret"
        )
        assert uc_webhook_agentmail._verify_signature(b"body", NON_ASCII) is False

    def test_motive(self):
        from src.utils.motive_sig import verify_motive_signature

        assert verify_motive_signature(b"body", NON_ASCII, "secret") is False

    def test_svix(self):
        from src.utils.svix_sig import verify_svix_signature

        assert (
            verify_svix_signature(
                body=b"body",
                svix_id="msg_1",
                svix_timestamp=str(int(time.time())),
                svix_signature=f"v1,{NON_ASCII}",
                # >= 16 bytes of key material, or it is refused before the
                # comparison and this pins nothing.
                secret="whsec_" + base64.b64encode(b"k" * 32).decode(),
            )
            is False
        )

    def test_mcp_bot_token(self):
        from src.mcp.bot_auth_middleware import _BOT_TOKEN_PREFIX, _verify_bot_token

        assert _verify_bot_token(f"{_BOT_TOKEN_PREFIX}123:{NON_ASCII}", "key") is None

    @pytest.mark.parametrize(
        "id_str",
        ["\u00b2", "\u2460", "1" * 4400],
        ids=["superscript-two", "circled-one", "past-int-conversion-cap"],
    )
    def test_permit_hut_unconvertible_id(self, id_str, monkeypatch):
        """The third thing that raised, one line above the signature check.

        ``str.isdigit()`` is true for characters ``int()`` refuses, and
        ``int()`` also refuses a digit string past CPython's 4300-digit
        conversion cap — nothing bounds the local-part length. Both raised
        ``ValueError`` from the inbound-email worker.
        """
        from src.services import permit_hut_service

        prefix = permit_hut_service._HUT_TAG_PREFIX
        assert (
            permit_hut_service.parse_hut_carrier_id(
                f"permits+{prefix}{id_str}-abc123@example.com"
            )
            is None
        )

    @pytest.mark.parametrize(
        "sig", [NON_ASCII, LONE_SURROGATE], ids=["non-ascii", "lone-surrogate"]
    )
    def test_permit_hut_reply_address(self, sig):
        """The signature here comes out of an address anyone can email.

        The surrogate case is reachable and the header ones are not: this
        address is read from an inbound-email webhook payload, which is JSON,
        and ``json.loads`` turns a literal ``\\ud800`` into one.  A header
        cannot carry a surrogate, because ASGI decodes headers as latin-1.
        """
        from fleetmule_core.utils.reply_tag import TAG_SIGNATURE_LENGTH

        from src.services import permit_hut_service

        # A tag's own length, so the parser gets as far as comparing it.
        sig = (sig * TAG_SIGNATURE_LENGTH)[:TAG_SIGNATURE_LENGTH]
        prefix = permit_hut_service._HUT_TAG_PREFIX
        assert (
            permit_hut_service.parse_hut_carrier_id(
                f"permits+{prefix}7-{sig}@example.com"
            )
            is None
        )


class TestGatesThatDroppedTheirOwnEmptinessGuard:
    """``require_bot_key`` used to spell out ``not expected or not provided``.

    ``secrets_equal`` answers both, so the explicit clauses went — which moves
    a security decision out of the gate and into the helper.  These pin the
    direction that matters: an unconfigured ``BOT_API_KEY`` must refuse every
    caller, not admit the one who sends nothing.  ``agent_policy`` dropped the
    same clause, and there the equivalent failure returns "do not govern",
    which is the safe direction on its own.
    """

    CONFIGURED = "s3cret-bot-key-configured"

    @classmethod
    def _require(cls, key, monkeypatch, *, configured=CONFIGURED):
        from pydantic import SecretStr

        from src.api.v1.endpoints import mcp_connectors

        settings = mcp_connectors.get_settings()
        monkeypatch.setattr(settings, "BOT_API_KEY", SecretStr(configured))
        monkeypatch.setattr(mcp_connectors, "get_settings", lambda: settings)
        return mcp_connectors.require_bot_key(x_bot_api_key=key)

    def test_the_configured_key_is_admitted(self, monkeypatch):
        assert self._require(self.CONFIGURED, monkeypatch) is None

    @pytest.mark.parametrize(
        "key",
        [None, "", "wrong-key", NON_ASCII],
        ids=["absent", "empty", "wrong", "non-ascii"],
    )
    def test_anything_else_is_refused_with_403(self, key, monkeypatch):
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as caught:
            self._require(key, monkeypatch)
        assert caught.value.status_code == 403

    @pytest.mark.parametrize(
        "key", [None, "", "anything"], ids=["absent", "empty", "any"]
    )
    def test_an_unconfigured_bot_key_admits_nobody(self, key, monkeypatch):
        """Not even the caller who sends the same emptiness back."""
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as caught:
            self._require(key, monkeypatch, configured="")
        assert caught.value.status_code == 403


#: ``compare_digest`` calls whose operands are bytes for a reason the call
#: itself does not show, keyed by file and enclosing function so that an edit
#: above one does not make this stale.  ``secrets_equal`` encodes through
#: ``_utf8``; it is the one function allowed to call ``compare_digest`` on
#: something this walker cannot see into, because it is what everything else
#: is supposed to call instead.
_COMPARES_BYTES = {("src/utils/secret_compare.py", "secrets_equal")}


@functools.cache
def _compare_digest_calls() -> tuple[tuple[str, str | None, ast.Call], ...]:
    """Every ``compare_digest`` call under ``src/``, with where it sits.

    Each is ``(path, enclosing function or None, node)``.  A call at module
    scope has no enclosing function and is still reported — it would otherwise
    be the one shape the guard could not see.  Cached, because three tests ask
    and each ask parses the whole package.
    """

    class Visitor(ast.NodeVisitor):
        def __init__(self):
            self.stack = []
            self.found = []

        def visit_FunctionDef(self, node):
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Call(self, node):
            func = node.func
            name = (
                func.attr
                if isinstance(func, ast.Attribute)
                else getattr(func, "id", "")
            )
            if name == "compare_digest":
                self.found.append((self.stack[-1] if self.stack else None, node))
            self.generic_visit(node)

    root = pathlib.Path(__file__).resolve().parents[2] / "src"
    calls = []
    for path in sorted(root.rglob("*.py")):
        visitor = Visitor()
        visitor.visit(ast.parse(path.read_text(), filename=str(path)))
        rel = path.relative_to(root.parent).as_posix()
        calls += [(rel, holder, node) for holder, node in visitor.found]
    return tuple(calls)


def _is_obviously_bytes(node) -> bool:
    """True for an expression that cannot be a ``str`` at a glance."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, bytes)
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"encode", "digest"}
    )


class TestNoOneReintroducesTheStringComparison:
    """``hmac.compare_digest`` on two ``str`` is the defect, not one instance.

    It reads correctly, passes every ASCII test anyone writes, and raises only
    on the input an attacker picks — so the thirteenth call site would be
    written the same way the first twelve were.  This walks the source rather
    than the call sites, because the point is to catch a call nobody has
    written yet.  ``src/`` only: a test comparing two ``str`` on purpose is how
    the premise above is pinned.
    """

    def test_every_compare_digest_call_passes_bytes(self):
        offenders = [
            f"{path}::{holder or '<module>'}"
            for path, holder, node in _compare_digest_calls()
            if (path, holder) not in _COMPARES_BYTES
            and (len(node.args) != 2 or not all(map(_is_obviously_bytes, node.args)))
        ]

        assert not offenders, (
            f"compare_digest called with something that may be a str: {offenders}\n"
            "Two str raise TypeError unless both are ASCII, which turns a wrong "
            "credential into a 500. Use src.utils.secret_compare.secrets_equal. "
            "If the operands really are bytes, name the function in "
            "_COMPARES_BYTES rather than widening _is_obviously_bytes to accept "
            "bare names."
        )

    def test_the_exemptions_still_name_live_call_sites(self):
        """A stale exemption exempts nothing and hides that it is stale."""
        live = {(path, holder) for path, holder, _ in _compare_digest_calls()}
        stale = sorted(_COMPARES_BYTES - live)

        assert not stale, f"exempted functions with no compare_digest call: {stale}"

    def test_the_walker_actually_found_the_calls(self):
        """An empty or half-blind walk asserts nothing and looks exactly clean.

        Named rather than counted: a count goes stale the next time a call is
        legitimately added or removed, and a stale count is edited to whatever
        makes it pass.
        """
        files = {path for path, _, _ in _compare_digest_calls()}

        assert "src/utils/secret_compare.py" in files, (
            f"did not find the helper's own call — wrong tree? found {sorted(files)}"
        )
        assert files - {"src/utils/secret_compare.py"}, (
            "found only the helper's own file — the walk is not reaching the rest "
            f"of src/: {sorted(files)}"
        )
