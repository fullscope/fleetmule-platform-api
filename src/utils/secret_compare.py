"""Constant-time comparison for a secret a caller supplied as text.

Do not replace this with an import from fleetmule-core, however tempting the
duplication looks.  This repo consumes that package by pinned release, so the
import would land only when the pin moves — days after the fix, which is
exactly the window a security fix wants to be shortest.
"""

import hmac

__all__ = ["secrets_equal"]


def secrets_equal(provided: str | None, expected: str | None) -> bool:
    """True when ``provided`` equals ``expected``, compared in constant time.

    ``hmac.compare_digest`` accepts two ``str`` only while both are ASCII and
    raises ``TypeError`` otherwise.  One half is always a header, a signature or
    an address the caller wrote, so a single non-ASCII byte turns "wrong
    credential" into an unhandled exception: a generic 500 where the route meant
    to answer 403, and a stack trace where the check's own refusal belonged.
    Comparing the UTF-8 encodings compares the same values and, with
    ``surrogatepass``, is total over every string a caller can send.

    An empty or absent half is never equal to anything, so a route that has not
    been configured with a secret cannot be satisfied by omitting the header.
    Callers that treat an unset secret as "verification is off" keep making that
    decision themselves, before they get here.
    """
    if not provided or not expected:
        return False
    return hmac.compare_digest(_utf8(provided), _utf8(expected))


def _utf8(value: str) -> bytes:
    """``value`` as bytes, for every ``str`` that exists.

    ``surrogatepass`` because plain ``encode()`` raises on a lone surrogate,
    which ``json.loads`` produces from a literal ``\\ud800`` — so a caller
    could swap the ``TypeError`` above for a ``UnicodeEncodeError`` and lose
    nothing.  It is injective: a surrogate encodes to a three-byte sequence no
    valid string can produce, so equality still means equality.
    """
    return value.encode("utf-8", "surrogatepass")
