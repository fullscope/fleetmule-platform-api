"""Distinguish Resend idempotency-key conflicts from generic send failures.

A Resend idempotency rejection —

    This idempotency key has been used with this HTTP method and endpoint
    within the last 24 hours, but the request body was modified and doesn't
    match the original request.

— means the email was **never delivered and never retried**. Left blended
into a catch-all ``email_sending_failed`` / ``*_email_failed`` log line it
reads as a generic, possibly-transient delivery error; it is neither. Every
call site that sends email through an idempotency key should check the
exception it catches with :func:`is_idempotency_conflict` and log distinctly
(``resend_idempotency_key_collision`` or similar) so the failure is
alertable on its own (EMAIL-DELIV-B).
"""

from __future__ import annotations

# Substrings unique to Resend's *body-mismatch* rejection (the one that
# means the email was never sent). Deliberately narrower than a bare
# "idempotency" match: Resend's transient 409 ("Idempotency key already
# used with a request that is currently being processed. Please try the
# request again.") and its rate-limit errors both mention "idempotency" too,
# but are transient/retryable — not data loss — and must not be classified
# the same way. Matched on the normalized (lowercased, apostrophe-stripped)
# text so "doesn't" / "does not" / a curly apostrophe all still hit.
_CONFLICT_PHRASES = (
    "request body was modified",
    "match the original request",
)


def _normalize(text: str) -> str:
    return text.lower().replace("’", "").replace("'", "")


def is_idempotency_conflict(exc: BaseException) -> bool:
    """True if *exc* is specifically a body-mismatch rejection of a reused
    idempotency key — not a transient idempotency-related error (an in-flight
    duplicate 409, a rate limit, etc.), which is retryable and not data loss.

    Checked three ways, most specific first: the ``resend`` SDK's
    ``ResendError`` subclasses carry a ``.message``; ``agentmail``'s
    ``ApiError`` carries a ``.body``; anything else falls back to a
    substring match on ``str(exc)`` so a provider-specific exception type we
    have not special-cased still gets classified correctly rather than
    silently landing in the generic failure bucket.
    """
    haystacks: list[str] = [str(exc)]

    message = getattr(exc, "message", None)
    if message:
        haystacks.append(str(message))

    body = getattr(exc, "body", None)
    if body:
        haystacks.append(str(body))

    for haystack in haystacks:
        if not haystack:
            continue
        normalized = _normalize(haystack)
        if any(phrase in normalized for phrase in _CONFLICT_PHRASES):
            return True
    return False
