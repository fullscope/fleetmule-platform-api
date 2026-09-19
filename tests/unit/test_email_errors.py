"""Unit tests for src/utils/email_errors.py (EMAIL-DELIV-B)."""

from __future__ import annotations

from src.utils.email_errors import is_idempotency_conflict


class _FakeResendValidationError(Exception):
    """Stands in for resend.exceptions.ValidationError without the dependency."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message
        self.code = "400"
        self.error_type = "validation_error"


class _FakeAgentMailApiError(Exception):
    """Stands in for agentmail.core.api_error.ApiError."""

    def __init__(self, body: str, status_code: int = 400):
        super().__init__(body)
        self.body = body
        self.status_code = status_code


class TestIsIdempotencyConflict:
    def test_true_for_resend_style_message_attribute(self):
        exc = _FakeResendValidationError(
            "This idempotency key has been used with this HTTP method and "
            "endpoint within the last 24 hours, but the request body was "
            "modified and doesn't match the original request."
        )
        assert is_idempotency_conflict(exc) is True

    def test_true_for_agentmail_style_body_attribute(self):
        exc = _FakeAgentMailApiError(
            body="Idempotency key reused: the request body was modified and "
            "doesn't match the original request."
        )
        assert is_idempotency_conflict(exc) is True

    def test_true_for_plain_exception_message(self):
        exc = RuntimeError(
            "idempotency conflict: request body was modified since the original request"
        )
        assert is_idempotency_conflict(exc) is True

    def test_true_for_does_not_apostrophe_variant(self):
        """ "doesn't" / "does not" / a curly apostrophe must all match — the
        provider's exact wording is not guaranteed to be consistent."""
        exc = RuntimeError(
            "the request body was modified and does not match the original request"
        )
        assert is_idempotency_conflict(exc) is True

    def test_true_for_curly_apostrophe_variant(self):
        exc = RuntimeError(
            "request body was modified and doesn’t match the original request"
        )
        assert is_idempotency_conflict(exc) is True

    def test_false_for_unrelated_error(self):
        exc = RuntimeError("connection timed out")
        assert is_idempotency_conflict(exc) is False

    def test_false_for_unrelated_resend_error(self):
        exc = _FakeResendValidationError("Missing required field: to")
        assert is_idempotency_conflict(exc) is False

    def test_false_for_transient_in_flight_duplicate_409(self):
        """Resend's transient 409 — a duplicate request arriving while the
        first is still processing — mentions "idempotency" but is retryable,
        not a body mismatch, and not data loss. Must NOT be classified as a
        collision."""
        exc = _FakeResendValidationError(
            "Idempotency key already used with a request that is currently "
            "being processed. Please try the request again."
        )
        assert is_idempotency_conflict(exc) is False

    def test_false_for_rate_limit_mentioning_idempotency(self):
        exc = RuntimeError(
            "Too many requests: idempotency cache is full, please retry later"
        )
        assert is_idempotency_conflict(exc) is False

    def test_false_for_bare_idempotency_keyword(self):
        """A bare "idempotency" mention with no body-mismatch phrasing must
        not be classified as a collision (regression guard for the previous,
        too-broad substring match)."""
        exc = RuntimeError("idempotency key conflict detected")
        assert is_idempotency_conflict(exc) is False

    def test_case_insensitive(self):
        exc = RuntimeError(
            "REQUEST BODY WAS MODIFIED AND DOESN'T MATCH THE ORIGINAL REQUEST"
        )
        assert is_idempotency_conflict(exc) is True
