"""B4 — retry eligibility must never allow an unattended double-charge.

Three things pin the fix in place:

1. Mid-checkout error codes (``cart_checkout_failed``,
   ``cart_empty_after_enroll``, ``converge_not_reached``,
   ``converge_checkout_not_found``) are no longer treated as portal-side /
   retry-eligible by the api's fallback classifier — a payment may already
   have been submitted when these fire, so an unattended re-run risks
   charging the card twice.
2. ``automation_interrupted`` is not retry-eligible, and
   ``classify_portal_exception`` (fleetmule-core) and
   ``_fallback_failure_summary`` (this repo) agree about it — an interrupted
   browser session may have already enrolled or paid.
3. A payment operation (California CTC past-due fee) never offers a retry,
   regardless of whether the failure looks portal-side, because
   ``retry_offer=False`` is threaded through unconditionally.
"""

from __future__ import annotations

import pytest

from src.workers.tasks.permit_automation import (
    _PORTAL_SIDE_ERROR_CODES,
    _fallback_failure_summary,
)


class TestMidCheckoutCodesAreNotRetryEligible:
    """B4a: a failure at or after cart/checkout must never be auto-retried."""

    @pytest.mark.parametrize(
        "error_code",
        [
            "cart_checkout_failed",
            "cart_empty_after_enroll",
            "converge_not_reached",
            "converge_checkout_not_found",
        ],
    )
    def test_mid_checkout_code_is_not_in_the_portal_side_set(
        self, error_code: str
    ) -> None:
        assert error_code not in _PORTAL_SIDE_ERROR_CODES

    @pytest.mark.parametrize(
        "error_code",
        [
            "cart_checkout_failed",
            "cart_empty_after_enroll",
            "converge_not_reached",
            "converge_checkout_not_found",
        ],
    )
    def test_fallback_summary_carries_no_portal_issue_banner(
        self, error_code: str
    ) -> None:
        failure = _fallback_failure_summary(
            "oregon", error_code, "The portal did not confirm the checkout."
        )

        # No portal_issue banner means retry_eligible can never become True
        # downstream (`_finalize_permit_result` / `_save_failure_proof` both
        # gate retry_eligible on `bool(failure["portal_issue"])`).
        assert failure["portal_issue"] is None

    def test_a_genuine_portal_outage_code_is_unaffected(self) -> None:
        """Regression guard: the fix must not blanket-disable retry
        eligibility for codes that are genuinely safe to retry (the portal
        never got far enough to touch payment)."""
        assert "portal_unavailable" in _PORTAL_SIDE_ERROR_CODES
        failure = _fallback_failure_summary(
            "kentucky", "portal_unavailable", "The portal did not respond."
        )
        assert failure["portal_issue"] is not None


class TestAutomationInterruptedReconciliation:
    """B4b: classify_portal_exception (core) and _fallback_failure_summary
    (api) must agree that an interrupted run is not retry-eligible — an
    automation that dropped mid-flight may have already enrolled or paid."""

    def test_not_in_the_portal_side_set(self) -> None:
        assert "automation_interrupted" not in _PORTAL_SIDE_ERROR_CODES

    def test_fallback_summary_agrees_with_core_classification(self) -> None:
        from fleetmule_core.integrations.permits.http_base import (
            classify_portal_exception,
        )

        # An exception whose text trips the "our own infrastructure died"
        # markers classify_portal_exception uses for automation_interrupted.
        core_summary = classify_portal_exception(
            RuntimeError("TargetClosedError: browser has been closed"),
            portal_label="Oregon Trucking Online",
        )
        assert core_summary.category == "automation_interrupted"
        assert core_summary.portal_issue is None
        assert core_summary.retry_eligible is False

        api_summary = _fallback_failure_summary(
            "oregon",
            "automation_interrupted",
            "The automated session ended before the request could finish.",
        )

        # Both code paths must land on the same verdict: no portal-issue
        # banner, so no scheduled retry is ever offered for this category.
        assert api_summary["portal_issue"] == core_summary.portal_issue is None


class TestAmbiguousResponseStaysExcluded:
    """Review-round-3: do not add ``ambiguous_response`` back to
    ``_PORTAL_SIDE_ERROR_CODES``.

    Core's own emitters for this category (Oregon's "step 2 form never
    appeared", NM/NY's ``confirmation_not_parsed``, CTC's
    ``payment_unconfirmed``) all set ``portal_issue`` truthy — but every one
    of their own suggested-action strings warns some version of "the payment
    may have gone through, check before retrying, to avoid a duplicate
    charge". The ambiguity this category names IS about whether a payment
    already landed. That is not something the worker's primary gate can rule
    out for it in the ordinary enrollment/document-fetch flow (only
    payment-only operations like the CTC past-due fee task force
    ``retry_offer=False``) — so this table is the ONLY backstop against
    auto-retrying an unconfirmed-payment failure today, and it must hold
    until a fleetmule-core follow-up gives payment-confirmation-ambiguous
    failures their own operation-scoped ineligibility at the source.
    """

    def test_ambiguous_response_is_not_in_the_portal_side_set(self) -> None:
        assert "ambiguous_response" not in _PORTAL_SIDE_ERROR_CODES

    def test_captcha_failed_and_unknown_remain_included(self) -> None:
        """Regression guard: the fix for this category must not have swept
        the other two review-round-2 additions out with it — those genuinely
        have no payment-confirmation ambiguity."""
        assert "captcha_failed" in _PORTAL_SIDE_ERROR_CODES
        assert "unknown" in _PORTAL_SIDE_ERROR_CODES


class TestPaymentPathsNeverOfferRetry:
    """B4d: retry_offer=False must survive `_save_failure_proof` even when
    the failure otherwise looks portal-side."""

    async def test_save_failure_proof_forces_retry_ineligible_when_offer_is_false(
        self, db, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from contextlib import asynccontextmanager
        from unittest.mock import MagicMock

        from src.workers.tasks import permit_automation as mod

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        fake_s3 = MagicMock()
        fake_s3.upload_file.return_value = True
        fake_s3.get_presigned_download_url.return_value = None

        monkeypatch.setattr(mod, "get_async_db", mock_get_async_db)
        monkeypatch.setattr(
            "fleetmule_core.integrations.s3.get_s3_service", lambda: fake_s3
        )

        async def fake_report(**kwargs):
            return None

        monkeypatch.setattr(
            "src.services.permit_linear_service.report_permit_failure_to_linear",
            fake_report,
        )

        result = await mod._save_failure_proof(
            carrier_id=1,
            vehicle_id=1,
            user_id=1,
            permit_type="california_ctc",
            portal_name="California CTC",
            # A code that WOULD get a portal_issue banner if this were a
            # retryable document fetch...
            error="portal_unavailable",
            message="The portal did not respond.",
            proof_bytes=None,
            operation="Pay past-due CTC fee",
            # ...but this is a payment operation, so no retry may ever be
            # offered for it, whatever the underlying error code looks like.
            retry_offer=False,
        )

        assert result["failure"]["portal_issue"] is not None  # sanity check
        assert result["failure"]["retry_eligible"] is False

    async def test_pay_ctc_past_due_fee_failure_never_requests_a_retry_offer(
        self, db, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The CTC payment task must always call `_save_failure_proof` with
        `retry_offer=False` on a failed payment — asserted directly against
        the wiring, since the retry scheduler only knows how to re-run a
        document fetch, not a payment."""
        from contextlib import asynccontextmanager
        from unittest.mock import AsyncMock, MagicMock, patch

        from fleetmule_core.integrations.permits.http_base import (
            PermitOperationResult,
        )
        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
        from fleetmule_core.models.credential import ClientCredential
        from fleetmule_core.models.driver import Vehicle

        carrier = Client(
            name="CTC Payment Retry Test Carrier",
            usdot_number="9333003",
            state="CA",
        )
        await carrier.save(db)
        vehicle = Vehicle(
            client_id=carrier.id,
            unit_number="CTC-PAY-01",
            vin="1XPWD40X1ED215399",
        )
        await vehicle.save(db)
        credential = ClientCredential(
            client_id=carrier.id,
            portal_name="california_ctc_portal",
            username="ctcuser",
            password="ctcpass",
            totp_secret=None,
        )
        await credential.save(db)
        config = CarrierPermitConfig(
            client_id=carrier.id,
            permit_type="california_ctc",
            credential_id=credential.id,
            is_active=True,
            config_data={},
        )
        await config.save(db)

        fake_card = MagicMock()
        fake_card.card_number_decrypted = "4111111111111111"
        fake_card.card_expiry_decrypted = "1230"
        fake_card.card_cvv_decrypted = "123"
        fake_card.card_holder_name = "Test Holder"
        fake_card.billing_address = None
        fake_card.billing_city = None
        fake_card.billing_state = None
        fake_card.billing_zip = None

        ctc_client = AsyncMock()
        # A portal-unavailable-flavoured payment failure — the sort of code
        # that WOULD get a portal_issue banner outside a payment context.
        ctc_client.pay_past_due_fee = AsyncMock(
            return_value=PermitOperationResult(
                success=False,
                message="The portal did not respond.",
                error="portal_unavailable",
            )
        )
        ctc_client_class = MagicMock(return_value=ctc_client)

        captured: dict = {}

        async def fake_save_failure_proof(**kwargs):
            captured.update(kwargs)
            return {"success": False, "error": kwargs["error"]}

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        with (
            patch(
                "src.workers.tasks.permit_automation.get_async_db",
                mock_get_async_db,
            ),
            patch(
                "fleetmule_core.integrations.permits.california_ctc_http.CaliforniaCTCClient",
                ctc_client_class,
            ),
            patch(
                "src.workers.tasks.permit_automation._load_carrier_permit_cards",
                AsyncMock(return_value=[fake_card]),
            ),
            patch(
                "src.workers.tasks.permit_automation._save_failure_proof",
                new=fake_save_failure_proof,
            ),
        ):
            from src.workers.tasks.permit_automation import _pay_ctc_past_due_fee

            await _pay_ctc_past_due_fee(carrier.id, vehicle.id, user_id=1)

        assert captured["retry_offer"] is False
