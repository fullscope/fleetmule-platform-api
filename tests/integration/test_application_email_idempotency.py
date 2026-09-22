"""Integration tests for EMAIL-DELIV-B — application-confirmation email
idempotency key (``public:app:{driver.id}:confirm:{digest}``).

Unlike the sibling consent-confirmation path, this key is **not** pinned to
be stable across a retry: the hashed payload carries
``DriverApplication.submitted_at``, which ``sign_application`` sets fresh to
``datetime.now(UTC)`` on every call and which is not stripped (only
``created_at``/``updated_at`` are). So the key moves with the body on every
submission attempt, by construction — there is no stored signing timestamp
here to pin it to the way the consent path pins to ``app.updated_at``. That
is still safe: it can never produce Resend's body-mismatch rejection (the
key only repeats when the body repeats), it just means the key is unique per
attempt rather than deduping retries. These tests assert exactly that: the
documented key prefix, and that two different submissions never collide —
NOT that a retry reuses a key, which cannot hold on this path.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import ApplicationStatus, Driver
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


def _complete_app_patch():
    return patch(
        "fleetmule_core.models.driver_application.DriverApplication.get_progress",
        return_value=(100, [], []),
    )


async def _make_candidate(db: AsyncSession, *, usdot: str) -> Driver:
    carrier = Client(
        name=f"App Idem Co {usdot}",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)

    driver = Driver(
        client_id=carrier.id,
        first_name="Alex",
        last_name="Applicant",
        application_status=ApplicationStatus.in_progress,
    )
    await driver.save(db)
    await driver.get_application(db)
    return driver


class TestApplicationConfirmationEmailIdempotency:
    async def test_key_carries_the_documented_prefix(
        self, client: AsyncClient, db: AsyncSession
    ):
        driver = await _make_candidate(db, usdot="9990010")

        mock_email = MagicMock()
        mock_pdf = MagicMock()
        mock_pdf.generate_application_pdf.return_value = b"PDFSTUB"

        with (
            _complete_app_patch(),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=mock_email,
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", mock_pdf),
        ):
            response = await client.post(
                f"/api/v1/public/apply/{driver.application_token}/sign",
                json={
                    "signer_name": "Alex Applicant",
                    "send_copy_email": "alex@example.com",
                },
            )
        assert response.status_code == 200

        mock_email.send_application_confirmation.assert_called_once()
        call_kwargs = mock_email.send_application_confirmation.call_args.kwargs
        assert call_kwargs["idempotency_key"].startswith(
            f"public:app:{driver.id}:confirm:"
        )

    async def test_two_different_submissions_never_share_a_key(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Two distinct sign attempts must never collide on the same
        idempotency key — the "different body -> different key" half of the
        invariant. There is no "retry reuses key" half to assert on this
        path (see module docstring): each submission's ``submitted_at`` is
        fresh, so the key always moves with it.

        Two different drivers rather than one driver signing twice:
        ``_get_app_by_token`` 400s a second ``/sign`` call once
        ``application_status == submitted`` (structurally, this endpoint
        cannot be resubmitted through for the same driver), so a real
        "second submission" has to be a different driver — which still
        exercises the same key-derivation code path with a genuinely
        different ``res`` body (different driver id, name, and
        ``submitted_at``)."""
        driver_a = await _make_candidate(db, usdot="9990011")
        driver_b = await _make_candidate(db, usdot="9990012")

        mock_email = MagicMock()
        mock_pdf = MagicMock()
        mock_pdf.generate_application_pdf.return_value = b"PDFSTUB"

        with (
            _complete_app_patch(),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=mock_email,
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", mock_pdf),
        ):
            r1 = await client.post(
                f"/api/v1/public/apply/{driver_a.application_token}/sign",
                json={
                    "signer_name": "Alex Applicant",
                    "send_copy_email": "alex@example.com",
                },
            )
            assert r1.status_code == 200

            r2 = await client.post(
                f"/api/v1/public/apply/{driver_b.application_token}/sign",
                json={
                    "signer_name": "Alex Applicant",
                    "send_copy_email": "alex@example.com",
                },
            )
            assert r2.status_code == 200

        assert mock_email.send_application_confirmation.call_count == 2
        call1, call2 = mock_email.send_application_confirmation.call_args_list
        key1 = call1.kwargs["idempotency_key"]
        key2 = call2.kwargs["idempotency_key"]

        assert key1 != key2
        assert key1.startswith(f"public:app:{driver_a.id}:confirm:")
        assert key2.startswith(f"public:app:{driver_b.id}:confirm:")
