"""Integration tests for EMAIL-DELIV-B — consent-confirmation email idempotency.

``PATCH /apply/{token}/consents`` fires the signed-consent confirmation email
as a background task. Before the fix, the Resend idempotency key was fixed
per driver forever (``public:consent:{driver.id}:confirm``) while the
attached PDF embedded ``datetime.now(UTC)`` on every call, so any second
attempt within Resend's 24h idempotency window collided: same key, different
body, 400 — and the email was never delivered.

The idempotency key is derived from the *deterministic inputs* the PDF is
built from (``signed_date``, signature name/data, SSN, license number,
recipient) rather than from the rendered PDF bytes themselves.
``pdf_service.generate_all_consents_pdf`` is a real (if unpatched) reportlab
call that stamps a wall-clock ``/CreationDate`` and a per-run ``/ID`` — two
calls with byte-for-byte identical arguments still produce different bytes
(confirmed empirically against the pinned fleetmule-core). A key built from
``pdf_bytes`` would therefore mint a fresh key on every attempt and never
dedupe against itself; these tests stub the renderer to return *different*
bytes on every call (regardless of whether the inputs repeat) specifically to
prove the key does not depend on the rendered output.

These tests cover the two collision shapes named in the ticket:

  - Retrying the *same* signing (an identical PATCH resubmitted, e.g. a
    network retry) must reuse an identical idempotency key, even though the
    (unpatched-renderer-realistic) PDF bytes differ between the two calls.
  - Two *different* signings for the same driver (a genuine re-signing with
    different signature data) must never share a key.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from itertools import count
from unittest.mock import MagicMock, patch

from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import ApplicationStatus, Driver
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


def _naive_utc_now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


async def _make_driver(db: AsyncSession, *, usdot: str) -> Driver:
    carrier = Client(
        name=f"Consent Idem Co {usdot}",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=0,
    )
    await carrier.save(db)

    driver = Driver(
        client_id=carrier.id,
        first_name="Ivy",
        last_name="Driver",
        application_status=ApplicationStatus.in_progress,
        application_consent_last_sent_at=_naive_utc_now() - timedelta(hours=1),
    )
    await driver.save(db)
    return driver


def _non_deterministic_pdf_side_effect():
    """Return a fresh side-effect callable that mimics fleetmule-core's real
    renderer: a NEW byte string on every call, regardless of whether the
    call's arguments are identical to the previous one — standing in for
    reportlab's wall-clock ``/CreationDate`` and per-run ``/ID``.

    A fresh counter per test avoids any cross-test shared state.
    """
    counter = count(1)

    def _side_effect(**kwargs: object) -> bytes:
        return f"PDFSTUB-NON-DETERMINISTIC-CALL-{next(counter)}".encode()

    return _side_effect


class TestConsentConfirmationEmailIdempotency:
    async def test_retry_of_same_signing_reuses_identical_key(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A duplicate PATCH of the exact same signing must reuse the same
        idempotency key even though the (realistically non-deterministic)
        renderer returns different bytes on each call — the key must not be
        derived from the rendered PDF (EMAIL-DELIV-B, root cause 1)."""
        driver = await _make_driver(db, usdot="9990001")

        body = {
            "signature_name": "Ivy Driver",
            "signature_data": "data:image/png;base64,AAAA",
            "fcra_consent": True,
            "send_copy_email": "ivy@example.com",
        }

        mock_email = MagicMock()
        mock_pdf = MagicMock()
        mock_pdf.generate_all_consents_pdf.side_effect = (
            _non_deterministic_pdf_side_effect()
        )

        with (
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=mock_email,
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", mock_pdf),
        ):
            r1 = await client.patch(
                f"/api/v1/public/apply/{driver.application_token}/consents",
                json=body,
            )
            assert r1.status_code == 200

            r2 = await client.patch(
                f"/api/v1/public/apply/{driver.application_token}/consents",
                json=body,
            )
            assert r2.status_code == 200

        assert mock_email.send_consents_confirmation.call_count == 2
        call1 = mock_email.send_consents_confirmation.call_args_list[0]
        call2 = mock_email.send_consents_confirmation.call_args_list[1]

        # The stubbed renderer returns different bytes every call (as the
        # real one does) — the fix does not depend on that changing.
        assert call1.args[2] != call2.args[2]
        # But the idempotency key — built from the deterministic signing
        # inputs, not the rendered bytes — is identical across the retry.
        assert call1.kwargs["idempotency_key"] == call2.kwargs["idempotency_key"]
        assert call1.kwargs["idempotency_key"].startswith(
            f"public:consent:{driver.id}:confirm:"
        )

    async def test_two_different_signings_never_share_a_key(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A materially different signing for the same driver (different
        signature data) must never collide with the previous one's key."""
        driver = await _make_driver(db, usdot="9990002")

        mock_email = MagicMock()
        mock_pdf = MagicMock()
        mock_pdf.generate_all_consents_pdf.side_effect = (
            _non_deterministic_pdf_side_effect()
        )

        with (
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=mock_email,
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", mock_pdf),
        ):
            r1 = await client.patch(
                f"/api/v1/public/apply/{driver.application_token}/consents",
                json={
                    "signature_name": "Ivy Driver",
                    "signature_data": "data:image/png;base64,AAAA",
                    "send_copy_email": "ivy@example.com",
                },
            )
            assert r1.status_code == 200

            # signature_data is not in CONSENT_FIELDS (not irrevocable), so a
            # genuine re-signing is a legitimate, supported update.
            r2 = await client.patch(
                f"/api/v1/public/apply/{driver.application_token}/consents",
                json={
                    "signature_name": "Ivy Driver",
                    "signature_data": "data:image/png;base64,BBBB",
                    "send_copy_email": "ivy@example.com",
                },
            )
            assert r2.status_code == 200

        assert mock_email.send_consents_confirmation.call_count == 2
        call1 = mock_email.send_consents_confirmation.call_args_list[0]
        call2 = mock_email.send_consents_confirmation.call_args_list[1]

        assert call1.kwargs["idempotency_key"] != call2.kwargs["idempotency_key"]
        # Both keys stay scoped to the same driver.
        prefix = f"public:consent:{driver.id}:confirm:"
        assert call1.kwargs["idempotency_key"].startswith(prefix)
        assert call2.kwargs["idempotency_key"].startswith(prefix)

    async def test_two_different_drivers_never_share_a_key(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Sanity check: distinct drivers with coincidentally identical
        signing content still get distinct keys (the driver id is part of
        the key prefix)."""
        driver_a = await _make_driver(db, usdot="9990003")
        driver_b = await _make_driver(db, usdot="9990004")

        mock_email = MagicMock()
        mock_pdf = MagicMock()
        mock_pdf.generate_all_consents_pdf.side_effect = (
            _non_deterministic_pdf_side_effect()
        )

        body = {
            "signature_name": "Ivy Driver",
            "signature_data": "data:image/png;base64,AAAA",
            "send_copy_email": "ivy@example.com",
        }

        with (
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=mock_email,
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", mock_pdf),
        ):
            r1 = await client.patch(
                f"/api/v1/public/apply/{driver_a.application_token}/consents",
                json=body,
            )
            assert r1.status_code == 200
            r2 = await client.patch(
                f"/api/v1/public/apply/{driver_b.application_token}/consents",
                json=body,
            )
            assert r2.status_code == 200

        call1 = mock_email.send_consents_confirmation.call_args_list[0]
        call2 = mock_email.send_consents_confirmation.call_args_list[1]
        assert call1.kwargs["idempotency_key"] != call2.kwargs["idempotency_key"]
