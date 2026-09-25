"""Verify Motive credential resolution from the per-carrier credential vault.

Motive OAuth apps are registered per carrier, so there is deliberately no
deployment-level fallback: a platform-wide app would let one carrier's
credentials authorise another carrier's connection.
"""

import pytest
from fleetmule_core.integrations.motive.credentials import (
    get_motive_credentials,
    is_motive_portal_name,
    motive_credentials_configured,
)
from fleetmule_core.models.credential import ClientCredential, CredentialStatus


async def _mk(db, carrier, **over):
    d = {
        "client_id": carrier.id,
        "portal_name": "motive",
        "username": "VAULT_CID",
        "password": "VAULT_SECRET",
        "portal_url": "https://vault.example/cb",
        "status": CredentialStatus.verified,
    }
    d.update(over)
    c = ClientCredential(**d)
    await c.save(db)
    return c


class TestMotiveCredentialResolution:
    async def test_resolves_usable_vault_row(self, db, test_user):
        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7200001")
        await _mk(db, carrier)
        r = await get_motive_credentials(db, carrier.id)
        assert r is not None
        assert r.client_id == "VAULT_CID"
        assert r.client_secret == "VAULT_SECRET"
        assert await motive_credentials_configured(db, carrier.id) is True

    async def test_no_vault_row_returns_none(self, db, test_user):
        """There is no environment fallback by design — a platform-level app
        must never authorise a carrier's connection."""
        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7200002")
        assert await get_motive_credentials(db, carrier.id) is None
        assert await motive_credentials_configured(db, carrier.id) is False

    async def test_verified_preferred_over_submitted(self, db, test_user):
        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7200004")
        await _mk(db, carrier, username="SUBMITTED", status=CredentialStatus.submitted)
        await _mk(db, carrier, username="VERIFIED", status=CredentialStatus.verified)
        r = await get_motive_credentials(db, carrier.id)
        assert r.client_id == "VERIFIED"

    @pytest.mark.parametrize(
        ("over", "reason"),
        [
            ({"password": "   "}, "a row missing the secret cannot mint a token"),
            ({"username": ""}, "a row missing the client id cannot mint a token"),
            (
                {"status": CredentialStatus.rejected},
                "a rejected row must not be used",
            ),
        ],
    )
    async def test_unusable_vault_row_ignored(self, db, test_user, over, reason):
        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7200005")
        await _mk(db, carrier, **over)
        assert await get_motive_credentials(db, carrier.id) is None, reason
        assert await motive_credentials_configured(db, carrier.id) is False

    async def test_carrier_isolation(self, db, test_user):
        """Carrier A's vault row must never resolve for carrier B."""
        from tests.integration.test_integrations import _make_carrier

        a = await _make_carrier(db, test_user, usdot="7200007")
        b = await _make_carrier(db, test_user, usdot="7200008")
        await _mk(db, a, username="A_ONLY")
        assert await get_motive_credentials(db, b.id) is None
        resolved = await get_motive_credentials(db, a.id)
        assert resolved.client_id == "A_ONLY"

    async def test_portal_name_matching(self):
        assert is_motive_portal_name("motive")
        assert is_motive_portal_name("motive_api")
        assert is_motive_portal_name("Motive ELD")
        assert is_motive_portal_name("  MOTIVE  ")
        assert not is_motive_portal_name("samsara")
        assert not is_motive_portal_name(None)
