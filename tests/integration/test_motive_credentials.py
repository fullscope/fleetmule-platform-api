"""Verify Motive credential resolution: vault-first, env fallback."""

from fleetmule_core.integrations.motive.credentials import (
    MotiveCredentialsError,
    is_motive_portal_name,
    resolve_motive_app_credentials,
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


class Enc:
    def encrypt(self, s):
        return s

    def decrypt(self, s):
        return s


class TestMotiveCredentialResolution:
    async def test_vault_row_wins_over_env(self, db, test_user):
        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7200001")
        await _mk(db, carrier)
        r = await resolve_motive_app_credentials(
            db,
            carrier.id,
            encryption_svc=Enc(),
            env_client_id="ENV_CID",
            env_client_secret="ENV_SECRET",
            env_redirect_uri="https://env.example/cb",
        )
        assert r.source == "carrier_credential"
        assert r.client_id == "VAULT_CID"
        assert r.client_secret == "VAULT_SECRET"
        assert r.redirect_uri == "https://vault.example/cb"

    async def test_falls_back_to_env_when_no_vault_row(self, db, test_user):
        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7200002")
        r = await resolve_motive_app_credentials(
            db,
            carrier.id,
            encryption_svc=Enc(),
            env_client_id="ENV_CID",
            env_client_secret="ENV_SECRET",
            env_redirect_uri="https://env.example/cb",
        )
        assert r.source == "env"
        assert r.client_id == "ENV_CID"

    async def test_vault_row_inherits_env_redirect_when_portal_url_blank(
        self, db, test_user
    ):
        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7200003")
        await _mk(db, carrier, portal_url=None)
        r = await resolve_motive_app_credentials(
            db,
            carrier.id,
            encryption_svc=Enc(),
            env_client_id="",
            env_client_secret="",
            env_redirect_uri="https://env.example/cb",
        )
        assert r.redirect_uri == "https://env.example/cb"

    async def test_verified_preferred_over_submitted(self, db, test_user):
        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7200004")
        await _mk(db, carrier, username="SUBMITTED", status=CredentialStatus.submitted)
        await _mk(db, carrier, username="VERIFIED", status=CredentialStatus.verified)
        r = await resolve_motive_app_credentials(db, carrier.id, encryption_svc=Enc())
        assert r.client_id == "VERIFIED"

    async def test_incomplete_vault_row_ignored(self, db, test_user):
        """A row missing the secret cannot mint a token — must not be chosen."""
        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7200005")
        await _mk(db, carrier, password="   ")
        r = await resolve_motive_app_credentials(
            db,
            carrier.id,
            encryption_svc=Enc(),
            env_client_id="ENV_CID",
            env_client_secret="ENV_SECRET",
            env_redirect_uri="https://env.example/cb",
        )
        assert r.source == "env"

    async def test_no_vault_no_env_raises(self, db, test_user):
        import pytest

        from tests.integration.test_integrations import _make_carrier

        carrier = await _make_carrier(db, test_user, usdot="7200006")
        with pytest.raises(MotiveCredentialsError):
            await resolve_motive_app_credentials(db, carrier.id, encryption_svc=Enc())

    async def test_carrier_isolation(self, db, test_user):
        """Carrier A's vault row must never resolve for carrier B."""
        from tests.integration.test_integrations import _make_carrier

        a = await _make_carrier(db, test_user, usdot="7200007")
        b = await _make_carrier(db, test_user, usdot="7200008")
        await _mk(db, a, username="A_ONLY")
        r = await resolve_motive_app_credentials(
            db,
            b.id,
            encryption_svc=Enc(),
            env_client_id="ENV_CID",
            env_client_secret="ENV_SECRET",
            env_redirect_uri="https://env.example/cb",
        )
        assert r.source == "env" and r.client_id != "A_ONLY"

    async def test_portal_name_matching(self):
        assert is_motive_portal_name("motive")
        assert is_motive_portal_name("Motive ELD")
        assert is_motive_portal_name("  MOTIVE  ")
        assert not is_motive_portal_name("samsara")
        assert not is_motive_portal_name(None)
