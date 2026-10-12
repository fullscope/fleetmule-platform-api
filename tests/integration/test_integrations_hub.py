"""
Integration tests for the Integrations hub aggregate status endpoint.

Route: GET /api/v1/carriers/{client_id}/integrations/hub-status
"""

import pytest
from fleetmule_core.db.encryption import get_encryption_service
from fleetmule_core.models.bot_allowed_dm import BotAllowedDM
from fleetmule_core.models.bot_allowed_group import BotAllowedGroup
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationProvider,
    IntegrationRegion,
    IntegrationStatus,
    TelematicsProvider,
)
from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
from fleetmule_core.models.credential import ClientCredential, CredentialStatus
from fleetmule_core.models.permit import PermitType
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.user import User
from httpx import AsyncClient
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

from src.schemas.integration import HUB_CONNECTOR_KEYS
from tests.conftest import give_carrier_access


@pytest.fixture(autouse=True)
def _platform_creds_unset(test_settings, monkeypatch):
    """Pin platform-managed credentials to *unset* for every test in this
    module, regardless of the host `.env` (APP_TAZWORKS__*,
    APP_FMCSA_PSP__API_KEY, APP_FMCSA_CLEARINGHOUSE__* leak through
    `test_settings` and would flip mvrcheck/psp/clearinghouse to
    `auto_connected` on developer machines).

    Tests that exercise the auto-connected path re-set these explicitly in
    their bodies (their monkeypatch runs after this autouse fixture).
    """
    monkeypatch.setattr(test_settings.tazworks, "api_token", SecretStr(""))
    monkeypatch.setattr(test_settings.tazworks, "client_guid", "")
    monkeypatch.setattr(test_settings.tazworks, "client_product_guid", "")
    monkeypatch.setattr(test_settings.fmcsa_psp, "api_key", SecretStr(""))
    monkeypatch.setattr(test_settings.fmcsa_clearinghouse, "email", "")
    monkeypatch.setattr(test_settings.fmcsa_clearinghouse, "password", SecretStr(""))
    monkeypatch.setattr(test_settings.fmcsa_clearinghouse, "totp_secret", SecretStr(""))


async def _make_carrier(
    db: AsyncSession, user: User, *, usdot: str = "9000001"
) -> Client:
    carrier = Client(
        name="Hub Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    await give_carrier_access(db, user, carrier)
    return carrier


async def _connect_screening(
    db: AsyncSession,
    client_id: int,
    provider: IntegrationProvider,
    *,
    settings: dict,
    secret: str | None = None,
):
    """Create a screening integration row the way the PUT route would."""
    from fleetmule_core.models.carrier_integration import CarrierIntegration

    row = CarrierIntegration(
        client_id=client_id,
        provider=provider,
        api_token_encrypted=(
            get_encryption_service().encrypt(secret) if secret else None
        ),
        settings=settings,
    )
    await row.save(db)
    return row


class TestIntegrationsHubEndpointAuth:
    """401 / 403 / 200 access checks."""

    @pytest.mark.asyncio
    async def test_get_hub_status_unauthenticated_returns_401(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9100001")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status"
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_get_hub_status_without_carrier_role_returns_403_or_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        # Carrier belongs to admin_user; test_user has no membership at all.
        carrier = await _make_carrier(db, admin_user, usdot="9100002")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code in (403, 404)

    @pytest.mark.asyncio
    async def test_get_hub_status_as_carrier_owner_returns_200(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9100003")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert "connectors" in body
        assert "generated_at" in body


class TestIntegrationsHubEndpointEmptyCarrier:
    """A brand-new carrier with zero configuration."""

    @pytest.mark.asyncio
    async def test_get_hub_status_empty_carrier_returns_all_keys_with_defaults(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
        test_settings,
    ):
        # UnifiedChat is forced on globally for the rest of the suite.
        monkeypatch.setattr(test_settings, "UNIFIEDCHAT_ENABLED", False)

        carrier = await _make_carrier(db, admin_user, usdot="9200001")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        connectors = {c["key"]: c for c in body["connectors"]}

        # Every key present, exactly once.
        assert sorted(connectors.keys()) == sorted(HUB_CONNECTOR_KEYS)
        assert len(body["connectors"]) == len(HUB_CONNECTOR_KEYS) == 21

        # Telematics — nothing configured.
        for key in ("samsara", "datatruck", "quickmanage", "motive"):
            assert connectors[key]["status"] == "not_connected"

        # Screening — tazworks (mvrcheck) and medstop are the product
        # defaults, so they're "selected" even with no explicit carrier
        # settings; with the platform env unset both need attention.
        assert connectors["mvrcheck"]["status"] == "needs_attention"
        # medstop is the product-default drug-test provider, so an absent row
        # is a live problem rather than merely "not connected".
        assert connectors["medstop"]["status"] == "needs_attention"
        assert connectors["accusource"]["status"] == "not_connected"
        assert connectors["quest"]["status"] == "not_connected"

        # Permits — no config rows anywhere.
        for key in (
            "permit_kentucky",
            "permit_oregon",
            "permit_new_mexico",
            "permit_new_york",
            "permit_california_ctc",
        ):
            assert connectors[key]["status"] == "not_connected"

        # FMCSA compliance — auto-connected from the fixture's USDOT number;
        # PSP/Clearinghouse env unset.
        assert connectors["fmcsa"]["status"] == "auto_connected"
        assert connectors["psp"]["status"] == "not_connected"
        assert connectors["clearinghouse"]["status"] == "not_connected"

        # Communication.
        assert connectors["telegram_molly"]["status"] == "not_connected"
        assert connectors["inbox_email"]["status"] == "unavailable"
        assert connectors["inbox_phone"]["status"] == "unavailable"
        assert connectors["inbox_telegram"]["status"] == "unavailable"


class TestIntegrationsHubEndpointFullyConnected:
    """A carrier with a mix of connected / error / needs-attention state."""

    @pytest.mark.asyncio
    async def test_get_hub_status_reflects_configured_connectors(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9300001")

        # Samsara — active with a registered webhook.
        samsara = CarrierIntegration(
            client_id=carrier.id,
            provider=TelematicsProvider.samsara,
            api_token_encrypted="enc-token",
            region=IntegrationRegion.us,
            status=IntegrationStatus.active,
            samsara_webhook_id="wh_123",
        )
        await samsara.save(db)

        # Datatruck — error status.
        datatruck = CarrierIntegration(
            client_id=carrier.id,
            provider=TelematicsProvider.datatruck,
            api_token_encrypted="enc-token",
            region=IntegrationRegion.us,
            status=IntegrationStatus.error,
            last_sync_error="Invalid credentials",
        )
        await datatruck.save(db)

        # Permits: Kentucky verified+active → connected; Oregon configured
        # but not yet verified → needs_attention.
        kentucky = CarrierPermitConfig(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            credential_id=None,
            is_active=True,
            credential_verified=True,
        )
        # credential_id is required for "connected" per the status rules —
        # attach a real credential row.
        ky_cred = ClientCredential(
            client_id=carrier.id,
            portal_name="kentucky_kyu_portal",
            permit_type=PermitType.kentucky,
            username="u",
            password="p",
            status=CredentialStatus.verified,
        )
        await ky_cred.save(db)
        kentucky.credential_id = ky_cred.id
        await kentucky.save(db)

        oregon = CarrierPermitConfig(
            client_id=carrier.id,
            permit_type=PermitType.oregon,
            credential_id=None,
            is_active=True,
            credential_verified=False,
        )
        await oregon.save(db)

        # Telegram Molly — active bot group.
        group = BotAllowedGroup(
            telegram_group_id="-100123",
            telegram_group_title="Ops",
            client_id=carrier.id,
            is_active=True,
        )
        await group.save(db)

        # MedStop — selected as drug-test provider with usable vault creds.
        carrier.settings = {
            "default_providers": {"mvr": "disabled", "drug_test": "medstop"}
        }
        await carrier.save(db)
        await _connect_screening(
            db,
            carrier.id,
            IntegrationProvider.medstop,
            settings={"medstop_username": "medstop-user"},
            secret="medstop-pass",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        connectors = {c["key"]: c for c in response.json()["connectors"]}

        assert connectors["samsara"]["status"] == "connected"
        assert connectors["samsara"]["meta"]["webhook_registered"] is True

        assert connectors["datatruck"]["status"] == "needs_attention"
        assert connectors["datatruck"]["detail"] == "Invalid credentials"

        assert connectors["permit_kentucky"]["status"] == "connected"
        assert connectors["permit_oregon"]["status"] == "needs_attention"

        assert connectors["telegram_molly"]["status"] == "connected"

        assert connectors["medstop"]["status"] == "connected"
        # mvr disabled explicitly -> tazworks not selected -> not_connected
        assert connectors["mvrcheck"]["status"] == "not_connected"

    @pytest.mark.asyncio
    async def test_get_hub_status_accusource_selected_unconfigured_needs_attention(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9300002")
        carrier.settings = {"default_providers": {"mvr": "accusource"}}
        await carrier.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        connectors = {c["key"]: c for c in response.json()["connectors"]}
        # No AccuSource vault row for this carrier.
        assert connectors["accusource"]["status"] == "needs_attention"
        assert connectors["accusource"]["meta"]["selected_for"] == ["mvr"]


class TestIntegrationsHubEndpointFlagsOn:
    """Feature flags on, with real config behind them."""

    @pytest.mark.asyncio
    async def test_get_hub_status_inbox_email_connected_via_oauth(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        # test_settings forces APP_UNIFIEDCHAT_ENABLED=true already.
        carrier = await _make_carrier(db, admin_user, usdot="9400001")

        inbox = UcInbox(
            name="Carrier Mail",
            type=UcInboxType.custom,
            carrier_id=carrier.id,
            additional_attributes={
                "channels": {
                    "email": {
                        "auth_method": "oauth",
                        "oauth_refresh_token_encrypted": "enc-refresh-token",
                        "oauth_provider": "google",
                    }
                }
            },
        )
        await inbox.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        connectors = {c["key"]: c for c in response.json()["connectors"]}
        assert connectors["inbox_email"]["status"] == "connected"
        # Untouched channels stay not_connected, not swept up as connected.
        assert connectors["inbox_phone"]["status"] == "not_connected"
        assert connectors["inbox_telegram"]["status"] == "not_connected"

    @pytest.mark.asyncio
    async def test_get_hub_status_motive_no_api_key_not_connected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9400002")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        connectors = {c["key"]: c for c in response.json()["connectors"]}
        # Offered like Samsara; not connected until an API key is saved.
        assert connectors["motive"]["status"] == "not_connected"


class TestIntegrationsHubEndpointAutoConnectedAmendment:
    """Platform-managed connectors (mvrcheck) are auto_connected the moment
    their env credentials are configured — regardless of whether the carrier
    has selected that vendor in default_providers. Selection only affects
    ``meta.selected_for``, never the status itself.

    AccuSource is per-carrier vault and is never auto_connected.
    """

    @pytest.mark.asyncio
    async def test_get_hub_status_mvrcheck_auto_connected_when_env_set_but_unselected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
        test_settings,
    ):
        from pydantic import SecretStr

        monkeypatch.setattr(test_settings.tazworks, "api_token", SecretStr("tok"))
        monkeypatch.setattr(test_settings.tazworks, "client_guid", "guid-123")
        monkeypatch.setattr(
            test_settings.tazworks, "client_product_guid", "product-guid-123"
        )

        carrier = await _make_carrier(db, admin_user, usdot="9700001")
        # Carrier explicitly picked a different MVR vendor — tazworks is NOT
        # selected — yet the platform env credentials must still win.
        carrier.settings = {"default_providers": {"mvr": "accusource"}}
        await carrier.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        connectors = {c["key"]: c for c in response.json()["connectors"]}
        assert connectors["mvrcheck"]["status"] == "auto_connected"
        assert connectors["mvrcheck"]["meta"]["selected_for"] == []

    @pytest.mark.asyncio
    async def test_get_hub_status_accusource_configured_but_unselected_is_connected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9700002")
        carrier.settings = {
            "default_providers": {"mvr": "tazworks", "drug_test": "medstop"}
        }
        await carrier.save(db)
        await _connect_screening(
            db,
            carrier.id,
            IntegrationProvider.accusource,
            settings={"accusource_client_id": "the-id"},
            secret="the-secret",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        connectors = {c["key"]: c for c in response.json()["connectors"]}
        # Credential state and vendor selection are separate facts. This used
        # to report "not_connected" purely because another vendor was selected
        # for MVR, which read as though the carrier's saved credentials had
        # been discarded.
        assert connectors["accusource"]["status"] == "connected"
        assert connectors["accusource"]["meta"]["selected_for"] == []

    @pytest.mark.asyncio
    async def test_get_hub_status_accusource_configured_and_selected_is_connected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9700003")
        carrier.settings = {"default_providers": {"mvr": "accusource"}}
        await carrier.save(db)
        await _connect_screening(
            db,
            carrier.id,
            IntegrationProvider.accusource,
            settings={"accusource_client_id": "the-id"},
            secret="the-secret",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        connectors = {c["key"]: c for c in response.json()["connectors"]}
        assert connectors["accusource"]["status"] == "connected"
        assert connectors["accusource"]["meta"]["selected_for"] == ["mvr"]


class TestIntegrationsHubEndpointDegradation:
    """One failing sub-check must not fail the whole endpoint."""

    @pytest.mark.asyncio
    async def test_get_hub_status_medstop_check_failure_reports_unknown_only(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        import src.services.integrations_hub_service as hub_service

        # Every screening producer reaches its verdict through this one
        # helper, so blowing it up stands in for any per-connector failure.
        def _boom(*args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(hub_service, "_screening_vendor_status", _boom)
        # Quest answers "not_connected"/"needs_attention" on its own when the
        # platform TPA login is unset, without reaching the helper; set it so
        # the helper is where Quest's verdict comes from, as the others' is.
        monkeypatch.setattr(hub_service, "_quest_platform_configured", lambda: True)

        carrier = await _make_carrier(db, admin_user, usdot="9500001")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        connectors = {c["key"]: c for c in response.json()["connectors"]}

        for key in ("medstop", "accusource", "quest"):
            assert connectors[key]["status"] == "unknown"
        # Every other key is unaffected and still present exactly once.
        assert sorted(connectors.keys()) == sorted(HUB_CONNECTOR_KEYS)
        assert connectors["samsara"]["status"] == "not_connected"
        assert connectors["fmcsa"]["status"] == "auto_connected"
        assert connectors["mvrcheck"]["status"] == "needs_attention"


class TestIntegrationsHubEndpointRouteShadowing:
    """Regression guard: /hub-status must never fall through to
    GET /{integration_id} and 422."""

    @pytest.mark.asyncio
    async def test_get_hub_status_never_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9600001")
        # A real integration row exists too, so /{integration_id} is a live
        # sibling route on the same prefix.
        integration = CarrierIntegration(
            client_id=carrier.id,
            provider=TelematicsProvider.samsara,
            api_token_encrypted="enc-token",
            region=IntegrationRegion.us,
            status=IntegrationStatus.active,
        )
        await integration.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code != 422
        assert response.status_code == 200


class TestIntegrationsHubScreeningBranches:
    """The `_screening_vendor_status` branches the other tests don't reach."""

    @pytest.mark.asyncio
    async def test_row_present_but_incomplete_names_the_missing_field(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9600001")
        await _connect_screening(
            db,
            carrier.id,
            IntegrationProvider.accusource,
            settings={"accusource_client_id": "AS-ID"},
            secret=None,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        connectors = {c["key"]: c for c in response.json()["connectors"]}
        assert connectors["accusource"]["status"] == "needs_attention"
        # The field's human label, not its spec name.
        assert "Client Secret" in connectors["accusource"]["detail"]

    @pytest.mark.asyncio
    async def test_error_status_surfaces_the_stored_message(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="9600002")
        row = await _connect_screening(
            db,
            carrier.id,
            IntegrationProvider.medstop,
            settings={"medstop_username": "a@b.com"},
            secret="pw",
        )
        row.status = IntegrationStatus.error
        row.last_sync_error = "MedStop rejected these credentials."
        await row.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        connectors = {c["key"]: c for c in response.json()["connectors"]}
        assert connectors["medstop"]["status"] == "needs_attention"
        assert connectors["medstop"]["detail"] == "MedStop rejected these credentials."

    @pytest.mark.asyncio
    async def test_a_paused_row_is_not_reported_as_connected(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """``inactive`` is filtered out of the row load, like telematics does."""
        carrier = await _make_carrier(db, admin_user, usdot="9600003")
        row = await _connect_screening(
            db,
            carrier.id,
            IntegrationProvider.accusource,
            settings={"accusource_client_id": "AS-ID"},
            secret="S",
        )
        row.status = IntegrationStatus.inactive
        await row.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        connectors = {c["key"]: c for c in response.json()["connectors"]}
        assert connectors["accusource"]["status"] == "needs_attention"
        assert "paused" in connectors["accusource"]["detail"]

    @pytest.mark.asyncio
    async def test_quest_reports_the_platform_half_before_the_carrier_half(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
        monkeypatch,
    ):
        """When APP_QUEST_ESP__* is unset, the carrier's own setup is not the problem."""
        monkeypatch.setattr(test_settings.quest_esp, "USERNAME", "")
        monkeypatch.setattr(test_settings.quest_esp, "PASSWORD", "")

        carrier = await _make_carrier(db, admin_user, usdot="9600004")
        carrier.settings = {"default_providers": {"drug_test": "quest"}}
        await carrier.save(db)
        # Carrier half incomplete too — the platform message must still win.
        await _connect_screening(
            db,
            carrier.id,
            IntegrationProvider.quest,
            settings={"quest_lab_account": "30092575"},
            secret=None,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/hub-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        connectors = {c["key"]: c for c in response.json()["connectors"]}
        assert connectors["quest"]["status"] == "needs_attention"
        assert "not configured on this platform" in connectors["quest"]["detail"]
