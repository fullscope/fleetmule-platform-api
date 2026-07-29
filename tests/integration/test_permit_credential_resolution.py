"""Tests for binding a vault credential to a permit portal.

A carrier names its vault rows whatever it likes ("NY OSCAR", "permits login"),
so ``portal_name`` cannot decide which portal a login belongs to. The explicit
``permit_type`` binding does — these tests pin that resolution order down, plus
the API paths that set and adopt the binding.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
from fleetmule_core.models.credential import ClientCredential, CredentialStatus
from fleetmule_core.models.permit import PermitType
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.services.permit_credential_service import (
    _name_matches,
    ensure_permit_portal_credentials,
    resolve_permit_credential,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _create_carrier(db: AsyncSession, user: User, usdot: str) -> Client:
    carrier = Client(
        name="Permit Credential Carrier",
        usdot_number=usdot,
        driver_count=2,
        vehicle_count=2,
    )
    await carrier.save(db)
    membership = UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _create_credential(
    db: AsyncSession,
    client_id: int,
    *,
    portal_name: str,
    permit_type: PermitType | None = None,
    username: str = "portal_user",
    password: str = "portal_pass",
    status: CredentialStatus = CredentialStatus.missing,
    is_system: bool = False,
) -> ClientCredential:
    credential = ClientCredential(
        client_id=client_id,
        portal_name=portal_name,
        permit_type=permit_type,
        username=username,
        password=password,
        status=status,
        is_system=is_system,
    )
    await credential.save(db)
    return credential


async def _create_config(
    db: AsyncSession,
    client_id: int,
    permit_type: PermitType,
    credential_id: int | None = None,
) -> CarrierPermitConfig:
    config = CarrierPermitConfig(
        client_id=client_id,
        permit_type=permit_type,
        credential_id=credential_id,
        config_data={},
    )
    await config.save(db)
    return config


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


class TestResolvePermitCredential:
    """resolve_permit_credential() picks the login for a carrier's portal."""

    @pytest.mark.asyncio
    async def test_custom_portal_name_resolves_via_explicit_binding(
        self, db: AsyncSession, admin_user: User
    ):
        """The bug this exists for: a hand-named row still reaches the portal."""
        carrier = await _create_carrier(db, admin_user, "9300001")
        credential = await _create_credential(
            db,
            carrier.id,
            portal_name="Our permits login",
            permit_type=PermitType.new_york,
        )

        resolved = await resolve_permit_credential(db, carrier.id, PermitType.new_york)

        assert resolved is not None
        assert resolved.id == credential.id

    @pytest.mark.asyncio
    async def test_permit_config_link_wins_over_other_candidates(
        self, db: AsyncSession, admin_user: User
    ):
        """An explicit pick in the portal's config beats every other signal."""
        carrier = await _create_carrier(db, admin_user, "9300002")
        bound = await _create_credential(
            db,
            carrier.id,
            portal_name="oregon_permit_portal",
            permit_type=PermitType.oregon,
        )
        linked = await _create_credential(
            db, carrier.id, portal_name="Ops team Oregon login", username="chosen"
        )
        await _create_config(db, carrier.id, PermitType.oregon, linked.id)

        resolved = await resolve_permit_credential(db, carrier.id, PermitType.oregon)

        assert resolved is not None
        assert resolved.id == linked.id
        assert resolved.id != bound.id

    @pytest.mark.asyncio
    async def test_legacy_seeded_portal_name_still_resolves(
        self, db: AsyncSession, admin_user: User
    ):
        """Rows created before the binding existed keep working unchanged."""
        carrier = await _create_carrier(db, admin_user, "9300003")
        credential = await _create_credential(
            db, carrier.id, portal_name="kentucky_permit_portal"
        )

        resolved = await resolve_permit_credential(db, carrier.id, PermitType.kentucky)

        assert resolved is not None
        assert resolved.id == credential.id

    @pytest.mark.asyncio
    async def test_blank_seeded_placeholder_is_never_returned(
        self, db: AsyncSession, admin_user: User
    ):
        """A seeded shell has no login — resolving it would fail at the portal."""
        carrier = await _create_carrier(db, admin_user, "9300004")
        await _create_credential(
            db,
            carrier.id,
            portal_name="new_mexico_permit_portal",
            permit_type=PermitType.new_mexico,
            username="",
            password="",
            is_system=True,
        )

        resolved = await resolve_permit_credential(
            db, carrier.id, PermitType.new_mexico
        )

        assert resolved is None

    @pytest.mark.asyncio
    async def test_filled_in_login_beats_blank_seeded_row(
        self, db: AsyncSession, admin_user: User
    ):
        """The seeded shell must not shadow the carrier's real login."""
        carrier = await _create_carrier(db, admin_user, "9300005")
        await _create_credential(
            db,
            carrier.id,
            portal_name="new_mexico_permit_portal",
            permit_type=PermitType.new_mexico,
            username="",
            password="",
            is_system=True,
        )
        real = await _create_credential(
            db,
            carrier.id,
            portal_name="NM account (Jane)",
            permit_type=PermitType.new_mexico,
            username="jane",
        )

        resolved = await resolve_permit_credential(
            db, carrier.id, PermitType.new_mexico
        )

        assert resolved is not None
        assert resolved.id == real.id

    @pytest.mark.asyncio
    async def test_verified_binding_preferred_over_unverified(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _create_carrier(db, admin_user, "9300006")
        await _create_credential(
            db,
            carrier.id,
            portal_name="CA login (old)",
            permit_type=PermitType.california_ctc,
            username="old",
        )
        verified = await _create_credential(
            db,
            carrier.id,
            portal_name="CA login (current)",
            permit_type=PermitType.california_ctc,
            username="current",
            status=CredentialStatus.verified,
        )

        resolved = await resolve_permit_credential(
            db, carrier.id, PermitType.california_ctc
        )

        assert resolved is not None
        assert resolved.id == verified.id

    @pytest.mark.asyncio
    async def test_unrelated_credential_is_not_used(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _create_carrier(db, admin_user, "9300007")
        await _create_credential(db, carrier.id, portal_name="FMCSA Portal")

        resolved = await resolve_permit_credential(db, carrier.id, PermitType.oregon)

        assert resolved is None

    @pytest.mark.asyncio
    async def test_another_carriers_credential_is_not_used(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _create_carrier(db, admin_user, "9300008")
        other = await _create_carrier(db, admin_user, "9300009")
        await _create_credential(
            db,
            other.id,
            portal_name="Oregon login",
            permit_type=PermitType.oregon,
        )

        resolved = await resolve_permit_credential(db, carrier.id, PermitType.oregon)

        assert resolved is None


class TestPortalNameKeywordFallback:
    """Keyword matching only rescues legacy rows — it must not guess wildly."""

    def test_matches_whole_tokens_only(self):
        assert _name_matches("KY permits", PermitType.kentucky) is True
        assert _name_matches("Kyle's login", PermitType.kentucky) is False

    def test_ambiguous_name_matches_nothing(self):
        assert _name_matches("NY and NM logins", PermitType.new_york) is False
        assert _name_matches("NY and NM logins", PermitType.new_mexico) is False

    def test_blank_name_matches_nothing(self):
        assert _name_matches("", PermitType.oregon) is False
        assert _name_matches(None, PermitType.oregon) is False


class TestSeededPermitCredentials:
    """ensure_permit_portal_credentials() binds the rows it seeds."""

    @pytest.mark.asyncio
    async def test_seeded_rows_carry_their_permit_type(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _create_carrier(db, admin_user, "9300010")

        created = await ensure_permit_portal_credentials(db, carrier.id)

        assert created
        by_name = {c.portal_name: c for c in created}
        assert by_name["oregon_permit_portal"].permit_type == PermitType.oregon
        assert by_name["new_york_permit_portal"].permit_type == PermitType.new_york

    @pytest.mark.asyncio
    async def test_backfills_binding_on_existing_seeded_row(
        self, db: AsyncSession, admin_user: User
    ):
        carrier = await _create_carrier(db, admin_user, "9300011")
        legacy = await _create_credential(
            db,
            carrier.id,
            portal_name="kentucky_permit_portal",
            username="",
            password="",
            is_system=True,
        )
        assert legacy.permit_type is None

        await ensure_permit_portal_credentials(db, carrier.id)

        refreshed = await db.get(ClientCredential, legacy.id)
        assert refreshed.permit_type == PermitType.kentucky


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------


class TestCredentialPermitBindingEndpoint:
    """The binding round-trips through the credentials API and adopts configs."""

    @pytest.mark.asyncio
    async def test_create_with_permit_type_links_unlinked_config(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _create_carrier(db, admin_user, "9300012")
        config = await _create_config(db, carrier.id, PermitType.new_york)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "portal_name": "NY OSCAR (Molly)",
                "permit_type": "new_york",
                "username": "1234567",
                "secondary_identifier": "987654321",
                "password": "P@ssw0rd!",
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["permit_type"] == "new_york"

        await db.refresh(config)
        assert config.credential_id == data["id"]

    @pytest.mark.asyncio
    async def test_create_does_not_steal_an_already_linked_config(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _create_carrier(db, admin_user, "9300013")
        existing = await _create_credential(
            db,
            carrier.id,
            portal_name="Oregon (primary)",
            permit_type=PermitType.oregon,
        )
        config = await _create_config(
            db, carrier.id, PermitType.oregon, credential_id=existing.id
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "portal_name": "Oregon (backup)",
                "permit_type": "oregon",
                "username": "backup",
                "password": "P@ssw0rd!",
            },
        )

        assert response.status_code == 201
        await db.refresh(config)
        assert config.credential_id == existing.id

    @pytest.mark.asyncio
    async def test_patch_binding_links_unlinked_config(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _create_carrier(db, admin_user, "9300014")
        credential = await _create_credential(
            db, carrier.id, portal_name="State permits login"
        )
        config = await _create_config(db, carrier.id, PermitType.new_mexico)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"permit_type": "new_mexico"},
        )

        assert response.status_code == 200
        assert response.json()["permit_type"] == "new_mexico"

        await db.refresh(config)
        assert config.credential_id == credential.id

    @pytest.mark.asyncio
    async def test_list_exposes_permit_type(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _create_carrier(db, admin_user, "9300015")
        await _create_credential(
            db,
            carrier.id,
            portal_name="Whatever we call it",
            permit_type=PermitType.kentucky,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()["items"]
        assert [item["permit_type"] for item in items] == ["kentucky"]
