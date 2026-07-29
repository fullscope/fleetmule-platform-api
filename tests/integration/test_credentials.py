"""
Integration tests for ClientCredential CRUD endpoints.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.credential import ClientCredential, CredentialStatus
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _create_client_with_membership(
    db: AsyncSession, user: User, usdot: str = "9111111"
) -> Client:
    """Create a carrier client and give *user* a membership."""
    carrier = Client(
        name="Test Carrier Co",
        usdot_number=usdot,
        driver_count=5,
        vehicle_count=3,
    )
    await carrier.save(db)
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _create_credential(
    db: AsyncSession,
    client_id: int,
    submitted_by: int | None = None,
    *,
    portal_name: str = "FMCSA Portal",
    portal_url: str | None = "https://portal.fmcsa.dot.gov",
    username: str = "carrier_user",
    password: str = "s3cr3tP@ss",
    totp_secret: str | None = None,
    mfa_backup_codes: str | None = None,
    notes: str | None = None,
    status: CredentialStatus = CredentialStatus.missing,
) -> ClientCredential:
    """Persist and return a ClientCredential fixture."""
    credential = ClientCredential(
        client_id=client_id,
        submitted_by=submitted_by,
        portal_name=portal_name,
        portal_url=portal_url,
        username=username,
        password=password,
        totp_secret=totp_secret,
        mfa_backup_codes=mfa_backup_codes,
        notes=notes,
        status=status,
    )
    await credential.save(db)
    return credential


# ===========================================================================
# LIST  GET /api/v1/carriers/{client_id}/credentials/
# ===========================================================================


class TestListCredentials:
    """GET /api/v1/carriers/{client_id}/credentials/"""

    @pytest.mark.asyncio
    async def test_list_credentials_empty_returns_empty_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Empty client returns an empty list."""
        carrier = await _create_client_with_membership(db, admin_user, "9100001")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json()["items"] == []

    @pytest.mark.asyncio
    async def test_list_credentials_returns_all_for_client(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """All credentials for the scoped client are returned."""
        carrier = await _create_client_with_membership(db, admin_user, "9100002")
        await _create_credential(db, carrier.id, portal_name="FMCSA Portal")
        await _create_credential(db, carrier.id, portal_name="Clearinghouse")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 2
        names = {c["portal_name"] for c in data["items"]}
        assert names == {"FMCSA Portal", "Clearinghouse"}

    @pytest.mark.asyncio
    async def test_list_credentials_excludes_sensitive_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """List response must NOT include password or mfa_backup_codes."""
        carrier = await _create_client_with_membership(db, admin_user, "9100003")
        await _create_credential(
            db,
            carrier.id,
            password="super_secret",
            mfa_backup_codes="abc123",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 1
        item = data["items"][0]
        assert "password" not in item
        assert "mfa_backup_codes" not in item

    @pytest.mark.asyncio
    async def test_list_credentials_filtered_by_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Optional status query param filters results."""
        carrier = await _create_client_with_membership(db, admin_user, "9100004")
        await _create_credential(
            db, carrier.id, portal_name="Portal A", status=CredentialStatus.missing
        )
        await _create_credential(
            db, carrier.id, portal_name="Portal B", status=CredentialStatus.verified
        )
        await _create_credential(
            db, carrier.id, portal_name="Portal C", status=CredentialStatus.verified
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/?status=verified",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 2
        assert all(c["status"] == "verified" for c in data["items"])

    @pytest.mark.asyncio
    async def test_list_credentials_tenant_isolation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Credentials from another client are not visible."""
        carrier_a = await _create_client_with_membership(db, admin_user, "9100005")
        carrier_b = Client(
            name="Other Carrier",
            usdot_number="9100006",
            driver_count=1,
            vehicle_count=1,
        )
        await carrier_b.save(db)
        await _create_credential(db, carrier_b.id, portal_name="Other Portal")

        response = await client.get(
            f"/api/v1/carriers/{carrier_a.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json()["items"] == []

    @pytest.mark.asyncio
    async def test_list_credentials_requires_authentication(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated request is rejected."""
        carrier = await _create_client_with_membership(db, admin_user, "9100007")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/",
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_list_credentials_forbidden_without_client_membership(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_token: str,
    ):
        """User without client membership cannot list credentials."""
        carrier = Client(
            name="Carrier No Access",
            usdot_number="9100008",
            driver_count=1,
            vehicle_count=1,
        )
        await carrier.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403


# ===========================================================================
# CREATE  POST /api/v1/carriers/{client_id}/credentials/
# ===========================================================================


class TestCreateCredential:
    """POST /api/v1/carriers/{client_id}/credentials/"""

    @pytest.mark.asyncio
    async def test_create_credential_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can create a credential and receives 201 with full detail payload."""
        carrier = await _create_client_with_membership(db, admin_user, "9200001")

        payload = {
            "portal_name": "FMCSA Portal",
            "portal_url": "https://portal.fmcsa.dot.gov",
            "username": "fleet_admin",
            "password": "P@ssw0rd!",
            "mfa_backup_codes": "code1 code2 code3",
            "notes": "Primary compliance portal",
            "status": "missing",
        }
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=payload,
        )
        assert response.status_code == 201
        data = response.json()
        assert data["portal_name"] == "FMCSA Portal"
        assert data["portal_url"] == "https://portal.fmcsa.dot.gov"
        assert data["username"] == "fleet_admin"
        assert data["password"] == "P@ssw0rd!"
        assert data["mfa_backup_codes"] == "code1 code2 code3"
        assert data["notes"] == "Primary compliance portal"
        assert data["status"] == "missing"
        assert data["client_id"] == carrier.id
        assert data["id"] is not None

    @pytest.mark.asyncio
    async def test_create_credential_sets_submitted_by_from_current_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """submitted_by is always set from current_user.id, not the request body."""
        carrier = await _create_client_with_membership(db, admin_user, "9200002")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "portal_name": "Clearinghouse",
                "username": "dot_user",
                "password": "secret123",
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["submitted_by"] == admin_user.id

    @pytest.mark.asyncio
    async def test_create_credential_submitted_status_sets_submitted_at(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creating with status=submitted auto-sets submitted_at."""
        carrier = await _create_client_with_membership(db, admin_user, "9200003")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "portal_name": "ELD Portal",
                "username": "eld_user",
                "password": "eld_pass",
                "status": "submitted",
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["status"] == "submitted"
        assert data["submitted_at"] is not None

    @pytest.mark.asyncio
    async def test_create_credential_missing_status_defaults_to_missing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Omitting status defaults to 'missing'."""
        carrier = await _create_client_with_membership(db, admin_user, "9200004")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "portal_name": "Drug Testing Portal",
                "username": "dt_user",
                "password": "dt_pass",
            },
        )
        assert response.status_code == 201
        assert response.json()["status"] == "missing"

    @pytest.mark.asyncio
    async def test_create_credential_missing_required_fields_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Missing required fields (portal_name, username, password) yield 422."""
        carrier = await _create_client_with_membership(db, admin_user, "9200005")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"portal_name": "Only Portal Name"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_credential_requires_authentication(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated request is rejected with 401."""
        carrier = await _create_client_with_membership(db, admin_user, "9200006")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            json={
                "portal_name": "Portal",
                "username": "user",
                "password": "pass",
            },
        )
        assert response.status_code == 401


# ===========================================================================
# GET SINGLE  GET /api/v1/carriers/{client_id}/credentials/{credential_id}
# ===========================================================================


class TestGetCredential:
    """GET /api/v1/carriers/{client_id}/credentials/{credential_id}"""

    @pytest.mark.asyncio
    async def test_get_credential_success_includes_sensitive_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Detail endpoint returns password and mfa_backup_codes."""
        carrier = await _create_client_with_membership(db, admin_user, "9300001")
        credential = await _create_credential(
            db,
            carrier.id,
            portal_name="FMCSA Portal",
            password="super_secret",
            mfa_backup_codes="backup_code_1 backup_code_2",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == credential.id
        assert data["portal_name"] == "FMCSA Portal"
        assert data["password"] == "super_secret"
        assert data["mfa_backup_codes"] == "backup_code_1 backup_code_2"

    @pytest.mark.asyncio
    async def test_get_credential_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-existent credential_id returns 404."""
        carrier = await _create_client_with_membership(db, admin_user, "9300002")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_credential_wrong_client_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Credential belonging to a different client returns 404."""
        carrier_a = await _create_client_with_membership(db, admin_user, "9300003")
        carrier_b = Client(
            name="Other Carrier",
            usdot_number="9300004",
            driver_count=1,
            vehicle_count=1,
        )
        await carrier_b.save(db)
        credential_b = await _create_credential(db, carrier_b.id)

        response = await client.get(
            f"/api/v1/carriers/{carrier_a.id}/credentials/{credential_b.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_credential_requires_authentication(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated request is rejected with 401."""
        carrier = await _create_client_with_membership(db, admin_user, "9300005")
        credential = await _create_credential(db, carrier.id)
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential.id}",
        )
        assert response.status_code == 401


class TestGetCredentialTotp:
    """GET /api/v1/carriers/{client_id}/credentials/{credential_id}/totp"""

    @pytest.mark.asyncio
    async def test_get_totp_returns_current_code(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A valid Base32 secret yields a 6-digit code and a 30s window."""
        carrier = await _create_client_with_membership(db, admin_user, "9400001")
        credential = await _create_credential(
            db, carrier.id, totp_secret="JBSWY3DPEHPK3PXP"
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential.id}/totp",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["code"].isdigit() and len(data["code"]) == 6
        assert data["period"] == 30
        assert 1 <= data["seconds_remaining"] <= 30

    @pytest.mark.asyncio
    async def test_get_totp_tolerates_spaced_lowercase_secret(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Secrets copied with spaces and lowercase are normalised, not rejected."""
        carrier = await _create_client_with_membership(db, admin_user, "9400002")
        credential = await _create_credential(
            db, carrier.id, totp_secret="jbsw y3dp ehpk 3pxp"
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential.id}/totp",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json()["code"].isdigit()

    @pytest.mark.asyncio
    async def test_get_totp_no_secret_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A credential without a TOTP secret returns 404."""
        carrier = await _create_client_with_membership(db, admin_user, "9400003")
        credential = await _create_credential(db, carrier.id, totp_secret=None)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential.id}/totp",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_totp_invalid_secret_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A stored secret that is not valid Base32 returns 422."""
        carrier = await _create_client_with_membership(db, admin_user, "9400004")
        credential = await _create_credential(
            db, carrier.id, totp_secret="not-base32!!!0189"
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential.id}/totp",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_get_totp_requires_authentication(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated request is rejected with 401."""
        carrier = await _create_client_with_membership(db, admin_user, "9400005")
        credential = await _create_credential(
            db, carrier.id, totp_secret="JBSWY3DPEHPK3PXP"
        )
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential.id}/totp",
        )
        assert response.status_code == 401


# ===========================================================================
# UPDATE  PATCH /api/v1/carriers/{client_id}/credentials/{credential_id}
# ===========================================================================


class TestUpdateCredential:
    """PATCH /api/v1/carriers/{client_id}/credentials/{credential_id}"""

    @pytest.mark.asyncio
    async def test_update_credential_partial_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Partial update changes only the supplied fields."""
        carrier = await _create_client_with_membership(db, admin_user, "9400001")
        credential = await _create_credential(
            db,
            carrier.id,
            portal_name="Old Portal",
            username="old_user",
            password="old_pass",
        )

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"portal_name": "New Portal", "username": "new_user"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["portal_name"] == "New Portal"
        assert data["username"] == "new_user"
        # Untouched fields remain intact
        assert data["password"] == "old_pass"

    @pytest.mark.asyncio
    async def test_update_credential_verified_status_sets_verified_by_and_at(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Setting status to 'verified' auto-sets verified_by and verified_at."""
        carrier = await _create_client_with_membership(db, admin_user, "9400002")
        credential = await _create_credential(
            db, carrier.id, status=CredentialStatus.submitted
        )

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "verified"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "verified"
        assert data["verified_by"] == admin_user.id
        assert data["verified_at"] is not None

    @pytest.mark.asyncio
    async def test_update_credential_password_change_sets_last_rotated_at(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Changing the password sets last_rotated_at to now."""
        carrier = await _create_client_with_membership(db, admin_user, "9400003")
        credential = await _create_credential(db, carrier.id, password="old_password")
        assert credential.last_rotated_at is None

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"password": "new_shiny_password"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["password"] == "new_shiny_password"
        assert data["last_rotated_at"] is not None

    @pytest.mark.asyncio
    async def test_update_credential_ignores_unknown_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Extra fields in the payload are silently ignored (ConfigDict extra=ignore)."""
        carrier = await _create_client_with_membership(db, admin_user, "9400004")
        credential = await _create_credential(db, carrier.id)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"notes": "Updated note", "nonexistent_field": "should be ignored"},
        )
        assert response.status_code == 200
        assert response.json()["notes"] == "Updated note"

    @pytest.mark.asyncio
    async def test_update_credential_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-existent credential_id returns 404."""
        carrier = await _create_client_with_membership(db, admin_user, "9400005")
        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/credentials/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"notes": "Something"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_update_credential_requires_authentication(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated PATCH is rejected with 401."""
        carrier = await _create_client_with_membership(db, admin_user, "9400006")
        credential = await _create_credential(db, carrier.id)
        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential.id}",
            json={"notes": "X"},
        )
        assert response.status_code == 401


# ===========================================================================
# DELETE  DELETE /api/v1/carriers/{client_id}/credentials/{credential_id}
# ===========================================================================


class TestDeleteCredential:
    """DELETE /api/v1/carriers/{client_id}/credentials/{credential_id}"""

    @pytest.mark.asyncio
    async def test_delete_credential_success_returns_204(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Deleting an existing credential returns 204 and removes it."""
        carrier = await _create_client_with_membership(db, admin_user, "9500001")
        credential = await _create_credential(db, carrier.id)
        credential_id = credential.id

        delete_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert delete_resp.status_code == 204

        # Confirm it's gone
        get_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert get_resp.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_credential_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Deleting a non-existent credential returns 404."""
        carrier = await _create_client_with_membership(db, admin_user, "9500002")
        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/credentials/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_credential_requires_authentication(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated DELETE is rejected with 401."""
        carrier = await _create_client_with_membership(db, admin_user, "9500003")
        credential = await _create_credential(db, carrier.id)
        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential.id}",
        )
        assert response.status_code == 401


# ===========================================================================
# STATUS ENUM  — verify all status values are accepted
# ===========================================================================


class TestCredentialStatusEnum:
    """Verify all CredentialStatus values work end-to-end."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status_value",
        ["missing", "submitted", "verified", "rejected"],
    )
    async def test_create_credential_with_each_status(
        self,
        status_value: str,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Each valid status can be stored and returned."""
        usdot = f"960000{status_value[:1]}"
        carrier = await _create_client_with_membership(db, admin_user, usdot)
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "portal_name": f"Portal {status_value}",
                "username": "test_user",
                "password": "test_pass",
                "status": status_value,
            },
        )
        assert response.status_code == 201
        assert response.json()["status"] == status_value


# ===========================================================================
# secondary_identifier — dedicated NY OSCAR Tax ID column
# ===========================================================================


class TestCredentialSecondaryIdentifier:
    """secondary_identifier flows through create / read / update."""

    @pytest.mark.asyncio
    async def test_create_credential_with_secondary_identifier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """secondary_identifier is accepted on create and echoed back."""
        carrier = await _create_client_with_membership(db, admin_user, "9700010")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "portal_name": "NY OSCAR",
                "username": "1234567",
                "password": "hutpass",
                "secondary_identifier": "12-3456789",
            },
        )
        assert response.status_code == 201
        assert response.json()["secondary_identifier"] == "12-3456789"

    @pytest.mark.asyncio
    async def test_create_credential_secondary_identifier_optional(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Omitting secondary_identifier defaults it to null (non-NY portals)."""
        carrier = await _create_client_with_membership(db, admin_user, "9700011")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "portal_name": "Kentucky KYU",
                "username": "kyuser",
                "password": "kypass",
            },
        )
        assert response.status_code == 201
        assert response.json()["secondary_identifier"] is None

    @pytest.mark.asyncio
    async def test_get_credential_returns_secondary_identifier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The detail read includes secondary_identifier."""
        carrier = await _create_client_with_membership(db, admin_user, "9700012")
        credential = await _create_credential(db, carrier.id, admin_user.id)
        credential.secondary_identifier = "98-7654321"
        await credential.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json()["secondary_identifier"] == "98-7654321"

    @pytest.mark.asyncio
    async def test_update_credential_secondary_identifier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH can set/replace secondary_identifier."""
        carrier = await _create_client_with_membership(db, admin_user, "9700013")
        credential = await _create_credential(db, carrier.id, admin_user.id)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"secondary_identifier": "55-5555555"},
        )
        assert response.status_code == 200
        assert response.json()["secondary_identifier"] == "55-5555555"


# ===========================================================================
# GENERIC-BRANCH REGRESSION GUARD
#
# Frozen contract for the pre-service-schemas credential flow. Every carrier
# credential that exists today is a "generic" row: no ``service_id``, no
# ``extra_fields``. The per-service schema work must leave this flow byte-for-
# byte unchanged, so these tests pin the exact wire contract rather than
# spot-checking individual fields.
#
# The key-set assertions below are deliberately EXACT, not subset checks.
# When a later phase adds ``service_id`` / ``extra_fields`` to the response
# DTOs, these tests are SUPPOSED to fail. That failure is the review gate:
# update the frozen sets in the same commit that adds the fields, and confirm
# by eye that nothing was removed or retyped. Do not relax them to subset
# checks -- silent drift in this contract is the exact failure mode they exist
# to catch.
# ===========================================================================

# Exact top-level keys of ClientCredentialRead (list rows).
_LEGACY_LIST_KEYS = {
    "id",
    "client_id",
    "portal_name",
    "portal_url",
    "username",
    "secondary_identifier",
    "notes",
    # Added by per-service schemas (phase 2). Reviewed: purely additive, always
    # None for the generic rows these tests cover. Nothing was removed or
    # retyped -- every key below predates the change.
    "service_id",
    "status",
    "is_system",
    "submitted_by",
    "submitted_at",
    "verified_by",
    "verified_at",
    "last_rotated_at",
    "created_at",
    "updated_at",
}

# Exact top-level keys of ClientCredentialDetailRead (create / get / patch).
# Detail adds the sensitive fields; note totp_secret is NOT present -- only the
# has_totp_secret boolean. Dynamic secret fields must not be looser than this.
_LEGACY_DETAIL_KEYS = _LEGACY_LIST_KEYS | {
    "password",
    "has_totp_secret",
    "mfa_backup_codes",
    # Added by per-service schemas (phase 2). Reviewed: additive; both are empty
    # for generic rows. extra_field_secrets_set names which secret keys hold a
    # value without exposing the values, mirroring has_totp_secret -- so the
    # secret-readback posture is no looser than before.
    "extra_fields",
    "extra_field_secrets_set",
}


class TestGenericCredentialRegression:
    """The generic (no service_id) create/edit/save round trip is unchanged."""

    @pytest.mark.asyncio
    async def test_generic_create_returns_exact_legacy_detail_contract(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A legacy create payload yields exactly the legacy detail response."""
        carrier = await _create_client_with_membership(db, admin_user, "9900001")

        payload = {
            "portal_name": "Ohio IRP",
            "portal_url": "https://irp.ohio.gov",
            "username": "ohio_user",
            "secondary_identifier": "31-0000000",
            "password": "0h10P@ss",
            "totp_secret": "JBSWY3DPEHPK3PXP",
            "mfa_backup_codes": "aaa bbb ccc",
            "notes": "IRP renewal portal",
            "status": "submitted",
        }
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=payload,
        )

        assert response.status_code == 201
        data = response.json()

        assert set(data.keys()) == _LEGACY_DETAIL_KEYS

        # Every value the caller sent comes back verbatim.
        assert data["portal_name"] == "Ohio IRP"
        assert data["portal_url"] == "https://irp.ohio.gov"
        assert data["username"] == "ohio_user"
        assert data["secondary_identifier"] == "31-0000000"
        assert data["password"] == "0h10P@ss"
        assert data["mfa_backup_codes"] == "aaa bbb ccc"
        assert data["notes"] == "IRP renewal portal"
        assert data["status"] == "submitted"

        # Server-derived values.
        assert data["client_id"] == carrier.id
        assert data["submitted_by"] == admin_user.id
        assert data["submitted_at"] is not None  # status=submitted stamps it
        assert data["has_totp_secret"] is True
        assert data["is_system"] is False
        assert data["verified_by"] is None
        assert data["verified_at"] is None
        assert data["last_rotated_at"] is None

        # The raw TOTP secret is never echoed back.
        assert "totp_secret" not in data

    @pytest.mark.asyncio
    async def test_generic_edit_round_trip_preserves_every_field(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Read a row, PATCH it back unchanged, and get an identical body.

        This is the "open the dialog, hit Save without editing" path -- the
        single most common way an existing row is touched. Nothing about it may
        change, including which fields are echoed and what they contain.
        """
        carrier = await _create_client_with_membership(db, admin_user, "9900002")
        credential = await _create_credential(
            db,
            carrier.id,
            admin_user.id,
            portal_name="NM TAP",
            portal_url="https://tap.state.nm.us",
            username="nm_logon",
            password="nmP@ss1",
            mfa_backup_codes="111 222",
            notes="Weight distance tax",
            status=CredentialStatus.verified,
        )

        headers = {"Authorization": f"Bearer {admin_token}"}
        url = f"/api/v1/carriers/{carrier.id}/credentials/{credential.id}"

        before = await client.get(url, headers=headers)
        assert before.status_code == 200
        before_body = before.json()
        assert set(before_body.keys()) == _LEGACY_DETAIL_KEYS

        # Echo the dialog's own fields straight back, unmodified.
        resave = await client.patch(
            url,
            headers=headers,
            json={
                "portal_name": before_body["portal_name"],
                "portal_url": before_body["portal_url"],
                "username": before_body["username"],
                "secondary_identifier": before_body["secondary_identifier"],
                "password": before_body["password"],
                "mfa_backup_codes": before_body["mfa_backup_codes"],
                "notes": before_body["notes"],
                "status": before_body["status"],
            },
        )
        assert resave.status_code == 200
        after_body = resave.json()

        assert set(after_body.keys()) == _LEGACY_DETAIL_KEYS

        # A no-op save must not rotate, re-verify, or otherwise mutate anything.
        assert after_body == before_body

    @pytest.mark.asyncio
    async def test_generic_list_row_returns_exact_legacy_contract(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """List rows keep their exact shape and still withhold secrets."""
        carrier = await _create_client_with_membership(db, admin_user, "9900003")
        await _create_credential(
            db,
            carrier.id,
            admin_user.id,
            portal_name="Quest ESP",
            username="cli_FleetmuleUAT",
            password="soap-secret",
            mfa_backup_codes="zzz",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        items = response.json()["items"]
        assert len(items) == 1

        row = items[0]
        assert set(row.keys()) == _LEGACY_LIST_KEYS
        assert row["portal_name"] == "Quest ESP"
        assert row["username"] == "cli_FleetmuleUAT"

        # Secrets are excluded from list responses.
        assert "password" not in row
        assert "mfa_backup_codes" not in row
        assert "totp_secret" not in row

    @pytest.mark.asyncio
    async def test_generic_row_persists_with_no_service_attribution(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A row created through the legacy payload carries no service mapping.

        Once the schema columns land this asserts the real invariant: a legacy
        create leaves service_id NULL and extra_fields empty, so the row keeps
        opening on the generic branch. Until then it documents the intent and
        passes trivially.
        """
        carrier = await _create_client_with_membership(db, admin_user, "9900004")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "portal_name": "Generic Portal",
                "username": "generic_user",
                "password": "generic_pass",
            },
        )
        assert response.status_code == 201
        credential_id = response.json()["id"]

        stored = await ClientCredential.find(db, credential_id)
        assert stored is not None
        assert getattr(stored, "service_id", None) is None
        assert stored.extra_fields_encrypted is None
        assert stored.extra_fields_decrypted == {}


# ===========================================================================
# PER-SERVICE SCHEMAS  (service_id + extra_fields)
# ===========================================================================


class TestServiceSchemaCredentials:
    """Creating and updating credentials against a registry service."""

    @pytest.mark.asyncio
    async def test_column_mapped_fields_write_to_their_columns(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """FMCSA's USDOT number and PIN land on username/password, not the blob."""
        carrier = await _create_client_with_membership(db, admin_user, "9800001")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "portal_name": "FMCSA Portal",
                "service_id": "fmcsa",
                "username": "1234567",
                "password": "PIN1234",
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["service_id"] == "fmcsa"
        assert data["username"] == "1234567"
        assert data["extra_fields"] == {}

        stored = await ClientCredential.find(db, data["id"])
        assert stored.username == "1234567"
        assert stored.password == "PIN1234"
        # Nothing column-mapped may leak into the blob.
        assert stored.extra_fields_encrypted is None

    @pytest.mark.asyncio
    async def test_unmapped_fields_are_stored_encrypted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _create_client_with_membership(db, admin_user, "9800002")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "portal_name": "quest_esp",
                "service_id": "quest",
                "username": "cli_FleetmuleUAT",
                "password": "soap-secret",
                "extra_fields": {
                    "lab_account": "99999999",
                    "unit_codes": "12345A",
                },
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["extra_fields"] == {
            "lab_account": "99999999",
            "unit_codes": "12345A",
        }

        stored = await ClientCredential.find(db, data["id"])
        assert stored.extra_fields_decrypted == {
            "lab_account": "99999999",
            "unit_codes": "12345A",
        }
        # Persisted as ciphertext, not readable JSON.
        assert stored.extra_fields_encrypted is not None
        assert "99999999" not in stored.extra_fields_encrypted
        assert "lab_account" not in stored.extra_fields_encrypted

    @pytest.mark.asyncio
    async def test_unknown_extra_field_key_is_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unknown keys are an error, never silent passthrough."""
        carrier = await _create_client_with_membership(db, admin_user, "9800003")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "portal_name": "quest_esp",
                "service_id": "quest",
                "username": "u",
                "password": "p",
                "extra_fields": {"lab_account": "99999999", "not_a_field": "x"},
            },
        )
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert "not_a_field" in detail
        # The rejected VALUE must never appear in the error.
        assert "99999999" not in detail

    @pytest.mark.asyncio
    async def test_extra_fields_rejected_without_a_service(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A generic row has no schema, so it has nowhere to put extras."""
        carrier = await _create_client_with_membership(db, admin_user, "9800004")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "portal_name": "Generic",
                "username": "u",
                "password": "p",
                "extra_fields": {"lab_account": "99999999"},
            },
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_update_replaces_extra_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _create_client_with_membership(db, admin_user, "9800005")
        created = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "portal_name": "quest_esp",
                "service_id": "quest",
                "username": "u",
                "password": "p",
                "extra_fields": {"lab_account": "OLD", "unit_codes": "12345A"},
            },
        )
        credential_id = created.json()["id"]

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"extra_fields": {"lab_account": "NEW"}},
        )
        assert response.status_code == 200
        # Replace, not merge -- the form always submits the full set.
        assert response.json()["extra_fields"] == {"lab_account": "NEW"}

    @pytest.mark.asyncio
    async def test_update_rejects_unknown_key_against_effective_service(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Keys are validated against the service the row will have after update."""
        carrier = await _create_client_with_membership(db, admin_user, "9800006")
        created = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "portal_name": "quest_esp",
                "service_id": "quest",
                "username": "u",
                "password": "p",
                "extra_fields": {"lab_account": "99999999"},
            },
        )
        credential_id = created.json()["id"]

        # Switching to fmcsa, whose fields are all column-mapped, invalidates
        # quest's lab_account.
        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "service_id": "fmcsa",
                "extra_fields": {"lab_account": "99999999"},
            },
        )
        assert response.status_code == 422
        assert "lab_account" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_extra_fields_change_resets_permit_verification(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Per-service values are login inputs, so changing one un-verifies."""
        from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig

        carrier = await _create_client_with_membership(db, admin_user, "9800007")
        created = await client.post(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "portal_name": "quest_esp",
                "service_id": "quest",
                "username": "u",
                "password": "p",
                "extra_fields": {"lab_account": "99999999"},
            },
        )
        credential_id = created.json()["id"]

        config = CarrierPermitConfig(
            client_id=carrier.id,
            permit_type="new_mexico",
            credential_id=credential_id,
            credential_verified=True,
        )
        await config.save(db)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/credentials/{credential_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"extra_fields": {"lab_account": "CHANGED"}},
        )
        assert response.status_code == 200

        await db.refresh(config)
        assert config.credential_verified is False
