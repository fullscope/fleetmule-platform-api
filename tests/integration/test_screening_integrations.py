"""Screening-provider credential endpoints.

Routes: /api/v1/carriers/{client_id}/integrations/screening/...
"""

import pytest
from fleetmule_core.db.encryption import get_encryption_service
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationProvider,
    IntegrationStatus,
)
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlmodel import select

from tests.conftest import give_carrier_access


async def _make_carrier(db, user: User, *, usdot: str) -> Client:
    carrier = Client(
        name="Screening Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    await give_carrier_access(db, user, carrier)
    return carrier


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _base(carrier_id: int) -> str:
    return f"/api/v1/carriers/{carrier_id}/integrations/screening"


class TestSpecs:
    @pytest.mark.asyncio
    async def test_returns_a_spec_per_screening_vendor(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="8100001")

        response = await client.get(
            f"{_base(carrier.id)}/specs", headers=_auth(admin_token)
        )

        assert response.status_code == 200
        specs = {s["provider"]: s for s in response.json()}
        assert set(specs) == {"accusource", "quest", "medstop"}

        accusource = {f["name"]: f for f in specs["accusource"]["fields"]}
        assert accusource["client_secret"]["secret"] is True
        assert accusource["client_id"]["secret"] is False
        assert specs["quest"]["fields"][1]["multi"] is True

    @pytest.mark.asyncio
    async def test_specs_carry_no_values(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        """A spec describes the form, never a carrier's stored data."""
        carrier = await _make_carrier(db, admin_user, usdot="8100002")
        await client.put(
            f"{_base(carrier.id)}/medstop",
            headers=_auth(admin_token),
            json={"values": {"username": "a@b.com", "password": "hunter2"}},
        )

        response = await client.get(
            f"{_base(carrier.id)}/specs", headers=_auth(admin_token)
        )
        assert "hunter2" not in response.text
        assert "a@b.com" not in response.text


class TestUpsert:
    @pytest.mark.asyncio
    async def test_connects_accusource_and_encrypts_the_secret(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="8200001")

        response = await client.put(
            f"{_base(carrier.id)}/accusource",
            headers=_auth(admin_token),
            json={"values": {"client_id": "AS-ID", "client_secret": "AS-SECRET"}},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["connected"] is True
        assert body["configured"] is True
        assert body["has_secret"] is True
        assert body["config"] == {"client_id": "AS-ID"}

        row = (
            await db.exec(
                select(CarrierIntegration).where(
                    CarrierIntegration.client_id == carrier.id,
                    CarrierIntegration.provider == IntegrationProvider.accusource,
                )
            )
        ).first()
        assert row is not None
        assert "AS-SECRET" not in (row.api_token_encrypted or "")
        assert get_encryption_service().decrypt(row.api_token_encrypted) == "AS-SECRET"

    @pytest.mark.asyncio
    async def test_response_never_carries_the_secret(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        """The vault's detail route returned ``password`` in plaintext.

        Nothing here has a read path for a secret, so the value cannot appear
        in any response body.
        """
        carrier = await _make_carrier(db, admin_user, usdot="8200002")
        await client.put(
            f"{_base(carrier.id)}/medstop",
            headers=_auth(admin_token),
            json={"values": {"username": "a@b.com", "password": "SUPERSECRET"}},
        )

        for response in (
            await client.put(
                f"{_base(carrier.id)}/medstop",
                headers=_auth(admin_token),
                json={"values": {"username": "a@b.com"}},
            ),
            await client.get(
                f"{_base(carrier.id)}/medstop", headers=_auth(admin_token)
            ),
            await client.get(f"{_base(carrier.id)}/", headers=_auth(admin_token)),
        ):
            assert response.status_code == 200
            assert "SUPERSECRET" not in response.text

    @pytest.mark.asyncio
    async def test_quest_stores_unit_codes_as_an_array_and_needs_no_secret(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="8200003")

        response = await client.put(
            f"{_base(carrier.id)}/quest",
            headers=_auth(admin_token),
            json={
                "values": {
                    "lab_account": "30092575",
                    "unit_codes": "65304N, 35105N",
                }
            },
        )

        assert response.status_code == 200
        body = response.json()
        assert body["configured"] is True
        assert body["has_secret"] is False
        assert body["config"]["unit_codes"] == ["65304N", "35105N"]

    @pytest.mark.asyncio
    async def test_reconfiguring_is_the_same_call(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        """One row per vendor, so connect and reconfigure are one operation."""
        carrier = await _make_carrier(db, admin_user, usdot="8200004")
        url = f"{_base(carrier.id)}/accusource"

        first = await client.put(
            url,
            headers=_auth(admin_token),
            json={"values": {"client_id": "one", "client_secret": "s1"}},
        )
        second = await client.put(
            url,
            headers=_auth(admin_token),
            json={"values": {"client_id": "two", "client_secret": "s2"}},
        )

        assert first.status_code == second.status_code == 200
        assert second.json()["config"]["client_id"] == "two"

        rows = (
            await db.exec(
                select(CarrierIntegration).where(
                    CarrierIntegration.client_id == carrier.id,
                    CarrierIntegration.provider == IntegrationProvider.accusource,
                )
            )
        ).all()
        assert len(rows) == 1

    @pytest.mark.asyncio
    async def test_partial_update_keeps_the_stored_secret(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        """The edit form cannot re-send a secret it is never given."""
        carrier = await _make_carrier(db, admin_user, usdot="8200005")
        url = f"{_base(carrier.id)}/accusource"
        await client.put(
            url,
            headers=_auth(admin_token),
            json={"values": {"client_id": "one", "client_secret": "keep-me"}},
        )

        response = await client.put(
            url, headers=_auth(admin_token), json={"values": {"client_id": "two"}}
        )

        assert response.status_code == 200
        assert response.json()["has_secret"] is True
        row = (
            await db.exec(
                select(CarrierIntegration).where(
                    CarrierIntegration.client_id == carrier.id,
                    CarrierIntegration.provider == IntegrationProvider.accusource,
                )
            )
        ).first()
        assert get_encryption_service().decrypt(row.api_token_encrypted) == "keep-me"

    @pytest.mark.asyncio
    async def test_partial_save_reports_what_is_missing(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="8200006")

        response = await client.put(
            f"{_base(carrier.id)}/quest",
            headers=_auth(admin_token),
            json={"values": {"lab_account": "30092575"}},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["configured"] is False
        assert body["missing_fields"] == ["unit_codes"]

    @pytest.mark.asyncio
    async def test_unknown_field_is_rejected_not_silently_dropped(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="8200007")

        response = await client.put(
            f"{_base(carrier.id)}/accusource",
            headers=_auth(admin_token),
            json={"values": {"client_id": "x", "clietn_secret": "typo"}},
        )

        assert response.status_code == 422
        assert "clietn_secret" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_a_telematics_provider_is_not_a_screening_route(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="8200008")

        response = await client.put(
            f"{_base(carrier.id)}/quickmanage",
            headers=_auth(admin_token),
            json={"values": {"client_id": "x"}},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_successful_save_clears_a_previous_error(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="8200009")
        row = CarrierIntegration(
            client_id=carrier.id,
            provider=IntegrationProvider.medstop,
            api_token_encrypted=get_encryption_service().encrypt("old"),
            settings={"medstop_username": "a@b.com"},
            status=IntegrationStatus.error,
            last_sync_error="Invalid credentials",
        )
        await row.save(db)

        response = await client.put(
            f"{_base(carrier.id)}/medstop",
            headers=_auth(admin_token),
            json={"values": {"password": "new"}},
        )

        assert response.status_code == 200
        assert response.json()["last_error"] is None


class TestRead:
    @pytest.mark.asyncio
    async def test_unconnected_vendor_is_200_not_404(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        """The form needs "not connected" as an answer in order to render."""
        carrier = await _make_carrier(db, admin_user, usdot="8300001")

        response = await client.get(
            f"{_base(carrier.id)}/accusource", headers=_auth(admin_token)
        )

        assert response.status_code == 200
        body = response.json()
        assert body["connected"] is False
        assert body["configured"] is False
        assert sorted(body["missing_fields"]) == ["client_id", "client_secret"]

    @pytest.mark.asyncio
    async def test_list_returns_every_vendor(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="8300002")

        response = await client.get(f"{_base(carrier.id)}/", headers=_auth(admin_token))

        assert response.status_code == 200
        assert {r["provider"] for r in response.json()} == {
            "accusource",
            "quest",
            "medstop",
        }


class TestTenantIsolation:
    @pytest.mark.asyncio
    async def test_does_not_read_another_carriers_credentials(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        mine = await _make_carrier(db, admin_user, usdot="8400001")
        theirs = await _make_carrier(db, admin_user, usdot="8400002")
        await client.put(
            f"{_base(theirs.id)}/accusource",
            headers=_auth(admin_token),
            json={"values": {"client_id": "THEIRS", "client_secret": "s"}},
        )

        response = await client.get(
            f"{_base(mine.id)}/accusource", headers=_auth(admin_token)
        )

        assert response.status_code == 200
        assert response.json()["connected"] is False
        assert "THEIRS" not in response.text

    @pytest.mark.asyncio
    async def test_write_lands_on_the_carrier_in_the_path(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        mine = await _make_carrier(db, admin_user, usdot="8400003")
        theirs = await _make_carrier(db, admin_user, usdot="8400004")

        await client.put(
            f"{_base(mine.id)}/medstop",
            headers=_auth(admin_token),
            json={"values": {"username": "mine@b.com", "password": "s"}},
        )

        rows = (
            await db.exec(
                select(CarrierIntegration).where(
                    CarrierIntegration.client_id == theirs.id
                )
            )
        ).all()
        assert rows == []

    @pytest.mark.asyncio
    async def test_requires_carrier_access(
        self, client: AsyncClient, db, admin_user: User, test_token: str
    ):
        """A signed-in user with no role on this carrier gets nothing."""
        carrier = await _make_carrier(db, admin_user, usdot="8400005")

        response = await client.get(
            f"{_base(carrier.id)}/accusource", headers=_auth(test_token)
        )

        assert response.status_code in (403, 404)


class TestDelete:
    @pytest.mark.asyncio
    async def test_disconnect_removes_the_row(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="8500001")
        await client.put(
            f"{_base(carrier.id)}/medstop",
            headers=_auth(admin_token),
            json={"values": {"username": "a@b.com", "password": "s"}},
        )

        response = await client.delete(
            f"{_base(carrier.id)}/medstop", headers=_auth(admin_token)
        )

        assert response.status_code == 204
        rows = (
            await db.exec(
                select(CarrierIntegration).where(
                    CarrierIntegration.client_id == carrier.id,
                    CarrierIntegration.provider == IntegrationProvider.medstop,
                )
            )
        ).all()
        assert rows == []

    @pytest.mark.asyncio
    async def test_disconnecting_what_is_not_connected_is_404(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="8500002")

        response = await client.delete(
            f"{_base(carrier.id)}/quest", headers=_auth(admin_token)
        )

        assert response.status_code == 404


class TestValidate:
    @pytest.mark.asyncio
    async def test_unconfigured_is_valid_false_not_an_error(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="8600001")

        response = await client.post(
            f"{_base(carrier.id)}/accusource/validate", headers=_auth(admin_token)
        )

        assert response.status_code == 200
        assert response.json()["valid"] is False

    @pytest.mark.asyncio
    async def test_a_vendor_rejection_is_data_not_a_500(
        self, client: AsyncClient, db, admin_user: User, admin_token: str, monkeypatch
    ):
        """An unhandled 500 bypasses CORS and reaches the browser unreadable."""
        carrier = await _make_carrier(db, admin_user, usdot="8600002")
        await client.put(
            f"{_base(carrier.id)}/accusource",
            headers=_auth(admin_token),
            json={"values": {"client_id": "x", "client_secret": "y"}},
        )

        import src.api.v1.endpoints.screening_integrations as mod

        async def _boom(*args, **kwargs):
            raise RuntimeError("AccuSource said no")

        monkeypatch.setattr(mod, "_validate_provider", _boom)

        response = await client.post(
            f"{_base(carrier.id)}/accusource/validate", headers=_auth(admin_token)
        )

        assert response.status_code == 200
        assert response.json()["valid"] is False
        assert "AccuSource said no" in response.json()["error"]
