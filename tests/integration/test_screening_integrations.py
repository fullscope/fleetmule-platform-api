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
            # Stands in for an httpx error carrying a URL or a DB error
            # carrying SQL — an exception whose text is not written for a
            # carrier to read.
            raise RuntimeError(
                "connection refused to https://internal:5432/?pw=hunter2"
            )

        monkeypatch.setattr(mod, "_validate_provider", _boom)

        response = await client.post(
            f"{_base(carrier.id)}/accusource/validate", headers=_auth(admin_token)
        )

        assert response.status_code == 200
        body = response.json()
        assert body["valid"] is False
        # Summarised, not echoed: the raw text is logged, never returned.
        assert "hunter2" not in response.text
        assert "internal:5432" not in response.text
        assert "Could not reach the provider" in body["error"]


class TestCollectionPathSpellings:
    @pytest.mark.asyncio
    async def test_bare_path_lists_rather_than_422(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        """Without a "" route this falls through to telematics GET /{id}.

        ``/integrations/screening`` matches ``GET /{integration_id}`` with
        integration_id="screening", so a route *does* match and Starlette never
        reaches its redirect-slashes fallback — the caller gets
        "Input should be a valid integer" instead of the list.
        """
        carrier = await _make_carrier(db, admin_user, usdot="8700001")

        bare = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/screening",
            headers=_auth(admin_token),
        )
        slashed = await client.get(f"{_base(carrier.id)}/", headers=_auth(admin_token))

        assert bare.status_code == 200, bare.text
        assert bare.json() == slashed.json()


class TestEmptyPayload:
    @pytest.mark.asyncio
    async def test_empty_values_does_not_create_a_row(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        """A junk row reports needs_attention forever and only DELETE undoes it."""
        carrier = await _make_carrier(db, admin_user, usdot="8700002")

        response = await client.put(
            f"{_base(carrier.id)}/accusource",
            headers=_auth(admin_token),
            json={"values": {}},
        )

        assert response.status_code == 422
        rows = (
            await db.exec(
                select(CarrierIntegration).where(
                    CarrierIntegration.client_id == carrier.id
                )
            )
        ).all()
        assert rows == []

    @pytest.mark.asyncio
    async def test_all_blank_values_does_not_create_a_row(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="8700003")

        response = await client.put(
            f"{_base(carrier.id)}/accusource",
            headers=_auth(admin_token),
            json={"values": {"client_id": "   ", "client_secret": ""}},
        )

        assert response.status_code == 422
        after = await client.get(
            f"{_base(carrier.id)}/accusource", headers=_auth(admin_token)
        )
        assert after.json()["connected"] is False


class TestMedStopSessionInvalidation:
    """A cached bearer session outlives the credentials that minted it.

    ``MedStopSessionCache`` is process-wide, keyed by carrier, TTL 1800s, and
    nothing but an expiry retry clears it — so without this a disconnected
    carrier keeps making MedStop calls for half an hour, and a rotated password
    does not take effect until the old session ages out.
    """

    def _spy(self, monkeypatch):
        import src.api.v1.endpoints.screening_integrations as mod

        seen: list[int] = []

        class _Cache:
            async def invalidate(self, client_id: int) -> None:
                seen.append(client_id)

        monkeypatch.setattr(
            mod, "_invalidate_medstop_session", lambda cid: _Cache().invalidate(cid)
        )
        return seen

    @pytest.mark.asyncio
    async def test_disconnect_invalidates(
        self, client: AsyncClient, db, admin_user: User, admin_token: str, monkeypatch
    ):
        carrier = await _make_carrier(db, admin_user, usdot="8700004")
        await client.put(
            f"{_base(carrier.id)}/medstop",
            headers=_auth(admin_token),
            json={"values": {"username": "a@b.com", "password": "pw"}},
        )
        seen = self._spy(monkeypatch)

        response = await client.delete(
            f"{_base(carrier.id)}/medstop", headers=_auth(admin_token)
        )

        assert response.status_code == 204
        assert seen == [carrier.id]

    @pytest.mark.asyncio
    async def test_password_rotation_invalidates(
        self, client: AsyncClient, db, admin_user: User, admin_token: str, monkeypatch
    ):
        carrier = await _make_carrier(db, admin_user, usdot="8700005")
        await client.put(
            f"{_base(carrier.id)}/medstop",
            headers=_auth(admin_token),
            json={"values": {"username": "a@b.com", "password": "old"}},
        )
        seen = self._spy(monkeypatch)

        await client.put(
            f"{_base(carrier.id)}/medstop",
            headers=_auth(admin_token),
            json={"values": {"password": "new"}},
        )

        assert seen == [carrier.id]

    @pytest.mark.asyncio
    async def test_config_only_edit_does_not_invalidate(
        self, client: AsyncClient, db, admin_user: User, admin_token: str, monkeypatch
    ):
        """The session is still valid — only a new secret retires it."""
        carrier = await _make_carrier(db, admin_user, usdot="8700006")
        await client.put(
            f"{_base(carrier.id)}/medstop",
            headers=_auth(admin_token),
            json={"values": {"username": "a@b.com", "password": "pw"}},
        )
        seen = self._spy(monkeypatch)

        await client.put(
            f"{_base(carrier.id)}/medstop",
            headers=_auth(admin_token),
            json={"values": {"username": "new@b.com"}},
        )

        assert seen == []


class TestValidateRealBranches:
    """Exercise the three provider branches, not a monkeypatched stand-in.

    ``_validate_provider`` calls into core by name. Patching the dispatcher
    itself — as the rejection test above must, to raise an arbitrary error —
    leaves a signature drift in core shipping as a permanent ``valid=false``
    that nothing here would catch.
    """

    @pytest.mark.asyncio
    async def test_accusource_forces_a_real_token_fetch(
        self, client: AsyncClient, db, admin_user: User, admin_token: str, monkeypatch
    ):
        """A cached token must not make a rotated-away secret look valid."""
        carrier = await _make_carrier(db, admin_user, usdot="8800001")
        await client.put(
            f"{_base(carrier.id)}/accusource",
            headers=_auth(admin_token),
            json={"values": {"client_id": "AS", "client_secret": "S"}},
        )

        calls: list[bool] = []

        class _FakeClient:
            async def get_access_token(self, *, force: bool = False) -> str:
                calls.append(force)
                return "tok"

        import src.api.v1.endpoints.screening_integrations as mod

        async def _fake_build(db_, client_id):
            return _FakeClient()

        monkeypatch.setattr(
            "fleetmule_core.integrations.accusource.credentials"
            ".build_accusource_client",
            _fake_build,
        )
        assert mod is not None

        response = await client.post(
            f"{_base(carrier.id)}/accusource/validate", headers=_auth(admin_token)
        )

        assert response.status_code == 200
        assert response.json()["valid"] is True
        assert calls == [True]

    @pytest.mark.asyncio
    async def test_medstop_logs_in_with_the_stored_credentials(
        self, client: AsyncClient, db, admin_user: User, admin_token: str, monkeypatch
    ):
        carrier = await _make_carrier(db, admin_user, usdot="8800002")
        await client.put(
            f"{_base(carrier.id)}/medstop",
            headers=_auth(admin_token),
            json={"values": {"username": "a@b.com", "password": "pw"}},
        )

        seen: dict = {}

        class _FakeMedStop:
            async def login(self, username: str, password: str):
                seen["args"] = (username, password)
                return object()

        monkeypatch.setattr(
            "fleetmule_core.integrations.medstop.auth.get_medstop_client",
            lambda: _FakeMedStop(),
        )

        response = await client.post(
            f"{_base(carrier.id)}/medstop/validate", headers=_auth(admin_token)
        )

        assert response.status_code == 200
        assert response.json()["valid"] is True
        assert seen["args"] == ("a@b.com", "pw")

    @pytest.mark.asyncio
    async def test_medstop_rejection_is_summarised_not_echoed(
        self, client: AsyncClient, db, admin_user: User, admin_token: str, monkeypatch
    ):
        from fleetmule_core.integrations.medstop.client import MedStopLoginError
        from fleetmule_core.integrations.medstop.failures import MedStopFailureSummary

        carrier = await _make_carrier(db, admin_user, usdot="8800003")
        await client.put(
            f"{_base(carrier.id)}/medstop",
            headers=_auth(admin_token),
            json={"values": {"username": "a@b.com", "password": "pw"}},
        )

        class _FakeMedStop:
            async def login(self, username: str, password: str):
                raise MedStopLoginError(
                    MedStopFailureSummary(
                        title="MedStop login failed",
                        detail="MedStop rejected these credentials.",
                        category="invalid_credentials",
                        suggested_action="Check the email and password.",
                    )
                )

        monkeypatch.setattr(
            "fleetmule_core.integrations.medstop.auth.get_medstop_client",
            lambda: _FakeMedStop(),
        )

        response = await client.post(
            f"{_base(carrier.id)}/medstop/validate", headers=_auth(admin_token)
        )

        assert response.status_code == 200
        assert response.json()["valid"] is False
        # The vendor's own curated sentence, not str(exc).
        assert response.json()["error"] == "MedStop rejected these credentials."

    @pytest.mark.asyncio
    async def test_quest_resolves_both_halves(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        """Quest has no endpoint that echoes a lab account back.

        Resolving proves the platform TPA login exists and this carrier's
        config is complete, which is everything checkable short of an order.
        """
        carrier = await _make_carrier(db, admin_user, usdot="8800004")
        await client.put(
            f"{_base(carrier.id)}/quest",
            headers=_auth(admin_token),
            json={"values": {"lab_account": "30092575", "unit_codes": "65304N"}},
        )

        response = await client.post(
            f"{_base(carrier.id)}/quest/validate", headers=_auth(admin_token)
        )

        assert response.status_code == 200
        # Either outcome is valid data; what must not happen is a 500 or a raw
        # exception string reaching the caller.
        assert isinstance(response.json()["valid"], bool)
        assert "Traceback" not in response.text


class TestPausedRowIsManageable:
    """An operator-paused row must stay reconnectable.

    ``load_screening_integration`` excludes ``inactive`` by default so the
    order-placing resolvers cannot use a switched-off vendor. This router is
    the other side of that: it manages the row, so it has to see one. Without
    ``include_inactive`` the upsert could not find the paused row, tried to
    insert a second one, and hit ``uq_carrier_provider`` — a 409 saying the
    vendor was already connected, against a GET that said it was not.
    """

    async def _paused_row(self, db, carrier_id: int) -> CarrierIntegration:
        row = CarrierIntegration(
            client_id=carrier_id,
            provider=IntegrationProvider.medstop,
            api_token_encrypted=get_encryption_service().encrypt("pw"),
            settings={"medstop_username": "a@b.com"},
            status=IntegrationStatus.inactive,
        )
        await row.save(db)
        return row

    @pytest.mark.asyncio
    async def test_get_reports_the_row_rather_than_denying_it(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="8900001")
        await self._paused_row(db, carrier.id)

        response = await client.get(
            f"{_base(carrier.id)}/medstop", headers=_auth(admin_token)
        )

        assert response.status_code == 200
        body = response.json()
        assert body["connected"] is True
        assert body["status"] == "inactive"

    @pytest.mark.asyncio
    async def test_reconnecting_updates_rather_than_409ing(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="8900002")
        await self._paused_row(db, carrier.id)

        response = await client.put(
            f"{_base(carrier.id)}/medstop",
            headers=_auth(admin_token),
            json={"values": {"password": "new"}},
        )

        assert response.status_code == 200
        rows = (
            await db.exec(
                select(CarrierIntegration).where(
                    CarrierIntegration.client_id == carrier.id,
                    CarrierIntegration.provider == IntegrationProvider.medstop,
                )
            )
        ).all()
        assert len(rows) == 1
        # A complete save re-activates, the same as it clears last_sync_error.
        assert rows[0].status == IntegrationStatus.active
        assert get_encryption_service().decrypt(rows[0].api_token_encrypted) == "new"

    @pytest.mark.asyncio
    async def test_list_reports_the_paused_row_too(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        """The list and the detail route must not disagree about one row."""
        carrier = await _make_carrier(db, admin_user, usdot="8900004")
        await self._paused_row(db, carrier.id)

        response = await client.get(f"{_base(carrier.id)}/", headers=_auth(admin_token))

        by_provider = {r["provider"]: r for r in response.json()}
        assert by_provider["medstop"]["connected"] is True
        assert by_provider["medstop"]["status"] == "inactive"

    @pytest.mark.asyncio
    async def test_a_paused_row_can_be_disconnected(
        self, client: AsyncClient, db, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="8900003")
        await self._paused_row(db, carrier.id)

        response = await client.delete(
            f"{_base(carrier.id)}/medstop", headers=_auth(admin_token)
        )

        assert response.status_code == 204
