"""GET /api/v1/carriers/{client_id}/telematics/* - live, read-only fleet reads.

Gated on ``safety.view`` (the permission behind the stored safety events), so a
recruiter is refused and a fleet manager is answered. The vendor clients are
replaced with fakes returning payloads shaped like the vendors' documented
responses; the service, mapping and permission paths run for real.
"""

from datetime import UTC, datetime, timedelta

import pytest
from fleetmule_core.db.encryption import get_encryption_service
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationProvider,
)
from fleetmule_core.models.driver import Driver, DriverStatus, Vehicle, VehicleType
from fleetmule_core.models.telematics_driver_mapping import TelematicsDriverMapping
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import assign_carrier_role
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.agent_action import AGENT_BRIEF_KEY
from tests.conftest import give_carrier_access

telematics_service = pytest.importorskip(
    "fleetmule_core.services.telematics_service",
    reason="fleetmule-core pin predates the live telematics service",
)
from fleetmule_core.integrations.telematics_errors import (  # noqa: E402
    TelematicsProviderError,
    TelematicsScopeError,
)

BASE = "/api/v1/carriers/{cid}/telematics"


@pytest.fixture(autouse=True)
def _fresh_cache():
    telematics_service.clear_cache()
    yield
    telematics_service.clear_cache()


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(name="Telematics Co", usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _join_as(
    db: AsyncSession, user: User, carrier: Client, *, role: str, actor: User
) -> None:
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name=role, actor=actor
    )


async def _integration(
    db: AsyncSession, carrier: Client, provider: IntegrationProvider
) -> CarrierIntegration:
    row = CarrierIntegration(
        client_id=carrier.id,
        provider=provider,
        api_token_encrypted=get_encryption_service().encrypt("token-123"),
    )
    await row.save(db)
    return row


async def _driver(db: AsyncSession, carrier: Client, first: str) -> Driver:
    driver = Driver(
        client_id=carrier.id,
        first_name=first,
        last_name="Telematics",
        email=f"{first.lower()}@tele.example.com",
        status=DriverStatus.active,
    )
    await driver.save(db)
    return driver


class FakeSamsara:
    """Returns payloads shaped like Samsara's documented responses."""

    def __init__(self, *, scope_error: bool = False):
        self.scope_error = scope_error
        self.calls: list[tuple] = []

    def _maybe_fail(self, capability: str, scope: str) -> None:
        if self.scope_error:
            raise TelematicsScopeError("samsara", capability, scope, status_code=403)

    async def fetch_vehicle_locations(self, token, region, vehicle_ids=None):
        self.calls.append(("locations", token, region, vehicle_ids))
        self._maybe_fail("vehicle location", "Read Vehicle Statistics")
        return (
            [
                {
                    "id": "112",
                    "name": "Unit 42",
                    "location": {
                        "latitude": 39.5,
                        "longitude": -119.8,
                        "heading": 90,
                        "speed": 61,
                        "time": "2026-10-13T11:59:00Z",
                        "reverseGeo": {"formattedLocation": "Reno, NV"},
                    },
                }
            ],
            False,
        )

    async def fetch_hos_clocks(self, token, region, driver_ids=None):
        self.calls.append(("clocks", driver_ids))
        self._maybe_fail("HOS clocks", "Read ELD Compliance Settings (US)")
        return (
            [
                {
                    "driver": {"id": "7", "name": "Ann Telematics"},
                    "currentDutyStatus": {"hosStatusType": "driving"},
                    "clocks": {
                        "drive": {"driveRemainingDurationMs": 5_400_000},
                        "shift": {"shiftRemainingDurationMs": 7_200_000},
                        "cycle": {"cycleRemainingDurationMs": 36_000_000},
                    },
                }
            ],
            False,
        )

    async def fetch_hos_logs(
        self, token, region, *, start_time, end_time, driver_ids=None
    ):
        self.calls.append(("logs", start_time, end_time, driver_ids))
        return (
            [
                {
                    "driver": {"id": "7", "name": "Ann Telematics"},
                    "hosLogs": [
                        {
                            "hosStatusType": "driving",
                            "logStartTime": "2026-10-13T06:00:00Z",
                            "logEndTime": "2026-10-13T08:00:00Z",
                        }
                    ],
                }
            ],
            False,
        )

    async def fetch_fault_codes(self, token, region, vehicle_ids=None):
        return (
            [
                {
                    "id": "112",
                    "name": "Unit 42",
                    "faultCodes": {
                        "time": "2026-10-13T11:00:00Z",
                        "oem": {
                            "diagnosticTroubleCodes": [
                                {"codeIdentifier": "CA2387", "codeDescription": "Servo"}
                            ]
                        },
                    },
                }
            ],
            False,
        )

    async def fetch_dvirs(self, token, region, *, start_time, end_time):
        return (
            [
                {
                    "id": "d1",
                    "type": "preTrip",
                    "safetyStatus": "unsafe",
                    "dvirSubmissionTime": (
                        datetime.now(UTC) - timedelta(hours=2)
                    ).isoformat(),
                    "defectIds": ["x1"],
                    "vehicle": {"id": "112"},
                }
            ],
            False,
        )

    async def fetch_dvir_defects(
        self, token, region, *, start_time, end_time, is_resolved=None
    ):
        return (
            [
                {
                    "id": "x1",
                    "dvirId": "d1",
                    "comment": "soft pedal",
                    "isResolved": False,
                }
            ],
            False,
        )

    async def fetch_vehicle_roster(self, token, region):
        return ([{"id": "112", "name": "Unit 42", "vin": "1FUJGLDR0CLBP8834"}], False)

    async def fetch_driver_roster(self, token, region):
        return ([{"id": "7", "name": "Ann Telematics"}], False)


@pytest.fixture
def fake_samsara(monkeypatch) -> FakeSamsara:
    fake = FakeSamsara()
    monkeypatch.setattr(telematics_service, "get_samsara_service", lambda: fake)
    return fake


class TestAccess:
    async def test_unauthenticated_is_401(self, client: AsyncClient, db: AsyncSession):
        carrier = await _carrier(db, "8360001")
        response = await client.get(BASE.format(cid=carrier.id) + "/vehicles/locations")
        assert response.status_code == 401

    @pytest.mark.parametrize(
        "path",
        [
            "/vehicles/locations",
            "/hos/clocks",
            "/dvirs",
            "/fault-codes",
            "/assets/search?q=42",
        ],
    )
    async def test_recruiter_without_safety_view_is_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
        path: str,
    ):
        carrier = await _carrier(db, "8360002")
        await give_carrier_access(db, admin_user, carrier)
        await _join_as(db, test_user, carrier, role="recruiter", actor=admin_user)
        response = await client.get(
            BASE.format(cid=carrier.id) + path,
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    async def test_hos_logs_for_recruiter_is_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "8360003")
        await give_carrier_access(db, admin_user, carrier)
        await _join_as(db, test_user, carrier, role="recruiter", actor=admin_user)
        response = await client.get(
            BASE.format(cid=carrier.id) + "/hos/logs?driver_id=1",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    async def test_non_member_is_refused(
        self, client: AsyncClient, db: AsyncSession, test_token: str
    ):
        carrier = await _carrier(db, "8360004")
        response = await client.get(
            BASE.format(cid=carrier.id) + "/vehicles/locations",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code in (403, 404)


class TestNoIntegration:
    @pytest.mark.parametrize(
        "path",
        [
            "/vehicles/locations",
            "/hos/clocks",
            "/dvirs",
            "/fault-codes",
            "/assets/search?q=42",
        ],
    )
    async def test_fleet_manager_gets_empty_200_with_hint(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
        path: str,
    ):
        carrier = await _carrier(db, "8360010")
        await give_carrier_access(db, admin_user, carrier)
        await _join_as(db, test_user, carrier, role="fleet_manager", actor=admin_user)
        response = await client.get(
            BASE.format(cid=carrier.id) + path,
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["connected_providers"] == []
        assert body["data"] == []
        assert body["hint"]

    async def test_hos_logs_without_integration_is_empty_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        carrier = await _carrier(db, "8360011")
        await give_carrier_access(db, admin_user, carrier)
        await _join_as(db, test_user, carrier, role="fleet_manager", actor=admin_user)
        driver = await _driver(db, carrier, "Ann")
        response = await client.get(
            BASE.format(cid=carrier.id) + f"/hos/logs?driver_id={driver.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 200
        assert response.json()["connected_providers"] == []


class TestSamsaraReads:
    async def _setup(self, db, admin_user, test_user, usdot):
        carrier = await _carrier(db, usdot)
        await give_carrier_access(db, admin_user, carrier)
        await _join_as(db, test_user, carrier, role="fleet_manager", actor=admin_user)
        integration = await _integration(db, carrier, IntegrationProvider.samsara)
        return carrier, integration

    async def test_locations_are_normalised_and_matched_to_the_vehicle(
        self, client, db, admin_user, test_user, test_token, fake_samsara
    ):
        carrier, integration = await self._setup(db, admin_user, test_user, "8360020")
        vehicle = Vehicle(
            client_id=carrier.id, unit_number="42", type=VehicleType.tractor
        )
        await vehicle.save(db)

        response = await client.get(
            BASE.format(cid=carrier.id) + "/vehicles/locations",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["connected_providers"] == ["samsara"]
        (row,) = body["data"]
        assert row["provider"] == "samsara"
        assert row["integration_id"] == integration.id
        assert row["external_vehicle_id"] == "112"
        assert row["vehicle_id"] == vehicle.id
        assert row["address"] == "Reno, NV"
        assert row["located_at"].endswith(("Z", "+00:00"))
        assert row["raw"] is None  # compact by default; raw is never exposed
        assert fake_samsara.calls[0][1] == "token-123"

    async def test_second_call_is_served_from_the_cache(
        self, client, db, admin_user, test_user, test_token, fake_samsara
    ):
        carrier, _ = await self._setup(db, admin_user, test_user, "8360021")
        for _ in range(2):
            response = await client.get(
                BASE.format(cid=carrier.id) + "/vehicles/locations",
                headers={"Authorization": f"Bearer {test_token}"},
            )
            assert response.status_code == 200
        assert [c[0] for c in fake_samsara.calls].count("locations") == 1

    async def test_vehicle_filter_for_another_carriers_vehicle_is_404(
        self, client, db, admin_user, test_user, test_token, fake_samsara
    ):
        carrier, _ = await self._setup(db, admin_user, test_user, "8360022")
        other = await _carrier(db, "8360023")
        foreign = Vehicle(client_id=other.id, unit_number="9", type=VehicleType.tractor)
        await foreign.save(db)
        response = await client.get(
            BASE.format(cid=carrier.id)
            + f"/vehicles/locations?vehicle_id={foreign.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 404

    async def test_hos_clocks_map_the_driver_and_convert_to_minutes(
        self, client, db, admin_user, test_user, test_token, fake_samsara
    ):
        carrier, integration = await self._setup(db, admin_user, test_user, "8360024")
        driver = await _driver(db, carrier, "Ann")
        await TelematicsDriverMapping(
            integration_id=integration.id,
            driver_id=driver.id,
            external_driver_id="7",
            external_driver_name="Ann Telematics",
        ).save(db)

        response = await client.get(
            BASE.format(cid=carrier.id) + f"/hos/clocks?driver_id={driver.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200, response.text
        (row,) = response.json()["data"]
        assert row["driver_id"] == driver.id
        assert row["drive_remaining_minutes"] == 90
        assert row["duty_status"] == "driving"
        assert ("clocks", ["7"]) in fake_samsara.calls

    async def test_unmapped_driver_gets_a_warning_not_an_error(
        self, client, db, admin_user, test_user, test_token, fake_samsara
    ):
        carrier, _ = await self._setup(db, admin_user, test_user, "8360025")
        driver = await _driver(db, carrier, "Zed")
        response = await client.get(
            BASE.format(cid=carrier.id) + f"/hos/clocks?driver_id={driver.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["data"] == []
        assert body["warnings"][0]["code"] == "driver_not_mapped"

    async def test_hos_logs_range_over_eight_days_is_422(
        self, client, db, admin_user, test_user, test_token, fake_samsara
    ):
        carrier, _ = await self._setup(db, admin_user, test_user, "8360026")
        driver = await _driver(db, carrier, "Ann")
        end = datetime.now(UTC)
        start = end - timedelta(days=9)
        response = await client.get(
            BASE.format(cid=carrier.id) + "/hos/logs",
            params={
                "driver_id": driver.id,
                "start": start.isoformat(),
                "end": end.isoformat(),
            },
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 422
        assert "8 days" in response.text

    async def test_hos_logs_requires_a_driver(
        self, client, db, admin_user, test_user, test_token, fake_samsara
    ):
        carrier, _ = await self._setup(db, admin_user, test_user, "8360027")
        response = await client.get(
            BASE.format(cid=carrier.id) + "/hos/logs",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 422

    async def test_hos_logs_default_window_is_the_last_day(
        self, client, db, admin_user, test_user, test_token, fake_samsara
    ):
        carrier, integration = await self._setup(db, admin_user, test_user, "8360028")
        driver = await _driver(db, carrier, "Ann")
        await TelematicsDriverMapping(
            integration_id=integration.id, driver_id=driver.id, external_driver_id="7"
        ).save(db)
        response = await client.get(
            BASE.format(cid=carrier.id) + f"/hos/logs?driver_id={driver.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 200, response.text
        (call,) = [c for c in fake_samsara.calls if c[0] == "logs"]
        assert call[2] - call[1] == timedelta(hours=24)
        assert response.json()["data"][0]["duty_status"] == "driving"

    async def test_missing_scope_is_a_clear_warning_not_a_500(
        self, client, db, admin_user, test_user, test_token, monkeypatch
    ):
        carrier, _ = await self._setup(db, admin_user, test_user, "8360029")
        monkeypatch.setattr(
            telematics_service,
            "get_samsara_service",
            lambda: FakeSamsara(scope_error=True),
        )
        response = await client.get(
            BASE.format(cid=carrier.id) + "/hos/clocks",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["data"] == []
        (warning,) = body["warnings"]
        assert warning["code"] == "missing_scope"
        assert "Read ELD Compliance Settings (US)" in warning["message"]
        assert "Carrier Integrations" in body["hint"]

    async def test_dvirs_join_defects_and_filter(
        self, client, db, admin_user, test_user, test_token, fake_samsara
    ):
        carrier, _ = await self._setup(db, admin_user, test_user, "8360030")
        response = await client.get(
            BASE.format(cid=carrier.id) + "/dvirs?defects_only=true",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 200, response.text
        (row,) = response.json()["data"]
        assert row["unit_number"] == "Unit 42"
        assert row["defects"][0]["notes"] == "soft pedal"

    async def test_fault_codes(
        self, client, db, admin_user, test_user, test_token, fake_samsara
    ):
        carrier, _ = await self._setup(db, admin_user, test_user, "8360031")
        response = await client.get(
            BASE.format(cid=carrier.id) + "/fault-codes",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 200
        (row,) = response.json()["data"]
        assert row["code"] == "CA2387"

    async def test_asset_search_finds_a_truck_by_unit(
        self, client, db, admin_user, test_user, test_token, fake_samsara
    ):
        carrier, _ = await self._setup(db, admin_user, test_user, "8360032")
        response = await client.get(
            BASE.format(cid=carrier.id) + "/assets/search?q=unit 42&type=truck",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 200, response.text
        (row,) = response.json()["data"]
        assert row["asset_type"] == "truck"
        assert row["external_id"] == "112"

    async def test_asset_search_rejects_a_bad_type(
        self, client, db, admin_user, test_user, test_token, fake_samsara
    ):
        carrier, _ = await self._setup(db, admin_user, test_user, "8360033")
        response = await client.get(
            BASE.format(cid=carrier.id) + "/assets/search?q=42&type=plane",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 422


class TestAgentSurface:
    """The routes are read-only and reach Molly through the agent tags."""

    async def test_every_route_is_a_get_tagged_for_the_agent(self):
        from src.main import app

        schema = app.openapi()
        found = {}
        for path, ops in schema["paths"].items():
            if "/telematics/" not in path:
                continue
            for method, op in ops.items():
                found[op["operationId"]] = (method, op.get("tags", []), op)
        assert set(found) == {
            "get_vehicle_locations",
            "list_hos_clocks",
            "list_hos_logs",
            "list_dvirs",
            "list_fault_codes",
            "search_fleet_assets",
        }
        for method, tags, op in found.values():
            assert method == "get"
            assert "agent:safety" in tags
            assert AGENT_BRIEF_KEY in op


class FakeMotive:
    """Payloads shaped like Motive's documented responses."""

    def __init__(self):
        self.calls: list[tuple] = []

    async def fetch_vehicle_locations(self, api_key, vehicle_ids=None):
        self.calls.append(("locations", api_key))
        return (
            [
                {
                    "vehicle": {
                        "id": 5,
                        "number": "77",
                        "current_location": {
                            "lat": 40.0,
                            "lon": -105.0,
                            "speed": 12,
                            "located_at": "2026-10-13T11:58:00Z",
                            "description": "Denver, CO",
                        },
                        "current_driver": {
                            "id": 11,
                            "first_name": "Bob",
                            "last_name": "Mapped",
                        },
                    }
                }
            ],
            False,
        )

    async def fetch_available_time(self, api_key, driver_ids=None):
        self.calls.append(("clocks", api_key, driver_ids))
        return (
            [
                {
                    "user": {
                        "id": 11,
                        "first_name": "Bob",
                        "last_name": "Mapped",
                        "duty_status": "on_duty",
                        "available_time": {
                            "drive": 39600,
                            "shift": 50400,
                            "cycle": 252000,
                        },
                    }
                }
            ],
            False,
        )


async def _motive_integration(db, carrier) -> CarrierIntegration:
    from fleetmule_core.services import motive_credential_service

    row = CarrierIntegration(client_id=carrier.id, provider=IntegrationProvider.motive)
    motive_credential_service.store_api_key(row, "motive-key", get_encryption_service())
    await row.save(db)
    return row


class TestMotiveAndMerge:
    async def _member(self, db, admin_user, test_user, usdot):
        carrier = await _carrier(db, usdot)
        await give_carrier_access(db, admin_user, carrier)
        await _join_as(db, test_user, carrier, role="fleet_manager", actor=admin_user)
        return carrier

    async def test_motive_api_key_is_read_from_settings_and_clocks_are_mapped(
        self, client, db, admin_user, test_user, test_token, monkeypatch
    ):
        carrier = await self._member(db, admin_user, test_user, "8360040")
        integration = await _motive_integration(db, carrier)
        driver = await _driver(db, carrier, "Bob")
        await TelematicsDriverMapping(
            integration_id=integration.id, driver_id=driver.id, external_driver_id="11"
        ).save(db)
        fake = FakeMotive()
        monkeypatch.setattr(telematics_service, "get_motive_service", lambda: fake)

        response = await client.get(
            BASE.format(cid=carrier.id) + f"/hos/clocks?driver_id={driver.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200, response.text
        (row,) = response.json()["data"]
        assert row["provider"] == "motive"
        assert row["driver_id"] == driver.id
        assert row["drive_remaining_minutes"] == 660
        assert fake.calls == [("clocks", "motive-key", [11])]

    async def test_non_numeric_motive_driver_id_never_asks_for_every_driver(
        self, client, db, admin_user, test_user, test_token, monkeypatch
    ):
        carrier = await self._member(db, admin_user, test_user, "8360041")
        integration = await _motive_integration(db, carrier)
        driver = await _driver(db, carrier, "Bob")
        await TelematicsDriverMapping(
            integration_id=integration.id,
            driver_id=driver.id,
            external_driver_id="abc",
        ).save(db)
        fake = FakeMotive()
        monkeypatch.setattr(telematics_service, "get_motive_service", lambda: fake)

        response = await client.get(
            BASE.format(cid=carrier.id) + f"/hos/clocks?driver_id={driver.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["data"] == []
        assert body["warnings"][0]["code"] == "driver_not_mapped"
        assert fake.calls == []

    async def test_two_providers_are_merged_with_their_own_provider_field(
        self, client, db, admin_user, test_user, test_token, fake_samsara, monkeypatch
    ):
        carrier = await self._member(db, admin_user, test_user, "8360042")
        await _integration(db, carrier, IntegrationProvider.samsara)
        await _motive_integration(db, carrier)
        monkeypatch.setattr(
            telematics_service, "get_motive_service", lambda: FakeMotive()
        )

        response = await client.get(
            BASE.format(cid=carrier.id) + "/vehicles/locations",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["connected_providers"] == ["motive", "samsara"]
        assert sorted(r["provider"] for r in body["data"]) == ["motive", "samsara"]

    async def test_one_provider_failing_keeps_the_other_providers_rows(
        self, client, db, admin_user, test_user, test_token, monkeypatch
    ):
        carrier = await self._member(db, admin_user, test_user, "8360043")
        await _integration(db, carrier, IntegrationProvider.samsara)
        await _motive_integration(db, carrier)
        monkeypatch.setattr(
            telematics_service,
            "get_samsara_service",
            lambda: FakeSamsara(scope_error=True),
        )
        monkeypatch.setattr(
            telematics_service, "get_motive_service", lambda: FakeMotive()
        )

        response = await client.get(
            BASE.format(cid=carrier.id) + "/vehicles/locations",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        body = response.json()
        assert [r["provider"] for r in body["data"]] == ["motive"]
        assert [w["code"] for w in body["warnings"]] == ["missing_scope"]


class TestVehicleMatchingSafety:
    async def _setup(self, db, admin_user, test_user, usdot):
        carrier = await _carrier(db, usdot)
        await give_carrier_access(db, admin_user, carrier)
        await _join_as(db, test_user, carrier, role="fleet_manager", actor=admin_user)
        await _integration(db, carrier, IntegrationProvider.samsara)
        return carrier

    async def test_duplicate_unit_number_is_not_linked_and_is_explained(
        self, client, db, admin_user, test_user, test_token, fake_samsara
    ):
        carrier = await self._setup(db, admin_user, test_user, "8360050")
        for _ in range(2):
            await Vehicle(
                client_id=carrier.id, unit_number="42", type=VehicleType.tractor
            ).save(db)

        response = await client.get(
            BASE.format(cid=carrier.id) + "/vehicles/locations",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        body = response.json()
        (row,) = body["data"]
        assert row["vehicle_id"] is None
        assert any(w["code"] == "vehicle_not_mapped" for w in body["warnings"])

    async def test_archived_unit_is_not_linked(
        self, client, db, admin_user, test_user, test_token, fake_samsara
    ):
        carrier = await self._setup(db, admin_user, test_user, "8360051")
        await Vehicle(
            client_id=carrier.id,
            unit_number="42",
            type=VehicleType.tractor,
            archived_at=datetime.now(UTC),
        ).save(db)

        response = await client.get(
            BASE.format(cid=carrier.id) + "/vehicles/locations",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.json()["data"][0]["vehicle_id"] is None

    async def test_a_trailer_with_the_same_number_is_not_linked_to_the_truck(
        self, client, db, admin_user, test_user, test_token, fake_samsara
    ):
        carrier = await self._setup(db, admin_user, test_user, "8360052")
        await Vehicle(
            client_id=carrier.id, unit_number="42", type=VehicleType.trailer
        ).save(db)

        response = await client.get(
            BASE.format(cid=carrier.id) + "/vehicles/locations",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.json()["data"][0]["vehicle_id"] is None

    async def test_dvirs_since_in_the_future_is_422(
        self, client, db, admin_user, test_user, test_token, fake_samsara
    ):
        carrier = await self._setup(db, admin_user, test_user, "8360053")
        future = (datetime.now(UTC) + timedelta(days=2)).isoformat()
        response = await client.get(
            BASE.format(cid=carrier.id) + "/dvirs",
            params={"since": future},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 422
        assert "future" in response.text


class TestHealthyEmptyAndRateLimit:
    """R5 N1/N2: an honest empty answer is not a warning; a 429 is named."""

    async def _setup(self, db, admin_user, test_user, usdot):
        carrier = await _carrier(db, usdot)
        await give_carrier_access(db, admin_user, carrier)
        await _join_as(db, test_user, carrier, role="fleet_manager", actor=admin_user)
        await _integration(db, carrier, IntegrationProvider.samsara)
        truck = Vehicle(
            client_id=carrier.id, unit_number="42", type=VehicleType.tractor
        )
        await truck.save(db)
        return carrier, truck

    async def test_truck_with_no_fault_codes_gets_a_note_not_a_warning(
        self, client, db, admin_user, test_user, test_token, fake_samsara
    ):
        carrier, truck = await self._setup(db, admin_user, test_user, "8360060")

        async def no_faults(token, region, vehicle_ids=None):
            return [], False

        fake_samsara.fetch_fault_codes = no_faults

        response = await client.get(
            BASE.format(cid=carrier.id) + f"/fault-codes?vehicle_id={truck.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["data"] == []
        assert body["warnings"] == []
        assert "No fault codes for unit 42" in body["hint"]

    async def test_rate_limited_provider_is_a_rate_limited_warning(
        self, client, db, admin_user, test_user, test_token, fake_samsara
    ):
        carrier, truck = await self._setup(db, admin_user, test_user, "8360061")

        async def limited(token, region, vehicle_ids=None):
            raise TelematicsProviderError("samsara", "slow down", status_code=429)

        fake_samsara.fetch_fault_codes = limited

        response = await client.get(
            BASE.format(cid=carrier.id) + f"/fault-codes?vehicle_id={truck.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert "rate_limited" in [w["code"] for w in body["warnings"]]
        assert "slow down" in body["hint"]
