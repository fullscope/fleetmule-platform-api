"""GET /api/v1/carriers/{client_id}/medical-examiners/{registry_number}.

The registry itself is never called: ``src.services.nrcme.verify_examiner`` is
replaced per test. Core's client and rules have their own tests.
"""

from datetime import UTC, date, datetime

import pytest

nrcme = pytest.importorskip(
    "fleetmule_core.integrations.nrcme",
    reason="fleetmule-core pin predates the NRCME lookup",
)

from fleetmule_core.models.carrier import Carrier as Client  # noqa: E402
from fleetmule_core.models.carrier import UserClientMembership  # noqa: E402
from fleetmule_core.models.user import User  # noqa: E402
from fleetmule_core.rbac.carrier_role_service import assign_carrier_role  # noqa: E402
from httpx import AsyncClient  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402

from src.services import nrcme as nrcme_service  # noqa: E402
from tests.conftest import give_carrier_access  # noqa: E402

NR = "1623249899"

EXAMPLE_ROW = {
    "nationalRegistryNumber": NR,
    "firstName": "Micheal",
    "lastName": "Ray",
    "medicalProfession": "Advanced Practice Nurse",
    "stateName": "Florida",
    "stateAbbr": "FL",
    "statusId": "2",
    "certificationDate": "2015-11-27",
    "removalDate": "2026-09-02",
    "allRemovalDates": "2024-02-27,2026-09-02",
    "reinstatedDates": "2024-03-07",
    "displayContact": False,
}


def _found(exam_date: date | None) -> nrcme.MedicalExaminerVerification:
    examiner = nrcme.MedicalExaminer.from_api(EXAMPLE_ROW)
    return nrcme.MedicalExaminerVerification(
        registry_number=NR,
        found=True,
        examiner=examiner,
        certified_on_date=(
            nrcme.was_certified_on(examiner, exam_date) if exam_date else None
        ),
        checked_at=datetime.now(UTC),
    )


@pytest.fixture
def calls(monkeypatch) -> list[tuple[str, date | None]]:
    """Replace the registry call; record what the route asked for."""
    seen: list[tuple[str, date | None]] = []

    async def fake_verify(registry_number, *, exam_date=None):
        seen.append((registry_number, exam_date))
        if registry_number == "0000000000":
            return nrcme.MedicalExaminerVerification(
                registry_number=registry_number,
                found=False,
                checked_at=datetime.now(UTC),
            )
        return _found(exam_date)

    monkeypatch.setattr(nrcme_service, "verify_examiner", fake_verify)
    return seen


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(name="NRCME Co", usdot_number=usdot)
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


def _url(carrier: Client, nr: str = NR) -> str:
    return f"/api/v1/carriers/{carrier.id}/medical-examiners/{nr}"


class TestMedicalExaminerAccess:
    async def test_unauthenticated_returns_401(
        self, client: AsyncClient, db: AsyncSession, calls
    ):
        carrier = await _carrier(db, "8460001")
        response = await client.get(_url(carrier))
        assert response.status_code == 401
        assert calls == []

    async def test_non_member_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_token: str,
        calls,
    ):
        carrier = await _carrier(db, "8460002")
        await give_carrier_access(db, admin_user, carrier)
        response = await client.get(
            _url(carrier), headers={"Authorization": f"Bearer {test_token}"}
        )
        assert response.status_code in (403, 404)
        assert calls == []

    @pytest.mark.parametrize("role", ["fleet_manager", "viewer"])
    async def test_role_without_documents_upload_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
        calls,
        role: str,
    ):
        carrier = await _carrier(db, f"84600{len(role):02d}")
        await give_carrier_access(db, admin_user, carrier)
        await _join_as(db, test_user, carrier, role=role, actor=admin_user)
        response = await client.get(
            _url(carrier), headers={"Authorization": f"Bearer {test_token}"}
        )
        assert response.status_code == 403
        assert calls == []

    @pytest.mark.parametrize("role", ["recruiter", "driver_ops", "carrier_admin"])
    async def test_document_uploaders_are_answered(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
        calls,
        role: str,
    ):
        carrier = await _carrier(db, f"84601{len(role):02d}")
        await give_carrier_access(db, admin_user, carrier)
        await _join_as(db, test_user, carrier, role=role, actor=admin_user)
        response = await client.get(
            _url(carrier), headers={"Authorization": f"Bearer {test_token}"}
        )
        assert response.status_code == 200, response.text


class TestMedicalExaminerLookup:
    async def test_found_with_exam_date(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token, calls
    ):
        carrier = await _carrier(db, "8460201")
        await give_carrier_access(db, admin_user, carrier)
        response = await client.get(
            _url(carrier),
            params={"exam_date": "2024-06-01"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert calls == [(NR, date(2024, 6, 1))]
        assert body["registry_number"] == NR
        assert body["found"] is True
        assert body["certified_on_date"] is True
        assert body["checked_at"]
        examiner = body["examiner"]
        assert examiner["full_name"] == "Micheal Ray"
        assert examiner["status"] == "removed"
        assert examiner["is_certified"] is False
        assert examiner["certification_date"] == "2015-11-27"
        assert examiner["all_removal_dates"] == ["2024-02-27", "2026-09-02"]
        assert examiner["reinstated_dates"] == ["2024-03-07"]

    async def test_without_exam_date(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token, calls
    ):
        carrier = await _carrier(db, "8460202")
        await give_carrier_access(db, admin_user, carrier)
        response = await client.get(
            _url(carrier), headers={"Authorization": f"Bearer {admin_token}"}
        )
        assert response.status_code == 200
        assert response.json()["certified_on_date"] is None
        assert calls == [(NR, None)]

    async def test_not_found_shape(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token, calls
    ):
        carrier = await _carrier(db, "8460203")
        await give_carrier_access(db, admin_user, carrier)
        response = await client.get(
            _url(carrier, "0000000000"),
            params={"exam_date": "2024-06-01"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["found"] is False
        assert body["examiner"] is None
        assert body["certified_on_date"] is None
        assert body["registry_number"] == "0000000000"

    @pytest.mark.parametrize("bad", ["12345", "12345678901", "16232498ab"])
    async def test_bad_registry_number_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user,
        admin_token,
        calls,
        bad: str,
    ):
        carrier = await _carrier(db, "8460204")
        await give_carrier_access(db, admin_user, carrier)
        response = await client.get(
            _url(carrier, bad), headers={"Authorization": f"Bearer {admin_token}"}
        )
        assert response.status_code == 422
        assert calls == []

    async def test_bad_exam_date_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user, admin_token, calls
    ):
        carrier = await _carrier(db, "8460205")
        await give_carrier_access(db, admin_user, carrier)
        response = await client.get(
            _url(carrier),
            params={"exam_date": "06/01/2024"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422
        assert calls == []


class TestMedicalExaminerRegistryFailures:
    @pytest.mark.parametrize(
        "error", [nrcme.NrcmeAuthError, nrcme.NrcmeUnavailableError]
    )
    async def test_registry_failure_returns_502_with_safe_detail(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user,
        admin_token,
        monkeypatch,
        error,
    ):
        async def failing(registry_number, *, exam_date=None):
            raise error(detail="CapSolver ERROR_KEY_DENIED_ACCESS")

        monkeypatch.setattr(nrcme_service, "verify_examiner", failing)
        carrier = await _carrier(db, "8460301")
        await give_carrier_access(db, admin_user, carrier)
        response = await client.get(
            _url(carrier), headers={"Authorization": f"Bearer {admin_token}"}
        )
        assert response.status_code == 502
        detail = response.json()["detail"]
        assert detail == error.default_message
        assert "CapSolver" not in detail


class TestNrcmeClientFactory:
    async def test_uses_settings_key_and_process_store_without_redis(
        self, test_settings, monkeypatch
    ):
        from pydantic import SecretStr

        monkeypatch.setattr(test_settings, "REDIS_URL", "")
        monkeypatch.setattr(test_settings, "CAPSOLVER_API_KEY", SecretStr(" CAP-x "))
        monkeypatch.setattr(nrcme_service, "get_settings", lambda: test_settings)
        async with nrcme_service.nrcme_client() as client:
            assert client._capsolver_api_key == "CAP-x"
            assert client._store is nrcme_service._PROCESS_TOKEN_STORE
