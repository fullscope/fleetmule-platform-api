"""Acknowledging inspections that will stay unlinked.

POST /api/v1/carriers/{client_id}/compliance/inspections/link-acknowledgements
POST /api/v1/carriers/{client_id}/compliance/inspections/link-acknowledgements/clear

An acknowledged inspection leaves the web app's "not yet linked" warning; the
list reads it from ``InspectionRead.link_acknowledged_at``.
"""

from datetime import UTC, date, datetime, timedelta
from unittest.mock import patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.fmcsa import FmcsaInspection
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.v1.endpoints import compliance as compliance_endpoints
from src.core.security import create_access_token
from src.schemas.compliance import InspectionLinkAcknowledgement
from tests.conftest import give_carrier_access, requires_inspection_link_ack_core

_BASE = "/api/v1/carriers/{cid}/compliance/inspections"


def _ack_url(carrier: Client, clear: bool = False) -> str:
    url = _BASE.format(cid=carrier.id) + "/link-acknowledgements"
    return url + "/clear" if clear else url


def _auth(user: User) -> dict[str, str]:
    token = create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
    )
    return {"Authorization": f"Bearer {token}"}


async def _carrier(db: AsyncSession, usdot: str = "4400001") -> Client:
    carrier = Client(name="DT National", usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _inspection(
    db: AsyncSession, carrier: Client, report: str, **kw
) -> FmcsaInspection:
    insp = FmcsaInspection(
        client_id=carrier.id,
        carrier_usdot=carrier.usdot_number,
        report_number=report,
        inspection_date=date(2025, 3, 1),
        **kw,
    )
    await insp.save(db)
    return insp


async def _member(db: AsyncSession, carrier: Client, role_name: str) -> User:
    """A user holding the seeded *role_name* on *carrier*, and nothing else."""
    user = User(
        email=f"{role_name}-inspack@example.test",
        first_name=role_name,
        last_name="Member",
        is_active=True,
    )
    await user.save(db)
    role = (
        await db.exec(
            select(CarrierRole).where(
                CarrierRole.name == role_name, CarrierRole.carrier_id.is_(None)
            )
        )
    ).one()
    await UserCarrierRole(
        user_id=user.id, carrier_id=carrier.id, carrier_role_id=role.id
    ).save(db)
    return user


@requires_inspection_link_ack_core
class TestAcknowledgeInspectionLinks:
    @pytest.mark.asyncio
    async def test_acknowledging_shows_on_the_inspection_list(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        old = await _inspection(db, carrier, "NEL1006015")
        new = await _inspection(db, carrier, "PSC1412092")
        headers = {"Authorization": f"Bearer {admin_token}"}

        response = await client.post(
            _ack_url(carrier), json={"inspection_ids": [old.id]}, headers=headers
        )

        assert response.status_code == 200
        assert response.json() == {"inspection_ids": [old.id], "acknowledged": True}
        listed = await client.get(_BASE.format(cid=carrier.id), headers=headers)
        by_id = {row["id"]: row for row in listed.json()}
        assert by_id[old.id]["link_acknowledged_at"] is not None
        assert by_id[new.id]["link_acknowledged_at"] is None
        await db.refresh(old)
        assert old.link_acknowledged_by_user_id == admin_user.id

    @pytest.mark.asyncio
    async def test_clearing_undoes_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        insp = await _inspection(
            db,
            carrier,
            "4371000271",
            link_acknowledged_at=datetime.now(UTC),
            link_acknowledged_by_user_id=admin_user.id,
        )

        response = await client.post(
            _ack_url(carrier, clear=True),
            json={"inspection_ids": [insp.id]},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["acknowledged"] is False
        await db.refresh(insp)
        assert insp.link_acknowledged_at is None
        assert insp.link_acknowledged_by_user_id is None

    @pytest.mark.asyncio
    async def test_another_carriers_inspection_is_404_and_nothing_changes(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        other = await _carrier(db, usdot="4400002")
        await give_carrier_access(db, admin_user, other)
        mine = await _inspection(db, carrier, "MINE-1")
        theirs = await _inspection(db, other, "THEIRS-1")

        response = await client.post(
            _ack_url(carrier),
            json={"inspection_ids": [mine.id, theirs.id]},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404
        await db.refresh(mine)
        await db.refresh(theirs)
        assert mine.link_acknowledged_at is None
        assert theirs.link_acknowledged_at is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("clear", [False, True])
    async def test_a_viewer_is_refused(
        self, client: AsyncClient, db: AsyncSession, clear: bool
    ):
        carrier = await _carrier(db)
        viewer = await _member(db, carrier, "viewer")
        insp = await _inspection(db, carrier, "VIEW-1")

        response = await client.post(
            _ack_url(carrier, clear=clear),
            json={"inspection_ids": [insp.id]},
            headers=_auth(viewer),
        )

        assert response.status_code == 403
        await db.refresh(insp)
        assert insp.link_acknowledged_at is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("ids", [[], list(range(1, 2002))])
    async def test_no_ids_or_too_many_is_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token,
        ids: list[int],
    ):
        carrier = await _carrier(db)
        await give_carrier_access(db, admin_user, carrier)

        response = await client.post(
            _ack_url(carrier),
            json={"inspection_ids": ids},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422


class TestBeforeThePinCarriesIt:
    @pytest.mark.asyncio
    async def test_the_routes_answer_503(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token
    ):
        carrier = await _carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        insp = await _inspection(db, carrier, "PIN-1")

        with patch.object(compliance_endpoints, "INSPECTION_LINK_ACK_IN_CORE", False):
            for clear in (False, True):
                response = await client.post(
                    _ack_url(carrier, clear=clear),
                    json={"inspection_ids": [insp.id]},
                    headers={"Authorization": f"Bearer {admin_token}"},
                )
                assert response.status_code == 503


@requires_inspection_link_ack_core
class TestTheAcknowledgementSurvivesTheRequest:
    """``get_db`` never commits, and the shared ``db`` fixture reads flushed
    rows as saved, so this runs the route on its own session closed without
    commit — exactly as ``get_db`` closes it — and reads back from a fresh one.
    """

    @pytest.fixture
    async def engine(self, tmp_path):
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'ack.db'}")
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        yield engine
        await engine.dispose()

    @pytest.mark.asyncio
    async def test_acknowledging_is_committed(self, engine):
        async with AsyncSession(engine, expire_on_commit=False) as db:
            carrier = await _carrier(db)
            user = User(
                email="acker@example.test",
                first_name="Ack",
                last_name="User",
                is_active=True,
            )
            await user.save(db)
            insp = await _inspection(db, carrier, "SURVIVE-1")
            carrier_id, user_id, insp_id = carrier.id, user.id, insp.id

        async with AsyncSession(engine, expire_on_commit=False) as db:
            await compliance_endpoints.acknowledge_inspection_links(
                body=InspectionLinkAcknowledgement(inspection_ids=[insp_id]),
                db=db,
                current_user=await db.get(User, user_id),
                client=await db.get(Client, carrier_id),
            )

        async with AsyncSession(engine) as db:
            saved = await db.get(FmcsaInspection, insp_id)
            assert saved.link_acknowledged_at is not None
            assert saved.link_acknowledged_by_user_id == user_id
