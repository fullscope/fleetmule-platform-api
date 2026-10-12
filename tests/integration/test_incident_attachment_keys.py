"""Integration tests for incident attachment storage keys.

``incident_attachments.s3_key`` is unique, and the key used to be built from the
filename alone. Phone photos all arrive as ``photo.jpg``, so the second upload to
an incident overwrote the first object in storage and then failed the insert
with a 500. Each upload now gets its own key.
"""

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.incident import Incident, IncidentAttachment
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession


@pytest.fixture
def s3():
    svc = MagicMock()
    svc.upload_file.return_value = True
    svc.get_presigned_download_url.return_value = None
    svc.generate_presigned_url.return_value = {"url": "https://s3.test", "fields": {}}
    with patch("src.api.v1.endpoints.incidents.get_s3_service", return_value=svc):
        yield svc


async def _setup(db: AsyncSession, user: User) -> tuple[Client, Incident]:
    carrier = Client(name="Attachment Carrier", usdot_number="INCATT1")
    await carrier.save(db)
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    inc = Incident(
        client_id=carrier.id,
        incident_number="File 1",
        incident_datetime=datetime(2025, 1, 1, tzinfo=UTC),
    )
    await inc.save(db)
    return carrier, inc


class TestAttachmentKeys:
    @pytest.mark.asyncio
    async def test_same_filename_uploaded_twice_gets_distinct_keys(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        s3: MagicMock,
    ):
        carrier, inc = await _setup(db, admin_user)
        url = f"/api/v1/carriers/{carrier.id}/compliance/incidents/{inc.id}/attachments"
        headers = {"Authorization": f"Bearer {admin_token}"}

        for body in (b"first", b"second"):
            resp = await client.post(
                url,
                files={"file": ("photo.jpg", body, "image/jpeg")},
                headers=headers,
            )
            assert resp.status_code == 201, resp.text

        keys = [c.kwargs["object_name"] for c in s3.upload_file.call_args_list]
        assert len(keys) == 2 and keys[0] != keys[1]
        assert all(k.endswith("/photo.jpg") for k in keys)

        rows = (
            (
                await db.execute(
                    select(IncidentAttachment).where(
                        IncidentAttachment.incident_id == inc.id
                    )
                )
            )
            .scalars()
            .all()
        )
        assert sorted(r.s3_key for r in rows) == sorted(keys)
        assert all(r.filename == "photo.jpg" for r in rows)

    @pytest.mark.asyncio
    async def test_presign_returns_distinct_keys_for_same_filename(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        s3: MagicMock,
    ):
        carrier, inc = await _setup(db, admin_user)
        url = (
            f"/api/v1/carriers/{carrier.id}/compliance/incidents/"
            f"{inc.id}/attachments/presign"
        )
        keys = set()
        for _ in range(2):
            resp = await client.post(
                url,
                json={"filename": "photo.jpg", "content_type": "image/jpeg"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )
            assert resp.status_code == 200, resp.text
            keys.add(resp.json()["s3_key"])
        assert len(keys) == 2
