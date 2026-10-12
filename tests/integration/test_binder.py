"""Integration tests for the truck-binder endpoints.

Two halves, and the second is the one that matters most:

* the carrier-facing surface — compose, share, revoke, readiness, settings —
  including the RBAC gates on each.
* the **public** surface, where the token is the only credential. Those tests
  assert what an anonymous caller cannot do: read an expired or revoked link,
  reach a file the snapshot never froze, or tell any of those failures apart.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.binder import BinderShareLink
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.driver import (
    AssignmentRole,
    AssignmentStatus,
    Driver,
    Vehicle,
    VehicleAssignment,
)
from fleetmule_core.models.notification import NotificationType, UserNotification
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from fleetmule_core.schemas.truck_binder import SETTINGS_KEY
from fleetmule_core.services.binder import BinderSlot
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token
from src.middleware.logging_middleware import access_logger
from src.services import binder_service
from tests.conftest import requires_b7_binder_core

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _s3_stub(*, stored: bool = True) -> MagicMock:
    """A stand-in for the S3 service the binder render path reaches for.

    ``download_file`` answers ``None`` — nothing in the PDF cache and no
    document bytes in the bucket — which is the state these tests actually set
    up, since ``_make_doc`` writes rows and not objects.
    """
    stub = MagicMock()
    stub.upload_file.return_value = stored
    stub.object_exists.return_value = False
    stub.download_file.return_value = None
    return stub


@contextmanager
def _mock_binder_storage(*, stored: bool = True):
    """Patch the symbol the *storage layer* resolves, not the endpoint's.

    ``ensure_binder_pdf_stored``, ``store_share_qr`` and ``store_qr_card`` look
    ``get_s3_service`` up in ``fleetmule_core.services.binder.storage``, so
    patching ``src.api.v1.endpoints.binder.get_s3_service`` leaves them on the
    live client. That distinction is not cosmetic: ``S3Service.__init__``
    head-buckets on construction, so an unpatched delivery or QR-card call is a
    real AWS round trip — green on a laptop with credentials in ``.env`` and a
    ``NoCredentialsError`` 500 in CI without them.

    ``stored=False`` makes ``upload_file`` report a rejected write, which is how
    the ``None``-key branch is reached without inventing an exception.
    """
    stub = _s3_stub(stored=stored)
    with patch(
        "fleetmule_core.services.binder.storage.get_s3_service", return_value=stub
    ):
        yield stub


async def _make_carrier(db: AsyncSession, user: User, usdot: str) -> Client:
    carrier = Client(
        name="Binder Test Carrier",
        usdot_number=usdot,
        mc_number="MC-100200",
        driver_count=0,
        vehicle_count=0,
        settings={
            "required_documents": {
                "truck": ["Lease agreement", "IRP apportioned registration cab card"],
                "trailer": ["Annual vehicle inspection certificate"],
                "carrier": ["FMCSA operating authority (MC and USDOT)"],
            }
        },
    )
    await carrier.save(db)
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _make_vehicle(
    db: AsyncSession, client_id: int, unit: str, *, vtype: str = "tractor"
) -> Vehicle:
    v = Vehicle(
        client_id=client_id,
        unit_number=unit,
        type=vtype,
        status="active",
        vin=f"VIN{unit}",
        license_plate=f"PL{unit}",
        license_plate_state="IL",
    )
    await v.save(db)
    return v


async def _make_doc(
    db: AsyncSession,
    *,
    client_id: int,
    entity_type: EntityType,
    entity_id: int,
    document_type: str,
    expiry: datetime | None = None,
    status: DocumentStatus = DocumentStatus.valid,
) -> EntityDocument:
    doc = EntityDocument(
        client_id=client_id,
        entity_type=entity_type,
        entity_id=entity_id,
        document_type=document_type,
        status=status,
        expiry_date=expiry,
    )
    await doc.save(db)
    await EntityDocumentFile(
        document_id=doc.id,
        s3_key=f"docs/{doc.id}.pdf",
        filename=f"{document_type}.pdf",
        mime_type="application/pdf",
        size_bytes=512,
        is_primary=True,
    ).save(db)
    await db.refresh(doc)
    return doc


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _user_with_role(
    db: AsyncSession, carrier: Client, role: str, email: str, actor: User
) -> tuple[User, str]:
    """A user holding exactly one carrier role — for the permission gates.

    ``assign_carrier_role`` gates on the *actor* holding ``members.assign_role``,
    so the carrier's owner does the assigning.
    """
    user = User(
        email=email,
        first_name="Role",
        last_name="Tester",
        hashed_password="x",
        is_active=True,
        role=SystemRoleEnum.manager,
    )
    await user.save(db)
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name=role, actor=actor
    )
    return user, create_access_token(subject=str(user.id))


# ---------------------------------------------------------------------------
# Composition endpoint
# ---------------------------------------------------------------------------


class TestGetVehicleBinder:
    @pytest.mark.asyncio
    async def test_composes_sections_and_gaps(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000001")
        tractor = await _make_vehicle(db, carrier.id, "7943")
        await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=tractor.id,
            document_type="Lease agreement",
            expiry=datetime.now(UTC) + timedelta(days=400),
        )

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}",
            headers=_auth(admin_token),
        )
        assert r.status_code == 200, r.text
        body = r.json()

        assert body["identity"]["unit_number"] == "7943"
        assert body["identity"]["usdot_number"] == "BD000001"
        assert body["document_count"] == 1
        assert body["status"] == "gaps"
        # IRP (truck) and the operating authority (carrier) are both absent.
        assert {g["display_name"] for g in body["gaps"]} == {
            "IRP apportioned registration cab card",
            "FMCSA operating authority (MC and USDOT)",
        }
        assert [s["layer"] for s in body["sections"]] == ["truck", "carrier"]

    @pytest.mark.asyncio
    async def test_trailer_is_rejected_with_an_explanation(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000002")
        trailer = await _make_vehicle(db, carrier.id, "T1", vtype="trailer")

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{trailer.id}",
            headers=_auth(admin_token),
        )
        assert r.status_code == 400
        assert "trailer" in r.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_other_carriers_vehicle_is_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _make_carrier(db, admin_user, "BD000003")
        other_owner = User(
            email="other-owner@example.com",
            first_name="Other",
            last_name="Owner",
            hashed_password="x",
            is_active=True,
            role=SystemRoleEnum.manager,
        )
        await other_owner.save(db)
        theirs = await _make_carrier(db, other_owner, "BD000004")
        their_truck = await _make_vehicle(db, theirs.id, "X1")

        r = await client.get(
            f"/api/v1/carriers/{mine.id}/binder/vehicles/{their_truck.id}",
            headers=_auth(admin_token),
        )
        assert r.status_code == 404

    @pytest.mark.asyncio
    async def test_requires_binder_view(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, admin_user, "BD000005")
        tractor = await _make_vehicle(db, carrier.id, "7943")
        # recruiter holds no binder.* permission.
        _, token = await _user_with_role(
            db, carrier, "recruiter", "recruiter-binder@example.com", admin_user
        )

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}",
            headers=_auth(token),
        )
        assert r.status_code == 403


# ---------------------------------------------------------------------------
# Share links
# ---------------------------------------------------------------------------


class TestShareLinks:
    @pytest.mark.asyncio
    async def test_create_returns_a_live_url(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000010")
        tractor = await _make_vehicle(db, carrier.id, "7943")

        r = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/share",
            headers=_auth(admin_token),
            json={},
        )
        assert r.status_code == 201, r.text
        body = r.json()

        assert body["is_live"] is True
        assert body["view_count"] == 0
        assert body["token"] in body["url"]
        assert body["url"].endswith(f"/binder/{body['token']}")
        assert len(body["token"]) >= 43
        assert body["unit_number"] == "7943"

    @pytest.mark.asyncio
    async def test_fleet_manager_can_share_but_recruiter_cannot(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, admin_user, "BD000011")
        tractor = await _make_vehicle(db, carrier.id, "7943")

        _, fm_token = await _user_with_role(
            db, carrier, "fleet_manager", "fm-binder@example.com", admin_user
        )
        _, rec_token = await _user_with_role(
            db, carrier, "recruiter", "rec-share@example.com", admin_user
        )

        url = f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/share"
        assert (
            await client.post(url, headers=_auth(fm_token), json={})
        ).status_code == 201
        assert (
            await client.post(url, headers=_auth(rec_token), json={})
        ).status_code == 403

    @pytest.mark.asyncio
    async def test_revoke_makes_the_link_dead(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000012")
        tractor = await _make_vehicle(db, carrier.id, "7943")

        created = (
            await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/share",
                headers=_auth(admin_token),
                json={},
            )
        ).json()

        r = await client.delete(
            f"/api/v1/carriers/{carrier.id}/binder/shares/{created['id']}",
            headers=_auth(admin_token),
        )
        assert r.status_code == 200
        assert r.json()["is_live"] is False
        assert r.json()["revoked_at"] is not None

        # And the public surface stops answering.
        public = await client.get(f"/api/v1/public/binder/{created['token']}")
        assert public.status_code == 404

    @pytest.mark.asyncio
    async def test_driver_ops_cannot_revoke(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """driver_ops can hand out a binder but not kill a live link."""
        carrier = await _make_carrier(db, admin_user, "BD000013")
        tractor = await _make_vehicle(db, carrier.id, "7943")
        _, do_token = await _user_with_role(
            db, carrier, "driver_ops", "do-binder@example.com", admin_user
        )

        created = (
            await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/share",
                headers=_auth(do_token),
                json={},
            )
        ).json()
        assert created["is_live"] is True

        r = await client.delete(
            f"/api/v1/carriers/{carrier.id}/binder/shares/{created['id']}",
            headers=_auth(do_token),
        )
        assert r.status_code == 403

    @pytest.mark.asyncio
    async def test_cannot_revoke_another_carriers_link(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        mine = await _make_carrier(db, admin_user, "BD000014")
        other_owner = User(
            email="other2@example.com",
            first_name="O",
            last_name="O",
            hashed_password="x",
            is_active=True,
            role=SystemRoleEnum.manager,
        )
        await other_owner.save(db)
        theirs = await _make_carrier(db, other_owner, "BD000015")
        their_truck = await _make_vehicle(db, theirs.id, "X9")

        link = BinderShareLink(
            token="a" * 44,
            client_id=theirs.id,
            vehicle_id=their_truck.id,
            expires_at=datetime.now(UTC) + timedelta(hours=72),
            snapshot={},
            fingerprint="f" * 64,
        )
        await link.save(db)

        r = await client.delete(
            f"/api/v1/carriers/{mine.id}/binder/shares/{link.id}",
            headers=_auth(admin_token),
        )
        assert r.status_code == 404

    @pytest.mark.asyncio
    async def test_share_detail_carries_the_view_audit(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000016")
        tractor = await _make_vehicle(db, carrier.id, "7943")
        created = (
            await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/share",
                headers=_auth(admin_token),
                json={},
            )
        ).json()

        # An anonymous open, as an inspector would.
        await client.get(f"/api/v1/public/binder/{created['token']}")

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/shares/{created['id']}",
            headers=_auth(admin_token),
        )
        assert r.status_code == 200
        body = r.json()
        assert body["view_count"] == 1
        assert len(body["views"]) == 1
        assert body["views"][0]["surface"] == "index"


# ---------------------------------------------------------------------------
# The public inspector surface
# ---------------------------------------------------------------------------


class TestPublicBinder:
    async def _share(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        token: str,
        usdot: str,
    ) -> tuple[Client, Vehicle, dict]:
        carrier = await _make_carrier(db, admin_user, usdot)
        tractor = await _make_vehicle(db, carrier.id, "7943")
        await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=tractor.id,
            document_type="Lease agreement",
            status=DocumentStatus.pending_review,
        )
        created = (
            await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/share",
                headers=_auth(token),
                json={},
            )
        ).json()
        return carrier, tractor, created

    @pytest.mark.asyncio
    async def test_anonymous_read_works_and_hides_review_state(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """An inspector needs no login — and is not shown Fleetmule workflow state."""
        _, _, share = await self._share(client, db, admin_user, admin_token, "BD000020")

        r = await client.get(f"/api/v1/public/binder/{share['token']}")
        assert r.status_code == 200, r.text
        body = r.json()

        assert body["identity"]["unit_number"] == "7943"
        assert "watermark" in body
        # The carrier leads the footer and we are the tail of it — the page an
        # officer reads is the carrier's record, not a vendor's printout.
        assert "Compliance Records" in body["watermark"]
        assert body["watermark"].endswith("Prepared with Fleetmule")
        assert "Generated by Fleetmule" not in body["watermark"]

        documents = [d for s in body["sections"] for d in s["documents"]]
        assert documents, "the pending_review lease should still be shown"
        assert all("is_pending_review" not in d for d in documents)

    @pytest.mark.asyncio
    async def test_gaps_are_withheld_from_the_inspector(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The officer gets a document index, not a list of the carrier's misses.

        The carrier is still told — the manager route below reports the same
        binder's gaps in full, and the driver portal shows them. What changes is
        who the page announces them to.
        """
        carrier, tractor, share = await self._share(
            client, db, admin_user, admin_token, "BD000026"
        )

        public = (await client.get(f"/api/v1/public/binder/{share['token']}")).json()
        assert "gaps" not in public
        assert "gap_count" not in public
        assert "status" not in public, (
            "a binder that grades itself 'complete' with gaps withheld is worse "
            "than one that declines to grade itself"
        )
        assert all("gaps" not in section for section in public["sections"])

        # Same unit, manager surface: the gaps are all there.
        managed = (
            await client.get(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}",
                headers=_auth(admin_token),
            )
        ).json()
        assert managed["gap_count"] > 0
        assert managed["status"] == "gaps"

    @pytest.mark.asyncio
    async def test_a_document_may_be_framed_by_the_inspector_page_and_nobody_else(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """The card previews each document in an iframe pointed at this route.

        A blanket ``X-Frame-Options: DENY`` blocked that, so the previews came
        up blank and the officer was left tapping through to raw files. The
        policy has to name the web app's origin, which only CSP can express.
        """
        _, _, share = await self._share(client, db, admin_user, admin_token, "BD000027")
        body = (await client.get(f"/api/v1/public/binder/{share['token']}")).json()
        doc = [d for s in body["sections"] for d in s["documents"]][0]

        async def _bytes(_file):
            return b"%PDF-1.4 stub"

        monkeypatch.setattr(binder_service, "fetch_document_file", _bytes)

        r = await client.get(
            f"/api/v1/public/binder/{share['token']}"
            f"/documents/{doc['document_id']}/files/{doc['files'][0]['file_id']}"
        )
        assert r.status_code == 200, r.text

        csp = r.headers["content-security-policy"]
        assert "frame-ancestors" in csp
        assert "'self'" in csp
        # Named origins only. A binder document embeddable by any site is a
        # clickjacking target.
        assert "*" not in csp

        # The blanket DENY must be gone, not merely accompanied — a header that
        # only works because clients disregard it is not a policy.
        assert "x-frame-options" not in r.headers

        # The rest of the hardening is untouched.
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["cache-control"] == "private, no-store"

    @pytest.mark.asyncio
    async def test_the_share_token_is_kept_out_of_the_access_log(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The path is a live credential. Logging it verbatim stores a working link."""
        _, _, share = await self._share(client, db, admin_user, admin_token, "BD000028")

        logged: list[dict] = []

        def _capture(_event, **kw):
            logged.append(kw)

        with patch.object(access_logger, "info", _capture):
            r = await client.get(f"/api/v1/public/binder/{share['token']}")
        assert r.status_code == 200

        paths = [entry.get("path", "") for entry in logged]
        assert paths, "the request should have been access-logged"
        assert all(share["token"] not in p for p in paths)
        assert any(p == "/api/v1/public/binder/<redacted>" for p in paths), paths

    @pytest.mark.asyncio
    async def test_unknown_expired_and_revoked_are_indistinguishable(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Three different failures, one answer — the token space stays opaque."""
        carrier, tractor, share = await self._share(
            client, db, admin_user, admin_token, "BD000021"
        )

        unknown = await client.get("/api/v1/public/binder/definitely-not-a-token")

        expired_link = BinderShareLink(
            token="e" * 44,
            client_id=carrier.id,
            vehicle_id=tractor.id,
            expires_at=datetime.now(UTC) - timedelta(hours=1),
            snapshot={},
            fingerprint="f" * 64,
        )
        await expired_link.save(db)
        expired = await client.get(f"/api/v1/public/binder/{expired_link.token}")

        await client.delete(
            f"/api/v1/carriers/{carrier.id}/binder/shares/{share['id']}",
            headers=_auth(admin_token),
        )
        revoked = await client.get(f"/api/v1/public/binder/{share['token']}")

        assert unknown.status_code == expired.status_code == revoked.status_code == 404
        assert (
            unknown.json()["detail"]
            == expired.json()["detail"]
            == revoked.json()["detail"]
        )

    @pytest.mark.asyncio
    async def test_a_file_outside_the_snapshot_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The token cannot be walked sideways into another document."""
        carrier, tractor, share = await self._share(
            client, db, admin_user, admin_token, "BD000022"
        )

        # A document that exists for this carrier but was filed AFTER the
        # snapshot was frozen — so the link must not reach it.
        later = await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=tractor.id,
            document_type="IRP apportioned registration cab card",
        )
        later_file = (
            await db.exec(
                select(EntityDocumentFile).where(
                    EntityDocumentFile.document_id == later.id
                )
            )
        ).first()

        r = await client.get(
            f"/api/v1/public/binder/{share['token']}"
            f"/documents/{later.id}/files/{later_file.id}"
        )
        assert r.status_code == 404

    @pytest.mark.asyncio
    async def test_snapshot_does_not_follow_later_document_changes(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """What the inspector sees is what the driver showed."""
        carrier, tractor, share = await self._share(
            client, db, admin_user, admin_token, "BD000023"
        )
        before = (await client.get(f"/api/v1/public/binder/{share['token']}")).json()

        await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=tractor.id,
            document_type="IRP apportioned registration cab card",
        )

        after = (await client.get(f"/api/v1/public/binder/{share['token']}")).json()
        assert after["document_count"] == before["document_count"]
        assert after["fingerprint"] == before["fingerprint"]

    @pytest.mark.asyncio
    async def test_qr_is_served_without_recording_a_view(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Rendering the driver's own QR is not an inspector opening the binder."""
        carrier, _, share = await self._share(
            client, db, admin_user, admin_token, "BD000024"
        )

        r = await client.get(f"/api/v1/public/binder/{share['token']}/qr.png")
        assert r.status_code == 200
        assert r.headers["content-type"] == "image/png"
        assert r.content.startswith(b"\x89PNG")

        detail = (
            await client.get(
                f"/api/v1/carriers/{carrier.id}/binder/shares/{share['id']}",
                headers=_auth(admin_token),
            )
        ).json()
        assert detail["view_count"] == 0


# ---------------------------------------------------------------------------
# Readiness
# ---------------------------------------------------------------------------


class TestReadiness:
    @pytest.mark.asyncio
    async def test_counts_and_orders_by_severity(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000030")
        good = await _make_vehicle(db, carrier.id, "1001")
        await _make_vehicle(db, carrier.id, "1002")  # nothing on file

        far = datetime.now(UTC) + timedelta(days=400)
        await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.carrier,
            entity_id=carrier.id,
            document_type="FMCSA operating authority (MC and USDOT)",
            expiry=far,
        )
        for doc_type in ("Lease agreement", "IRP apportioned registration cab card"):
            await _make_doc(
                db,
                client_id=carrier.id,
                entity_type=EntityType.vehicle,
                entity_id=good.id,
                document_type=doc_type,
                expiry=far,
            )

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/readiness",
            headers=_auth(admin_token),
        )
        assert r.status_code == 200, r.text
        body = r.json()

        assert body["total"] == 2
        assert body["complete"] == 1
        assert body["gaps"] == 1
        # Worst first.
        assert body["vehicles"][0]["unit_number"] == "1002"
        assert body["vehicles"][0]["status"] == "gaps"

    @pytest.mark.asyncio
    async def test_status_filter(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000031")
        await _make_vehicle(db, carrier.id, "2001")

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/readiness?status=complete",
            headers=_auth(admin_token),
        )
        assert r.status_code == 200
        assert r.json()["vehicles"] == []

        bad = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/readiness?status=nonsense",
            headers=_auth(admin_token),
        )
        assert bad.status_code == 422

    @pytest.mark.asyncio
    async def test_document_type_filter_keeps_only_that_gap(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000032")
        good = await _make_vehicle(db, carrier.id, "3001")
        await _make_vehicle(db, carrier.id, "3002")  # nothing on file
        await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=good.id,
            document_type="Lease agreement",
            expiry=datetime.now(UTC) + timedelta(days=400),
        )

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/readiness",
            params={"document_type": "Lease agreement"},
            headers=_auth(admin_token),
        )
        assert r.status_code == 200, r.text
        body = r.json()
        # Only the truck missing the lease remains, with that one gap.
        assert [v["unit_number"] for v in body["vehicles"]] == ["3002"]
        assert [g["document_type"] for g in body["vehicles"][0]["gaps"]] == [
            "Lease agreement"
        ]
        assert body["total"] == 1
        assert body["gaps"] == 1

    @pytest.mark.asyncio
    async def test_unknown_document_type_returns_422_listing_types(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000033")
        await _make_vehicle(db, carrier.id, "3101")

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/readiness",
            params={"document_type": "Definitely not a type"},
            headers=_auth(admin_token),
        )
        assert r.status_code == 422
        assert "Configured types:" in r.json()["detail"]

    @pytest.mark.asyncio
    async def test_status_filter_totals_describe_returned_rows(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000034")
        await _make_vehicle(db, carrier.id, "3201")
        await _make_vehicle(db, carrier.id, "3202")

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/readiness",
            params={"status": "gaps"},
            headers=_auth(admin_token),
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["total"] == len(body["vehicles"]) == 2
        assert body["gaps"] == 2
        assert body["complete"] == 0

        none = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/readiness",
            params={"status": "complete"},
            headers=_auth(admin_token),
        )
        assert none.json()["total"] == 0
        assert none.json()["gaps"] == 0


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


class TestBinderSettings:
    @pytest.mark.asyncio
    async def test_defaults_then_update(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000040")

        got = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/settings",
            headers=_auth(admin_token),
        )
        assert got.status_code == 200
        body = got.json()
        assert body["share_ttl_hours"] == 72
        assert body["include_driver_documents"] is False
        assert body["allow_share_links"] is True

        # A carrier that has never opened the block reads back its whole binder
        # with everything on, not an empty list it would have to populate before
        # it could switch anything off.
        assert body["documents"], "settings should seed the configurable types"
        assert all(rule["enabled"] for rule in body["documents"])
        assert all(rule["is_required"] for rule in body["documents"])
        assert {rule["layer"] for rule in body["documents"]} <= {
            "truck",
            "trailer",
            "carrier",
            "driver",
        }

        assert body["cover_page"] == {
            "enabled": True,
            "has_logo": False,
            "company_name": None,
            "address": None,
            "phone": None,
            "email": None,
            "show_vehicle_details": True,
            "button_label": "Open Binder",
            "compliance_note": None,
        }

        patched = await client.patch(
            f"/api/v1/carriers/{carrier.id}/binder/settings",
            headers=_auth(admin_token),
            json={"share_ttl_hours": 24, "include_driver_documents": True},
        )
        assert patched.status_code == 200
        assert patched.json()["share_ttl_hours"] == 24
        assert patched.json()["include_driver_documents"] is True
        # Untouched field keeps its value.
        assert patched.json()["allow_share_links"] is True

    @pytest.mark.asyncio
    async def test_out_of_range_ttl_is_rejected_on_write(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The write path tells a manager; the read path clamps silently."""
        carrier = await _make_carrier(db, admin_user, "BD000041")

        r = await client.patch(
            f"/api/v1/carriers/{carrier.id}/binder/settings",
            headers=_auth(admin_token),
            json={"share_ttl_hours": 500},
        )
        assert r.status_code == 422
        assert "between 24 and 168" in r.json()["detail"]

    @pytest.mark.asyncio
    async def test_disabling_share_links_blocks_minting(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000042")
        tractor = await _make_vehicle(db, carrier.id, "7943")

        await client.patch(
            f"/api/v1/carriers/{carrier.id}/binder/settings",
            headers=_auth(admin_token),
            json={"allow_share_links": False},
        )

        r = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/share",
            headers=_auth(admin_token),
            json={},
        )
        assert r.status_code == 409

        # The binder itself still composes — only third-party sharing stops.
        assert (
            await client.get(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}",
                headers=_auth(admin_token),
            )
        ).status_code == 200


# ---------------------------------------------------------------------------
# The 3 a.m. flow
# ---------------------------------------------------------------------------


class TestDeliverDriverBinder:
    async def _assign(
        self, db: AsyncSession, carrier: Client, vehicle: Vehicle, name: str
    ) -> Driver:
        driver = Driver(client_id=carrier.id, first_name=name, last_name="Driver")
        await driver.save(db)
        await VehicleAssignment(
            vehicle_id=vehicle.id,
            driver_id=driver.id,
            client_id=carrier.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
        ).save(db)
        return driver

    @pytest.mark.asyncio
    async def test_one_call_returns_binder_share_qr_and_summary(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000050")
        tractor = await _make_vehicle(db, carrier.id, "7943")
        driver = await self._assign(db, carrier, tractor, "Rosa")
        await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=tractor.id,
            document_type="Lease agreement",
        )

        with _mock_binder_storage():
            r = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/drivers/{driver.id}/deliver",
                headers=_auth(admin_token),
            )
        assert r.status_code == 200, r.text
        body = r.json()

        assert body["binder"]["identity"]["unit_number"] == "7943"
        assert body["share"]["is_live"] is True
        assert body["share"]["channel"] == "molly"
        # S3 keys, not URLs — this is what the agent's file-delivery tool
        # accepts, and it refuses anything outside the tenant prefix.
        assert body["pdf_s3_key"].startswith(f"clients/{carrier.id}/")
        assert body["pdf_s3_key"].endswith(".pdf")
        assert body["qr_s3_key"].startswith(f"clients/{carrier.id}/")
        assert body["qr_s3_key"].endswith(".png")
        assert body["pdf_mime"] == "application/pdf"
        assert body["qr_mime"] == "image/png"
        assert body["pdf_filename"].endswith(".pdf")
        assert body["qr_filename"].endswith(".png")
        # Browser routes still returned, for the web UIs.
        assert body["qr_png_url"].endswith("/qr.png")
        assert body["pdf_url"].endswith(f"/vehicles/{tractor.id}/pdf")
        assert "Binder for unit 7943" in body["summary"]
        assert "72 hours" in body["summary"]
        # This binder has gaps, so the driver gets told plainly.
        assert body["gap_notice"] is not None
        assert "fleet manager has been notified" in body["gap_notice"]

    @pytest.mark.asyncio
    async def test_no_gaps_means_no_gap_notice(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000051")
        tractor = await _make_vehicle(db, carrier.id, "7943")
        driver = await self._assign(db, carrier, tractor, "Complete")

        far = datetime.now(UTC) + timedelta(days=400)
        for doc_type in ("Lease agreement", "IRP apportioned registration cab card"):
            await _make_doc(
                db,
                client_id=carrier.id,
                entity_type=EntityType.vehicle,
                entity_id=tractor.id,
                document_type=doc_type,
                expiry=far,
            )
        await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.carrier,
            entity_id=carrier.id,
            document_type="FMCSA operating authority (MC and USDOT)",
            expiry=far,
        )

        with _mock_binder_storage():
            r = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/drivers/{driver.id}/deliver",
                headers=_auth(admin_token),
            )
        assert r.status_code == 200
        assert r.json()["gap_notice"] is None
        assert r.json()["binder"]["status"] == "complete"

    @pytest.mark.asyncio
    async def test_unassigned_driver_gets_a_useful_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000052")
        driver = Driver(client_id=carrier.id, first_name="No", last_name="Truck")
        await driver.save(db)

        r = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/drivers/{driver.id}/deliver",
            headers=_auth(admin_token),
        )
        assert r.status_code == 404
        assert "not currently assigned" in r.json()["detail"]

    @pytest.mark.asyncio
    async def test_multiple_units_asks_which_one(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The disambiguation Molly turns into quick-reply buttons."""
        carrier = await _make_carrier(db, admin_user, "BD000053")
        a = await _make_vehicle(db, carrier.id, "7943")
        b = await _make_vehicle(db, carrier.id, "8055")
        driver = await self._assign(db, carrier, a, "Two")
        await VehicleAssignment(
            vehicle_id=b.id,
            driver_id=driver.id,
            client_id=carrier.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
        ).save(db)

        r = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/drivers/{driver.id}/deliver",
            headers=_auth(admin_token),
        )
        assert r.status_code == 409
        detail = r.json()["detail"]
        assert {v["unit_number"] for v in detail["vehicles"]} == {"7943", "8055"}

        # Naming the unit resolves it.
        with _mock_binder_storage():
            ok = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/drivers/{driver.id}"
                f"/deliver?vehicle_id={b.id}",
                headers=_auth(admin_token),
            )
        assert ok.status_code == 200
        assert ok.json()["binder"]["identity"]["unit_number"] == "8055"

    @pytest.mark.asyncio
    async def test_cannot_deliver_a_unit_the_driver_is_not_on(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000054")
        theirs = await _make_vehicle(db, carrier.id, "7943")
        someone_elses = await _make_vehicle(db, carrier.id, "9999")
        driver = await self._assign(db, carrier, theirs, "Rosa")

        r = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/drivers/{driver.id}"
            f"/deliver?vehicle_id={someone_elses.id}",
            headers=_auth(admin_token),
        )
        assert r.status_code == 404


# ---------------------------------------------------------------------------
# Gap notification + bulk revoke
# ---------------------------------------------------------------------------


class TestGapNotification:
    """The driver is told their fleet manager has been notified.

    These assert the endpoint actually makes that true, rather than the copy
    saying so on its own.
    """

    @pytest.mark.asyncio
    async def test_delivering_a_short_binder_notifies_the_carrier(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000060")
        tractor = await _make_vehicle(db, carrier.id, "7943")

        with _mock_binder_storage():
            r = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/deliver",
                headers=_auth(admin_token),
            )
        assert r.status_code == 200, r.text
        assert r.json()["gap_notice"] is not None

        rows = (
            await db.exec(
                select(UserNotification).where(
                    UserNotification.client_id == carrier.id,
                    UserNotification.type == NotificationType.binder_gaps_found,
                )
            )
        ).all()
        assert len(rows) == 1
        assert "7943" in rows[0].title

    @pytest.mark.asyncio
    async def test_a_complete_binder_notifies_nobody(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000061")
        tractor = await _make_vehicle(db, carrier.id, "7943")

        far = datetime.now(UTC) + timedelta(days=400)
        for doc_type in ("Lease agreement", "IRP apportioned registration cab card"):
            await _make_doc(
                db,
                client_id=carrier.id,
                entity_type=EntityType.vehicle,
                entity_id=tractor.id,
                document_type=doc_type,
                expiry=far,
            )
        await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.carrier,
            entity_id=carrier.id,
            document_type="FMCSA operating authority (MC and USDOT)",
            expiry=far,
        )

        with _mock_binder_storage():
            r = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/deliver",
                headers=_auth(admin_token),
            )
        assert r.status_code == 200
        assert r.json()["gap_notice"] is None

        rows = (
            await db.exec(
                select(UserNotification).where(
                    UserNotification.client_id == carrier.id,
                    UserNotification.type == NotificationType.binder_gaps_found,
                )
            )
        ).all()
        assert rows == []


class TestRevokeAll:
    @pytest.mark.asyncio
    async def test_kills_every_live_link_for_a_unit(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The "a driver lost their phone" button."""
        carrier = await _make_carrier(db, admin_user, "BD000070")
        tractor = await _make_vehicle(db, carrier.id, "7943")
        other = await _make_vehicle(db, carrier.id, "8055")

        tokens = [
            (
                await client.post(
                    f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/share",
                    headers=_auth(admin_token),
                    json={},
                )
            ).json()["token"]
            for _ in range(3)
        ]
        untouched = (
            await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{other.id}/share",
                headers=_auth(admin_token),
                json={},
            )
        ).json()["token"]

        r = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}"
            f"/shares/revoke-all",
            headers=_auth(admin_token),
        )
        assert r.status_code == 200, r.text
        assert r.json()["revoked"] == 3

        for token in tokens:
            assert (
                await client.get(f"/api/v1/public/binder/{token}")
            ).status_code == 404
        # A different unit's link is untouched.
        assert (
            await client.get(f"/api/v1/public/binder/{untouched}")
        ).status_code == 200

    @pytest.mark.asyncio
    async def test_requires_binder_revoke(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        carrier = await _make_carrier(db, admin_user, "BD000071")
        tractor = await _make_vehicle(db, carrier.id, "7943")
        _, do_token = await _user_with_role(
            db, carrier, "driver_ops", "do-revokeall@example.com", admin_user
        )

        r = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}"
            f"/shares/revoke-all",
            headers=_auth(do_token),
        )
        assert r.status_code == 403


class TestAgentSurfaceContract:
    """What Molly can and cannot see, asserted against the real OpenAPI.

    Two failure modes this pins, both of which shipped broken once and neither
    of which any other test would catch:

    * A route that STREAMS BINARY must not become an agent tool. The agent REST
      transport returns ``response.text`` on success, so a PDF or PNG route
      decodes megabytes of binary straight into the model's context.
    * Destructive and policy routes must stay off the surface entirely — a
      permission gate stops the call succeeding, not the model attempting it.
    """

    def _agent_ops(self) -> dict[str, list[str]]:
        """operation_id -> agent domains, straight from the live app."""
        from src.main import app

        spec = app.openapi()
        out: dict[str, list[str]] = {}
        for methods in spec["paths"].values():
            for op in methods.values():
                if not isinstance(op, dict):
                    continue
                op_id = op.get("operationId")
                if not op_id:
                    continue
                domains = [t for t in op.get("tags", []) if t.startswith("agent:")]
                if domains:
                    out[op_id] = domains
        return out

    def test_binary_returning_binder_routes_are_not_agent_tools(self):
        exposed = self._agent_ops()
        for op_id in (
            "download_vehicle_binder_pdf",
            "get_binder_share_qr",
            "download_binder_qr_card",
            "download_vehicle_binder_document_file",
            "get_binder_cover_logo",
        ):
            assert op_id not in exposed, (
                f"{op_id} streams binary; as an agent tool it would decode "
                "the bytes as text into the model's context. Mount it on "
                "binder.internal_router."
            )

    def test_the_upload_routes_are_agent_tools(self):
        """Both ways a file gets into a binder stay reachable from Molly.

        Multipart is not the obstacle it was once taken for: the agent
        transport resolves a file field through the surface's own file store,
        so these are callable and the bytes never pass through a model. They
        were off the surface while that was misunderstood, which made "here's
        a photo of the new cab card for 7943" — the request the per-truck
        route exists for — something Molly could not actually do.
        """
        exposed = self._agent_ops()
        for op_id in (
            "upload_vehicle_binder_document",
            "upload_binder_document_bulk",
        ):
            assert exposed.get(op_id) == ["agent:fleet"], (
                f"{op_id} must stay on binder.router: it is how a document "
                "gets into a binder from chat or Telegram."
            )

    def test_destructive_binder_routes_are_not_agent_tools(self):
        exposed = self._agent_ops()
        for op_id in (
            "revoke_binder_share_link",
            "revoke_all_binder_share_links",
            "update_binder_settings",
            "upload_binder_cover_logo",
            "delete_binder_cover_logo",
        ):
            assert op_id not in exposed, f"{op_id} must stay off the agent surface"

    def test_the_binder_management_tools_are_exposed_to_fleet(self):
        """The capabilities a driver asks for by voice, from one domain only.

        Sending a QR, fetching a named document, switching one off, and
        uploading a replacement are all things drivers ask Molly for from the
        road. A capability she cannot see is a capability they do not have.
        """
        exposed = self._agent_ops()
        for op_id in (
            "get_vehicle_binder_qr_card",
            "list_vehicle_binder_documents",
            "deliver_vehicle_binder_document",
            "set_vehicle_binder_document_enabled",
            "set_binder_documents_enabled_bulk",
            "upload_vehicle_binder_document",
        ):
            assert op_id in exposed, f"{op_id} must be an agent tool"
            assert exposed[op_id] == ["agent:fleet"], (
                f"{op_id} should be fleet-only — every extra domain is another "
                "sub-agent prompt that has to teach the same workflow."
            )

    def test_the_delivery_tools_are_exposed_to_fleet(self):
        """The 3 a.m. path has to be reachable, and from one domain only."""
        exposed = self._agent_ops()
        for op_id in ("deliver_driver_binder", "deliver_vehicle_binder"):
            assert op_id in exposed, f"{op_id} must be an agent tool"
            assert exposed[op_id] == ["agent:fleet"], (
                f"{op_id} should be fleet-only — every extra domain is another "
                "sub-agent prompt that has to teach the same workflow."
            )


# ---------------------------------------------------------------------------
# Binder document configuration and per-truck toggles
# ---------------------------------------------------------------------------


class TestBinderDocumentConfiguration:
    """What a carrier puts in its binders, and what one truck does differently.

    The behaviour worth guarding is the distinction between a *gap* and a
    *disabled* type. A gap is a claim about the carrier's compliance made to an
    officer; a disabled type is a statement about the binder. Rendering the
    second as the first manufactures violations out of a configuration choice.
    """

    @pytest.mark.asyncio
    async def test_settings_seed_every_configurable_type(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000100")

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/settings",
            headers=_auth(admin_token),
        )
        assert r.status_code == 200
        rows = r.json()["documents"]

        by_layer: dict[str, set[str]] = {}
        for rule in rows:
            by_layer.setdefault(rule["layer"], set()).add(rule["document_type"])

        assert by_layer["truck"] == {
            "Lease agreement",
            "IRP apportioned registration cab card",
        }
        assert by_layer["carrier"] == {"FMCSA operating authority (MC and USDOT)"}

    @pytest.mark.asyncio
    async def test_disabling_a_type_removes_it_from_the_binder_not_the_gaps(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000101")
        tractor = await _make_vehicle(db, carrier.id, "9001")

        before = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}",
            headers=_auth(admin_token),
        )
        assert "Lease agreement" in {g["display_name"] for g in before.json()["gaps"]}

        patched = await client.patch(
            f"/api/v1/carriers/{carrier.id}/binder/settings",
            headers=_auth(admin_token),
            json={
                "documents": [
                    {
                        "document_type": "Lease agreement",
                        "layer": "truck",
                        "enabled": False,
                    }
                ]
            },
        )
        assert patched.status_code == 200

        after = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}",
            headers=_auth(admin_token),
        )
        names = {g["display_name"] for g in after.json()["gaps"]}
        assert "Lease agreement" not in names
        # The other required type is untouched — a rule list names what to
        # remove, not what to keep.
        assert "IRP apportioned registration cab card" in names

    @pytest.mark.asyncio
    async def test_vehicle_documents_list_shows_disabled_slots(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """You cannot turn back on what the list no longer mentions."""
        carrier = await _make_carrier(db, admin_user, "BD000102")
        tractor = await _make_vehicle(db, carrier.id, "9002")

        await client.patch(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
            headers=_auth(admin_token),
            json={
                "document_type": "Lease agreement",
                "layer": "truck",
                "enabled": False,
            },
        )

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
            headers=_auth(admin_token),
        )
        assert r.status_code == 200
        rows = {d["document_type"]: d for d in r.json()["documents"]}

        assert rows["Lease agreement"]["enabled"] is False
        assert rows["Lease agreement"]["is_overridden"] is True
        assert rows["IRP apportioned registration cab card"]["enabled"] is True
        assert rows["IRP apportioned registration cab card"]["is_overridden"] is False

    @pytest.mark.asyncio
    async def test_vehicle_documents_row_carries_every_document_of_its_type(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """One row, several documents — and one row, not three.

        A tractor apportioned in several states files several permits under one
        required type.  The manager screen has to show all of them, and still
        read as one requirement.
        """
        carrier = await _make_carrier(db, admin_user, "BD000119")
        tractor = await _make_vehicle(db, carrier.id, "9019")

        filed = [
            await _make_doc(
                db,
                client_id=carrier.id,
                entity_type=EntityType.vehicle,
                entity_id=tractor.id,
                document_type="IRP apportioned registration cab card",
                expiry=datetime.now(UTC) + timedelta(days=days),
            )
            for days in (200, 400, 600)
        ]

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
            headers=_auth(admin_token),
        )
        assert r.status_code == 200
        rows = [
            d
            for d in r.json()["documents"]
            if d["document_type"] == "IRP apportioned registration cab card"
        ]
        assert len(rows) == 1, "a type is one row however many documents fill it"

        row = rows[0]
        assert {d["document_id"] for d in row["documents"]} == {d.id for d in filed}
        assert [d["is_current"] for d in row["documents"]] == [True, False, False]
        # The flat fields still describe one document — the newest — so a
        # client that never learned about multiplicity reads the same row.
        assert row["document_id"] == row["documents"][0]["document_id"]
        assert row["gap_reason"] is None

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not hasattr(BinderSlot, "expired_documents"),
        reason="the pinned fleetmule-core lists no expired copies on a slot",
    )
    async def test_vehicle_documents_row_lists_the_expired_copy_apart(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """ENG-928: asked to retire the old cab card, the agent retyped the new
        one — the only id the row showed it."""
        carrier = await _make_carrier(db, admin_user, "BD000128")
        tractor = await _make_vehicle(db, carrier.id, "0070")
        irp = "IRP apportioned registration cab card"
        old = await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=tractor.id,
            document_type=irp,
            expiry=datetime.now(UTC) - timedelta(days=1),
            status=DocumentStatus.expired,
        )
        new = await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=tractor.id,
            document_type=irp,
            expiry=datetime.now(UTC) + timedelta(days=364),
            status=DocumentStatus.pending_review,
        )

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
            headers=_auth(admin_token),
        )
        assert r.status_code == 200
        row = next(d for d in r.json()["documents"] if d["document_type"] == irp)
        assert [d["document_id"] for d in row["documents"]] == [new.id]
        assert [d["document_id"] for d in row["expired_documents"]] == [old.id]
        assert row["expired_document_count"] == 1
        assert row["expired_documents"][0]["is_current"] is False
        assert row["expired_documents"][0]["files"][0]["filename"] == f"{irp}.pdf"

    def test_a_slot_payload_serializes_its_expired_copies(self):
        """This repo's half, run at any core pin against a stand-in slot."""
        from types import SimpleNamespace

        from fleetmule_core.services.binder import BinderLayer
        from fleetmule_core.services.binder.composition import BinderDocument

        from src.api.v1.endpoints.binder import _slot_payload

        expired = BinderDocument(
            document_id=70375,
            document_type="IRP apportioned registration cab card",
            display_name="IRP apportioned registration cab card",
            layer=BinderLayer.truck,
            status=DocumentStatus.expired,
            issue_date=None,
            expiry_date=datetime(2026, 9, 30, tzinfo=UTC),
            is_pending_review=False,
            files=(),
            is_current=False,
        )
        slot = SimpleNamespace(
            document_type=expired.document_type,
            display_name=expired.display_name,
            layer=BinderLayer.truck,
            enabled=True,
            is_overridden=False,
            documents=(),
            document=None,
            gap=None,
            expired_documents=(expired,),
            expired_document_count=9,
        )
        payload = _slot_payload(slot)
        assert [d["document_id"] for d in payload["expired_documents"]] == [70375]
        assert payload["expired_document_count"] == 9
        assert payload["expired_documents"][0]["status"] == "expired"

        # A slot with nothing expired lists nothing, and says so.
        slot.expired_documents, slot.expired_document_count = (), 0
        assert _slot_payload(slot)["expired_documents"] == []
        assert _slot_payload(slot)["expired_document_count"] == 0

        # A core without the fields answers "unknown", never "none on file",
        # and does not fail the route.
        del slot.expired_documents, slot.expired_document_count
        assert _slot_payload(slot)["expired_documents"] is None
        assert _slot_payload(slot)["expired_document_count"] is None

    @pytest.mark.asyncio
    async def test_every_document_of_a_type_is_downloadable(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A row that offers three documents must open all three.

        The dialog draws a View button per document; a route that only admitted
        the newest would 404 two of the rows it just drew.
        """
        carrier = await _make_carrier(db, admin_user, "BD000120")
        tractor = await _make_vehicle(db, carrier.id, "9020")

        older = await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=tractor.id,
            document_type="IRP apportioned registration cab card",
            expiry=datetime.now(UTC) + timedelta(days=200),
        )
        await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=tractor.id,
            document_type="IRP apportioned registration cab card",
            expiry=datetime.now(UTC) + timedelta(days=600),
        )

        file_id = (
            await db.exec(
                select(EntityDocumentFile.id).where(
                    EntityDocumentFile.document_id == older.id
                )
            )
        ).first()

        with patch(
            "src.services.binder_service.fetch_document_file",
            new=AsyncMock(return_value=b"%PDF-1.4 older"),
        ):
            r = await client.get(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}"
                f"/documents/{older.id}/files/{file_id}",
                headers=_auth(admin_token),
            )

        assert r.status_code == 200
        assert r.content == b"%PDF-1.4 older"

    @pytest.mark.asyncio
    async def test_vehicle_documents_list_omits_fleet_disabled_types(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A fleet decision is not a per-truck switch."""
        carrier = await _make_carrier(db, admin_user, "BD000112")
        tractor = await _make_vehicle(db, carrier.id, "9012")

        await client.patch(
            f"/api/v1/carriers/{carrier.id}/binder/settings",
            headers=_auth(admin_token),
            json={
                "documents": [
                    {
                        "document_type": "Lease agreement",
                        "layer": "truck",
                        "enabled": False,
                    }
                ]
            },
        )

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
            headers=_auth(admin_token),
        )
        assert r.status_code == 200
        types = {d["document_type"] for d in r.json()["documents"]}

        assert "Lease agreement" not in types
        # Everything the fleet still carries is untouched.
        assert "IRP apportioned registration cab card" in types

    @pytest.mark.asyncio
    async def test_a_truck_that_re_enabled_a_fleet_disabled_type_still_lists_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The one truck carrying it must be able to stop carrying it."""
        carrier = await _make_carrier(db, admin_user, "BD000113")
        tractor = await _make_vehicle(db, carrier.id, "9013")

        await client.patch(
            f"/api/v1/carriers/{carrier.id}/binder/settings",
            headers=_auth(admin_token),
            json={
                "documents": [
                    {
                        "document_type": "Lease agreement",
                        "layer": "truck",
                        "enabled": False,
                    }
                ]
            },
        )
        patched = await client.patch(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
            headers=_auth(admin_token),
            json={
                "document_type": "Lease agreement",
                "layer": "truck",
                "enabled": True,
            },
        )
        assert patched.status_code == 200

        rows = {d["document_type"]: d for d in patched.json()["documents"]}
        assert rows["Lease agreement"]["enabled"] is True
        assert rows["Lease agreement"]["is_overridden"] is True

    @pytest.mark.asyncio
    async def test_a_per_truck_toggle_leaves_other_trucks_alone(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000103")
        mine = await _make_vehicle(db, carrier.id, "9003")
        theirs = await _make_vehicle(db, carrier.id, "9004")

        await client.patch(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{mine.id}/documents",
            headers=_auth(admin_token),
            json={
                "document_type": "Lease agreement",
                "layer": "truck",
                "enabled": False,
            },
        )

        for vehicle, expected in ((mine, False), (theirs, True)):
            r = await client.get(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{vehicle.id}",
                headers=_auth(admin_token),
            )
            present = "Lease agreement" in {g["display_name"] for g in r.json()["gaps"]}
            assert present is expected

    @pytest.mark.asyncio
    async def test_bulk_toggle_applies_to_the_named_trucks_only(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000104")
        a = await _make_vehicle(db, carrier.id, "9005")
        b = await _make_vehicle(db, carrier.id, "9006")
        untouched = await _make_vehicle(db, carrier.id, "9007")

        r = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/documents/toggle",
            headers=_auth(admin_token),
            json={
                "vehicle_ids": [a.id, b.id],
                "document_type": "Lease agreement",
                "layer": "truck",
                "enabled": False,
            },
        )
        assert r.status_code == 200
        assert r.json()["updated"] == 2

        left = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{untouched.id}",
            headers=_auth(admin_token),
        )
        assert "Lease agreement" in {g["display_name"] for g in left.json()["gaps"]}

    @pytest.mark.asyncio
    async def test_bulk_toggle_ignores_another_carriers_unit(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A stale id in a selection must not reach across the tenant line."""
        mine = await _make_carrier(db, admin_user, "BD000105")
        my_truck = await _make_vehicle(db, mine.id, "9008")

        other_owner = User(
            email="bulk-other@example.com",
            first_name="Other",
            last_name="Owner",
            hashed_password="x",
            is_active=True,
            role=SystemRoleEnum.manager,
        )
        await other_owner.save(db)
        theirs = await _make_carrier(db, other_owner, "BD000106")
        their_truck = await _make_vehicle(db, theirs.id, "9009")

        r = await client.post(
            f"/api/v1/carriers/{mine.id}/binder/documents/toggle",
            headers=_auth(admin_token),
            json={
                "vehicle_ids": [my_truck.id, their_truck.id],
                "document_type": "Lease agreement",
                "layer": "truck",
                "enabled": False,
            },
        )
        assert r.status_code == 200
        assert r.json()["updated"] == 1

    @pytest.mark.asyncio
    async def test_unknown_layer_is_rejected_on_write(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The write path names the mistake; the compose path folds it."""
        carrier = await _make_carrier(db, admin_user, "BD000107")
        tractor = await _make_vehicle(db, carrier.id, "9010")

        r = await client.patch(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
            headers=_auth(admin_token),
            json={
                "document_type": "Lease agreement",
                "layer": "spaceship",
                "enabled": False,
            },
        )
        assert r.status_code == 422

    @pytest.mark.asyncio
    async def test_uploading_an_unconfigured_type_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A file filed under a type nobody configured reads as never uploaded."""
        carrier = await _make_carrier(db, admin_user, "BD000108")
        tractor = await _make_vehicle(db, carrier.id, "9011")

        r = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
            headers=_auth(admin_token),
            files={"file": ("x.pdf", b"pdf", "application/pdf")},
            data={"document_type": "Interstellar hauling permit"},
        )
        assert r.status_code == 422
        assert "not a document type" in r.json()["detail"]

    @pytest.mark.asyncio
    async def test_toggles_require_binder_manage(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Viewer can read the slots and cannot change them."""
        carrier = await _make_carrier(db, admin_user, "BD000109")
        tractor = await _make_vehicle(db, carrier.id, "9012")
        _, viewer_token = await _user_with_role(
            db, carrier, "viewer", "binder-viewer@example.com", admin_user
        )

        readable = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
            headers=_auth(viewer_token),
        )
        assert readable.status_code == 200

        denied = await client.patch(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
            headers=_auth(viewer_token),
            json={
                "document_type": "Lease agreement",
                "layer": "truck",
                "enabled": False,
            },
        )
        assert denied.status_code == 403


# ---------------------------------------------------------------------------
# Which entity a binder upload is filed against
# ---------------------------------------------------------------------------


class TestBinderUploadLayers:
    """A binder is four layers deep and only one of them is the tractor.

    The read path (``binder_slots``) looks for the carrier's operating authority
    on the carrier, the annual inspection on the trailer, and the CDL on the
    driver. A write path that filed all four against the tractor would store
    documents the read path can never find — the slot would still show a gap
    after an upload the manager watched succeed.
    """

    @staticmethod
    def _s3():
        stub = MagicMock()
        stub.upload_file.return_value = True
        return stub

    @pytest.mark.asyncio
    async def test_same_filename_twice_writes_two_objects(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """B7-02: a renewal filed under the same name must not overwrite the
        bytes the earlier document still points at."""
        carrier = await _make_carrier(db, admin_user, "BD000126")
        tractor = await _make_vehicle(db, carrier.id, "9028")

        stub = self._s3()
        with patch("src.api.v1.endpoints.binder.get_s3_service", return_value=stub):
            for _ in range(2):
                r = await client.post(
                    f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
                    headers=_auth(admin_token),
                    files={"file": ("lease.pdf", b"fakepdf", "application/pdf")},
                    data={"document_type": "Lease agreement", "layer": "truck"},
                )
                assert r.status_code == 201, r.text

        keys = [c.args[1] for c in stub.upload_file.call_args_list]
        assert len(keys) == 2
        assert keys[0] != keys[1]
        for key in keys:
            assert key.startswith(f"clients/{carrier.id}/vehicle/{tractor.id}/")
            assert key.endswith("/lease.pdf")

    @pytest.mark.asyncio
    async def test_carrier_layer_files_against_the_carrier(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Operating authority is the carrier's paper, not unit 9020's."""
        carrier = await _make_carrier(db, admin_user, "BD000120")
        tractor = await _make_vehicle(db, carrier.id, "9020")

        stub = self._s3()
        with patch("src.api.v1.endpoints.binder.get_s3_service", return_value=stub):
            r = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
                headers=_auth(admin_token),
                files={"file": ("authority.pdf", b"pdf", "application/pdf")},
                data={
                    "document_type": "FMCSA operating authority (MC and USDOT)",
                    "layer": "carrier",
                },
            )
        assert r.status_code == 201, r.text

        stored = await EntityDocument.find(db, r.json()["document_id"])
        assert stored.entity_type == EntityType.carrier
        assert stored.entity_id == carrier.id

        # And the truck's slot reads it back — the whole point.
        slots = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
            headers=_auth(admin_token),
        )
        row = next(
            d
            for d in slots.json()["documents"]
            if d["document_type"] == "FMCSA operating authority (MC and USDOT)"
        )
        assert row["layer"] == "carrier"
        assert row["document_id"] == stored.id

    @pytest.mark.asyncio
    async def test_carrier_type_on_the_truck_layer_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The layer decides the list, and the refusal names which list."""
        carrier = await _make_carrier(db, admin_user, "BD000121")
        tractor = await _make_vehicle(db, carrier.id, "9021")

        r = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
            headers=_auth(admin_token),
            files={"file": ("authority.pdf", b"pdf", "application/pdf")},
            data={
                "document_type": "FMCSA operating authority (MC and USDOT)",
                "layer": "truck",
            },
        )
        assert r.status_code == 422
        assert "carrier's trucks" in r.json()["detail"]

    @pytest.mark.asyncio
    async def test_trailer_layer_files_against_the_linked_trailer(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The annual inspection belongs to the trailer that was inspected."""
        carrier = await _make_carrier(db, admin_user, "BD000122")
        trailer = await _make_vehicle(db, carrier.id, "T-9022", vtype="trailer")
        tractor = await _make_vehicle(db, carrier.id, "9022")
        tractor.linked_trailer_id = trailer.id
        await tractor.save(db)

        stub = self._s3()
        with patch("src.api.v1.endpoints.binder.get_s3_service", return_value=stub):
            r = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
                headers=_auth(admin_token),
                files={"file": ("inspection.pdf", b"pdf", "application/pdf")},
                data={
                    "document_type": "Annual vehicle inspection certificate",
                    "layer": "trailer",
                },
            )
        assert r.status_code == 201, r.text

        stored = await EntityDocument.find(db, r.json()["document_id"])
        assert stored.entity_type == EntityType.vehicle
        assert stored.entity_id == trailer.id

    @pytest.mark.asyncio
    async def test_trailer_layer_without_a_linked_trailer_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Better a named refusal than a trailer document on a tractor."""
        carrier = await _make_carrier(db, admin_user, "BD000123")
        tractor = await _make_vehicle(db, carrier.id, "9023")

        r = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
            headers=_auth(admin_token),
            files={"file": ("inspection.pdf", b"pdf", "application/pdf")},
            data={
                "document_type": "Annual vehicle inspection certificate",
                "layer": "trailer",
            },
        )
        assert r.status_code == 422
        assert "no linked trailer" in r.json()["detail"]

    @pytest.mark.asyncio
    async def test_bulk_carrier_upload_files_one_document_for_the_fleet(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Forty trucks name one carrier, and a carrier has one authority.

        Filing a copy per truck would stack forty rows in a single slot on the
        Documents tab, so the second truck reads the first one's document — and
        that is not a failure, which is why ``failed`` is counted from the
        outcomes rather than subtracted from the request.
        """
        carrier = await _make_carrier(db, admin_user, "BD000124")
        first = await _make_vehicle(db, carrier.id, "9024")
        second = await _make_vehicle(db, carrier.id, "9025")

        stub = self._s3()
        with patch("src.api.v1.endpoints.binder.get_s3_service", return_value=stub):
            r = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/documents/upload",
                headers=_auth(admin_token),
                files={"file": ("authority.pdf", b"fakepdf", "application/pdf")},
                data={
                    "document_type": "FMCSA operating authority (MC and USDOT)",
                    "vehicle_ids": f"{first.id},{second.id}",
                    "layer": "carrier",
                },
            )
        assert r.status_code == 201, r.text
        body = r.json()
        assert body["uploaded"] == 1
        assert body["failed"] == 0
        assert [o["status"] for o in body["results"]] == ["uploaded", "shared"]
        assert body["results"][0]["document_id"] == body["results"][1]["document_id"]
        assert stub.upload_file.call_count == 1

    @pytest.mark.asyncio
    async def test_bulk_truck_upload_still_files_one_per_truck(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The dedupe keys on the owning entity, so the truck layer is untouched."""
        carrier = await _make_carrier(db, admin_user, "BD000125")
        first = await _make_vehicle(db, carrier.id, "9026")
        second = await _make_vehicle(db, carrier.id, "9027")

        stub = self._s3()
        with patch("src.api.v1.endpoints.binder.get_s3_service", return_value=stub):
            r = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/documents/upload",
                headers=_auth(admin_token),
                files={"file": ("lease.pdf", b"fakepdf", "application/pdf")},
                data={
                    "document_type": "Lease agreement",
                    "vehicle_ids": f"{first.id},{second.id}",
                    "layer": "truck",
                },
            )
        assert r.status_code == 201, r.text
        body = r.json()
        assert body["uploaded"] == 2
        assert body["failed"] == 0
        ids = {o["document_id"] for o in body["results"]}
        assert len(ids) == 2

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("broker_dispatch_inline")
    async def test_filing_into_a_binder_rescans_the_carriers_alerts(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A binder upload is a document write like any other: the slot's
        "missing" alert has to be re-evaluated once the file lands (ENG-928)."""
        carrier = await _make_carrier(db, admin_user, "BD000194")
        tractor = await _make_vehicle(db, carrier.id, "9094")

        with (
            patch(
                "src.api.v1.endpoints.binder.get_s3_service",
                return_value=self._s3(),
            ),
            patch("src.workers.tasks.driver_post_save.run_compliance_scan") as scan,
        ):
            r = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
                headers=_auth(admin_token),
                files={"file": ("cab.pdf", b"fakepdf", "application/pdf")},
                data={"document_type": "IRP apportioned registration cab card"},
            )

        assert r.status_code == 201, r.text
        scan.delay.assert_called_once_with(carrier.id)

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("broker_dispatch_inline")
    async def test_a_bulk_filing_rescans_once_and_only_when_something_landed(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000195")
        first = await _make_vehicle(db, carrier.id, "9095")
        second = await _make_vehicle(db, carrier.id, "9096")

        async def _bulk(vehicle_ids: str):
            with (
                patch(
                    "src.api.v1.endpoints.binder.get_s3_service",
                    return_value=self._s3(),
                ),
                patch("src.workers.tasks.driver_post_save.run_compliance_scan") as scan,
            ):
                r = await client.post(
                    f"/api/v1/carriers/{carrier.id}/binder/documents/upload",
                    headers=_auth(admin_token),
                    files={"file": ("lease.pdf", b"fakepdf", "application/pdf")},
                    data={
                        "document_type": "Lease agreement",
                        "vehicle_ids": vehicle_ids,
                    },
                )
            assert r.status_code == 201, r.text
            return r.json(), scan

        body, scan = await _bulk(f"{first.id},{second.id}")
        assert body["uploaded"] == 2
        scan.delay.assert_called_once_with(carrier.id)

        # Nothing filed — an id that is not this carrier's tractor — nothing
        # changed, so nothing to rescan.
        body, scan = await _bulk("999999")
        assert body["uploaded"] == 0
        scan.delay.assert_not_called()

    @pytest.mark.asyncio
    async def test_driver_layer_without_an_assigned_driver_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A CDL is somebody's. With nobody in the seat there is nobody to file it to."""
        carrier = await _make_carrier(db, admin_user, "BD000126")
        carrier.settings = {
            **(carrier.settings or {}),
            "required_documents": {
                **(carrier.settings or {}).get("required_documents", {}),
                "driver": ["CDL front"],
            },
            SETTINGS_KEY: {"include_driver_documents": True},
        }
        await carrier.save(db)
        tractor = await _make_vehicle(db, carrier.id, "9028")

        r = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
            headers=_auth(admin_token),
            files={"file": ("cdl.pdf", b"pdf", "application/pdf")},
            data={"document_type": "CDL front", "layer": "driver"},
        )
        assert r.status_code == 422
        assert "No driver is assigned" in r.json()["detail"]

    @pytest.mark.asyncio
    async def test_driver_layer_files_against_the_assigned_driver(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The CDL lands on the driver, where the binder reads it from."""
        carrier = await _make_carrier(db, admin_user, "BD000127")
        carrier.settings = {
            **(carrier.settings or {}),
            "required_documents": {
                **(carrier.settings or {}).get("required_documents", {}),
                "driver": ["CDL front"],
            },
            SETTINGS_KEY: {"include_driver_documents": True},
        }
        await carrier.save(db)
        tractor = await _make_vehicle(db, carrier.id, "9029")
        driver = Driver(
            client_id=carrier.id,
            first_name="Rosa",
            last_name="Ramirez",
        )
        await driver.save(db)
        await VehicleAssignment(
            vehicle_id=tractor.id,
            driver_id=driver.id,
            client_id=carrier.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
        ).save(db)

        stub = self._s3()
        with patch("src.api.v1.endpoints.binder.get_s3_service", return_value=stub):
            r = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
                headers=_auth(admin_token),
                files={"file": ("cdl.pdf", b"pdf", "application/pdf")},
                data={"document_type": "CDL front", "layer": "driver"},
            )
        assert r.status_code == 201, r.text

        stored = await EntityDocument.find(db, r.json()["document_id"])
        assert stored.entity_type == EntityType.driver
        assert stored.entity_id == driver.id


# ---------------------------------------------------------------------------
# Cover page and the QR card
# ---------------------------------------------------------------------------


class TestCoverPageAndQrCard:
    @pytest.mark.asyncio
    async def test_cover_falls_back_to_the_carrier_record(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A carrier that never opened the settings still gets a correct cover."""
        carrier = await _make_carrier(db, admin_user, "BD000110")
        carrier.phone = "(689) 688-6801"
        carrier.address = "773 S Kirkman Road Ste 119"
        carrier.city = "Orlando"
        carrier.state = "FL"
        carrier.zip_code = "32811"
        await carrier.save(db)

        tractor = await _make_vehicle(db, carrier.id, "U-501")
        made = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/share",
            headers=_auth(admin_token),
        )
        token = made.json()["token"]

        r = await client.get(f"/api/v1/public/binder/{token}/cover")
        assert r.status_code == 200
        body = r.json()
        assert body["company_name"] == "Binder Test Carrier"
        assert body["address"] == "773 S Kirkman Road Ste 119 Orlando, FL 32811"
        assert body["phone"] == "(689) 688-6801"
        assert body["button_label"] == "Open Binder"
        assert body["compliance_note"].startswith("OFFICIAL FMCSA")
        assert body["unit_number"] == "U-501"

    @pytest.mark.asyncio
    async def test_cover_overrides_win_and_are_live(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The cover reads the carrier live, so a correction reaches old cards."""
        carrier = await _make_carrier(db, admin_user, "BD000111")
        tractor = await _make_vehicle(db, carrier.id, "U-502")

        made = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/share",
            headers=_auth(admin_token),
        )
        token = made.json()["token"]

        # Configured *after* the link was minted — the snapshot froze the
        # documents, not the letterhead.
        patched = await client.patch(
            f"/api/v1/carriers/{carrier.id}/binder/settings",
            headers=_auth(admin_token),
            json={
                "cover_page": {
                    "company_name": "Ramex Transport",
                    "email": "admin@ramexcorp.com",
                    "show_vehicle_details": False,
                }
            },
        )
        assert patched.status_code == 200

        r = await client.get(f"/api/v1/public/binder/{token}/cover")
        assert r.json()["company_name"] == "Ramex Transport"
        assert r.json()["email"] == "admin@ramexcorp.com"
        assert r.json()["vehicle"] is None

    @pytest.mark.asyncio
    async def test_an_expired_link_reveals_nothing_on_the_cover(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000112")
        tractor = await _make_vehicle(db, carrier.id, "U-503")

        made = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/share",
            headers=_auth(admin_token),
        )
        token = made.json()["token"]

        link = (
            await db.exec(select(BinderShareLink).where(BinderShareLink.token == token))
        ).first()
        link.expires_at = datetime.now(UTC) - timedelta(hours=1)
        await link.save(db)

        r = await client.get(f"/api/v1/public/binder/{token}/cover")
        assert r.status_code == 404
        assert r.json()["detail"] == (
            "This binder link has expired. Ask the driver to generate a new one."
        )

    @pytest.mark.asyncio
    async def test_qr_card_reuses_a_live_link(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Opening the screen twice must not invalidate the card in the cab."""
        carrier = await _make_carrier(db, admin_user, "BD000113")
        tractor = await _make_vehicle(db, carrier.id, "U-504")

        with _mock_binder_storage():
            first = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/qr",
                headers=_auth(admin_token),
            )
            assert first.status_code == 200, first.text
            second = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/qr",
                headers=_auth(admin_token),
            )

        assert first.json()["share"]["token"] == second.json()["share"]["token"]
        assert first.json()["share_url"].endswith(first.json()["share"]["token"])
        assert first.json()["unit_number"] == "U-504"

    @requires_b7_binder_core
    @pytest.mark.asyncio
    async def test_qr_card_is_refused_while_share_links_are_off(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A card does not resolve while links are off, so the screen must not
        hand one back to print; switching links on brings the same card back."""
        carrier = await _make_carrier(db, admin_user, "BD000116")
        tractor = await _make_vehicle(db, carrier.id, "U-507")
        qr_url = f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/qr"

        with _mock_binder_storage():
            card = await client.post(qr_url, headers=_auth(admin_token))
            assert card.status_code == 200, card.text
            token = card.json()["share"]["token"]

            await client.patch(
                f"/api/v1/carriers/{carrier.id}/binder/settings",
                headers=_auth(admin_token),
                json={"allow_share_links": False},
            )
            refused = await client.post(qr_url, headers=_auth(admin_token))
            assert refused.status_code == 409, refused.text
            assert (
                await client.get(f"/api/v1/public/binder/{token}/cover")
            ).status_code == 404

            await client.patch(
                f"/api/v1/carriers/{carrier.id}/binder/settings",
                headers=_auth(admin_token),
                json={"allow_share_links": True},
            )
            back = await client.post(qr_url, headers=_auth(admin_token))

        assert back.status_code == 200, back.text
        assert back.json()["share"]["token"] == token
        assert (
            await client.get(f"/api/v1/public/binder/{token}/cover")
        ).status_code == 200

    @pytest.mark.asyncio
    async def test_the_in_cab_card_follows_a_type_switched_off_after_printing(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The card is laminated to a dash; the binder behind it is not frozen.

        This is the bug the split exists for: a manager switches a document off,
        and the token already in the cab must stop carrying it — otherwise every
        scan for the next six months shows the binder as it stood the day the
        card was printed.
        """
        carrier = await _make_carrier(db, admin_user, "BD000115")
        tractor = await _make_vehicle(db, carrier.id, "U-506")
        await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=tractor.id,
            document_type="Lease agreement",
            status=DocumentStatus.valid,
        )

        with _mock_binder_storage():
            card = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/qr",
                headers=_auth(admin_token),
            )
        assert card.status_code == 200, card.text
        token = card.json()["share"]["token"]

        def names(body: dict) -> set[str]:
            return {d["display_name"] for s in body["sections"] for d in s["documents"]}

        before = (await client.get(f"/api/v1/public/binder/{token}")).json()
        assert "Lease agreement" in names(before)

        off = await client.patch(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/documents",
            headers=_auth(admin_token),
            json={
                "document_type": "Lease agreement",
                "layer": "truck",
                "enabled": False,
            },
        )
        assert off.status_code == 200, off.text

        # Same token, same laminated card, current binder.
        after = (await client.get(f"/api/v1/public/binder/{token}")).json()
        assert "Lease agreement" not in names(after)
        assert after["document_count"] == before["document_count"] - 1

    @pytest.mark.asyncio
    async def test_qr_card_does_not_reuse_a_drivers_hand_off_link(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Reuse is scoped to the card's own channel.

        A hand-off link is a frozen snapshot of one stop. Serving it as the
        permanent card would pin the cab to the binder as it stood when that
        link was minted.
        """
        carrier = await _make_carrier(db, admin_user, "BD000116")
        tractor = await _make_vehicle(db, carrier.id, "U-507")

        handoff = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/share",
            headers=_auth(admin_token),
            json={},
        )
        assert handoff.status_code in (200, 201), handoff.text

        with _mock_binder_storage():
            card = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/qr",
                headers=_auth(admin_token),
            )
        assert card.status_code == 200, card.text
        assert card.json()["share"]["token"] != handoff.json()["token"]
        assert card.json()["share"]["channel"] == "qr_card"

    @pytest.mark.asyncio
    async def test_qr_card_pdf_downloads(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000114")
        tractor = await _make_vehicle(db, carrier.id, "U-505")

        with _mock_binder_storage():
            card = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/qr",
                headers=_auth(admin_token),
            )
            assert card.status_code == 200, card.text
            share_id = card.json()["share"]["id"]

            r = await client.get(
                f"/api/v1/carriers/{carrier.id}/binder/shares/{share_id}/qr-card.pdf",
                headers=_auth(admin_token),
            )
        assert r.status_code == 200
        assert r.headers["content-type"] == "application/pdf"
        assert r.content.startswith(b"%PDF")


# ---------------------------------------------------------------------------
# Tenancy on the delivery path
# ---------------------------------------------------------------------------


class TestDeliveryTenancy:
    """The two boundaries the 3 a.m. path crosses, each asserted on its own.

    ``deliver_driver_binder`` takes a bare ``driver_id`` and then resolves it to
    a vehicle through the assignment table, so there are two places another
    carrier's data can enter: the driver itself, and the unit the assignment
    points at. Neither guard is exercised by the happy-path tests, and a
    mutation to either survived the suite before these.
    """

    @pytest.mark.asyncio
    async def test_another_carriers_driver_is_a_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Addressed by id alone, so the id has to be checked.

        404 rather than 403 on purpose: a 403 would confirm the driver exists.
        """
        mine = await _make_carrier(db, admin_user, "BD000130")
        other_owner = User(
            email="other-driver-tenancy@example.com",
            first_name="O",
            last_name="O",
            hashed_password="x",
            is_active=True,
            role=SystemRoleEnum.manager,
        )
        await other_owner.save(db)
        theirs = await _make_carrier(db, other_owner, "BD000131")
        their_truck = await _make_vehicle(db, theirs.id, "X-700")
        their_driver = Driver(
            client_id=theirs.id, first_name="Their", last_name="Driver"
        )
        await their_driver.save(db)
        await VehicleAssignment(
            vehicle_id=their_truck.id,
            driver_id=their_driver.id,
            client_id=theirs.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
        ).save(db)

        with _mock_binder_storage():
            r = await client.post(
                f"/api/v1/carriers/{mine.id}/binder/drivers/{their_driver.id}/deliver",
                headers=_auth(admin_token),
            )
        assert r.status_code == 404
        assert r.json()["detail"] == "Driver not found"
        # And nothing about their fleet came back in the body.
        assert "X-700" not in r.text

    @pytest.mark.asyncio
    async def test_an_assignment_pointing_at_another_carriers_unit_is_ignored(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The assignment join carries no tenant predicate — this one does.

        A stale or mis-written assignment row pointing my driver at another
        carrier's tractor used to reach the disambiguation branch, which names
        every candidate: their unit number and vehicle id crossed the boundary
        before ``?vehicle_id=`` was involved at all, and that id then composed.
        """
        other_owner = User(
            email="other-unit-tenancy@example.com",
            first_name="O",
            last_name="O",
            hashed_password="x",
            is_active=True,
            role=SystemRoleEnum.manager,
        )
        await other_owner.save(db)
        theirs = await _make_carrier(db, other_owner, "BD000132")
        their_tractor = await _make_vehicle(db, theirs.id, "X-701")

        mine = await _make_carrier(db, admin_user, "BD000133")
        my_driver = Driver(client_id=mine.id, first_name="My", last_name="Driver")
        await my_driver.save(db)
        await VehicleAssignment(
            vehicle_id=their_tractor.id,
            driver_id=my_driver.id,
            client_id=mine.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
        ).save(db)

        with _mock_binder_storage():
            r = await client.post(
                f"/api/v1/carriers/{mine.id}/binder/drivers/{my_driver.id}/deliver",
                headers=_auth(admin_token),
            )

        # Their tractor is not a candidate, so the driver reads as unassigned.
        assert r.status_code == 404, r.text
        assert "not currently assigned" in r.json()["detail"]
        assert "X-701" not in r.text
        assert str(their_tractor.id) not in str(r.json()["detail"])

    @pytest.mark.asyncio
    async def test_naming_another_carriers_unit_does_not_compose_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """And the same row is still not selectable by id."""
        other_owner = User(
            email="other-unit-explicit@example.com",
            first_name="O",
            last_name="O",
            hashed_password="x",
            is_active=True,
            role=SystemRoleEnum.manager,
        )
        await other_owner.save(db)
        theirs = await _make_carrier(db, other_owner, "BD000134")
        their_tractor = await _make_vehicle(db, theirs.id, "X-702")

        mine = await _make_carrier(db, admin_user, "BD000135")
        my_tractor = await _make_vehicle(db, mine.id, "7943")
        my_driver = Driver(client_id=mine.id, first_name="My", last_name="Driver")
        await my_driver.save(db)
        for vehicle_id in (my_tractor.id, their_tractor.id):
            await VehicleAssignment(
                vehicle_id=vehicle_id,
                driver_id=my_driver.id,
                client_id=mine.id,
                role=AssignmentRole.primary,
                status=AssignmentStatus.active,
            ).save(db)

        with _mock_binder_storage():
            r = await client.post(
                f"/api/v1/carriers/{mine.id}/binder/drivers/{my_driver.id}"
                f"/deliver?vehicle_id={their_tractor.id}",
                headers=_auth(admin_token),
            )
        assert r.status_code == 404
        assert r.json()["detail"] == "That unit is not assigned to this driver."

        # With their unit filtered out mine is the only candidate, so the
        # unqualified call resolves rather than asking which one.
        with _mock_binder_storage():
            ok = await client.post(
                f"/api/v1/carriers/{mine.id}/binder/drivers/{my_driver.id}/deliver",
                headers=_auth(admin_token),
            )
        assert ok.status_code == 200, ok.text
        assert ok.json()["binder"]["identity"]["unit_number"] == "7943"


# ---------------------------------------------------------------------------
# What a failed storage write returns
# ---------------------------------------------------------------------------


class TestDeliveryWhenStorageRejectsTheWrite:
    @pytest.mark.asyncio
    async def test_keys_are_null_and_the_reply_still_works(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A key for an object that is not there 404s at the roadside.

        The contract is that the render and the upload are best-effort and the
        *keys* are honest: ``None`` when the write did not land, with the share
        URL and the summary still carrying the reply. Nothing else asserts the
        null branch, so a change that started guessing the key would ship.
        """
        carrier = await _make_carrier(db, admin_user, "BD000140")
        tractor = await _make_vehicle(db, carrier.id, "7943")

        with _mock_binder_storage(stored=False) as s3:
            r = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/deliver",
                headers=_auth(admin_token),
            )
        assert r.status_code == 200, r.text
        body = r.json()

        assert body["pdf_s3_key"] is None
        assert body["qr_s3_key"] is None
        assert body["qr_card_s3_key"] is None
        # The mime rides on the key, so it goes null with it — nothing should
        # advertise a PDF that is not there.
        assert body["pdf_mime"] is None
        assert body["qr_mime"] is None
        assert body["qr_card_mime"] is None
        # Filenames survive: they describe what *would* have been attached and
        # the browser routes below still render it.
        assert body["pdf_filename"].endswith(".pdf")
        assert body["qr_filename"].endswith(".png")

        # And the parts that do not depend on storage are unaffected.
        assert body["share"]["is_live"] is True
        assert body["share"]["url"].endswith(body["share"]["token"])
        assert "Binder for unit 7943" in body["summary"]

        # It genuinely tried, rather than short-circuiting on a flag.
        assert s3.upload_file.call_count >= 3


# ---------------------------------------------------------------------------
# Who can read a live token
# ---------------------------------------------------------------------------


class TestShareListsWithholdTheToken:
    """The audit lists are not a way around ``binder.share``.

    A live token is a bearer credential: anyone holding it opens the whole
    binder on the public router, unauthenticated, for the rest of the TTL. The
    lists are gated on ``binder.view``, which every ``.view`` key hands to
    ``viewer`` automatically — so publishing the token on them let the one role
    deliberately denied ``binder.share`` mint by proxy, indefinitely, by reading
    somebody else's link.
    """

    async def _carrier_with_a_live_link(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, usdot: str
    ) -> tuple[Client, Vehicle, dict]:
        carrier = await _make_carrier(db, admin_user, usdot)
        tractor = await _make_vehicle(db, carrier.id, "7943")
        owner_token = create_access_token(subject=str(admin_user.id))
        made = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/share",
            headers=_auth(owner_token),
            json={},
        )
        assert made.status_code == 201, made.text
        return carrier, tractor, made.json()

    @pytest.mark.asyncio
    async def test_minting_is_the_only_response_that_carries_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier, _, made = await self._carrier_with_a_live_link(
            client, db, admin_user, "BD000150"
        )
        assert made["token"] and made["url"].endswith(made["token"])

    @pytest.mark.asyncio
    async def test_a_viewer_reads_the_audit_lists_without_the_token(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier, tractor, made = await self._carrier_with_a_live_link(
            client, db, admin_user, "BD000151"
        )
        _, viewer_token = await _user_with_role(
            db, carrier, "viewer", "viewer-shares@example.com", admin_user
        )

        # The role cannot mint one itself.
        assert (
            await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/share",
                headers=_auth(viewer_token),
                json={},
            )
        ).status_code == 403

        for url in (
            f"/api/v1/carriers/{carrier.id}/binder/shares",
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/shares",
        ):
            r = await client.get(url, headers=_auth(viewer_token))
            assert r.status_code == 200, f"{url}: {r.text}"
            rows = r.json()
            assert len(rows) == 1, url
            row = rows[0]
            # Still a usable audit row — who minted it, when it dies, how many
            # times it has been opened, and how much was in it.
            assert row["id"] == made["id"]
            assert row["unit_number"] == "7943"
            assert row["is_live"] is True
            assert row["view_count"] == 0
            assert row["expires_at"]
            assert "document_count" in row and "gap_count" in row
            # And nothing that opens the binder.
            assert "token" not in row, url
            assert "url" not in row, url
            assert made["token"] not in r.text, url

    @pytest.mark.asyncio
    async def test_the_view_audit_is_behind_binder_revoke(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The detail row is the one an operator opens to decide to kill a link.

        It also carries the viewer trail — who scanned it, from where, on what
        — so it sits with the permission to end the share rather than with
        ``binder.view``.
        """
        carrier, _, made = await self._carrier_with_a_live_link(
            client, db, admin_user, "BD000152"
        )
        _, viewer_token = await _user_with_role(
            db, carrier, "viewer", "viewer-share-detail@example.com", admin_user
        )
        _, do_token = await _user_with_role(
            db, carrier, "driver_ops", "do-share-detail@example.com", admin_user
        )
        _, fm_token = await _user_with_role(
            db, carrier, "fleet_manager", "fm-share-detail@example.com", admin_user
        )

        url = f"/api/v1/carriers/{carrier.id}/binder/shares/{made['id']}"
        # binder.view is not enough — for the role that cannot mint, or the one
        # that can mint but cannot revoke.
        assert (await client.get(url, headers=_auth(viewer_token))).status_code == 403
        assert (await client.get(url, headers=_auth(do_token))).status_code == 403

        allowed = await client.get(url, headers=_auth(fm_token))
        assert allowed.status_code == 200, allowed.text
        # Not even here: the operator deciding whether to revoke does not need
        # to be handed the credential to read the audit of who used it.
        assert "token" not in allowed.json()
        assert made["token"] not in allowed.text

    @pytest.mark.asyncio
    async def test_the_token_is_absent_from_the_openapi_list_schemas(self):
        """Pinned on the schema, not just on one response.

        A route added later that returns ``ShareLinkRead`` inherits the
        omission; a field put back on the shared model would fail here even if
        no test happened to call that route.
        """
        from src.main import app

        schemas = app.openapi()["components"]["schemas"]
        assert set(schemas["ShareLinkRead"]["properties"]) & {"token", "url"} == set()
        assert (
            set(schemas["ShareLinkDetailRead"]["properties"]) & {"token", "url"}
            == set()
        )
        # And the mint response still hands it over exactly once.
        assert {"token", "url"} <= set(schemas["ShareLinkMintRead"]["properties"])


# ---------------------------------------------------------------------------
# Addressing one document for attachment
# ---------------------------------------------------------------------------


class TestDeliverOneBinderDocument:
    """ "Send me 7943's cab card" — a key, not a megabyte of decoded PDF."""

    @pytest.mark.asyncio
    async def test_returns_the_key_and_the_download_route(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000160")
        tractor = await _make_vehicle(db, carrier.id, "7943")
        doc = await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=tractor.id,
            document_type="IRP apportioned registration cab card",
        )

        stub = MagicMock()
        stub.object_exists.return_value = True
        with patch("src.api.v1.endpoints.binder.get_s3_service", return_value=stub):
            r = await client.get(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}"
                f"/documents/{doc.id}/deliver",
                headers=_auth(admin_token),
            )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["document_id"] == doc.id
        assert body["document_type"] == "IRP apportioned registration cab card"
        assert body["s3_key"] == f"docs/{doc.id}.pdf"
        assert body["mime_type"] == "application/pdf"
        assert (
            body["download_url"].endswith(
                f"/vehicles/{tractor.id}/documents/{doc.id}/files/1"
            )
            or "/files/" in body["download_url"]
        )

    @pytest.mark.asyncio
    async def test_a_missing_object_reports_no_key_rather_than_a_dead_one(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000161")
        tractor = await _make_vehicle(db, carrier.id, "7943")
        doc = await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=tractor.id,
            document_type="Lease agreement",
        )

        stub = MagicMock()
        stub.object_exists.return_value = False
        with patch("src.api.v1.endpoints.binder.get_s3_service", return_value=stub):
            r = await client.get(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}"
                f"/documents/{doc.id}/deliver",
                headers=_auth(admin_token),
            )
        assert r.status_code == 200, r.text
        # An honest absence beats a key that 404s at the roadside.
        assert r.json()["s3_key"] is None
        assert r.json()["filename"]

    @pytest.mark.asyncio
    async def test_a_document_outside_this_truck_binder_is_a_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The scoping is the security property, and it is the whole guard.

        The route takes a bare ``document_id`` and resolves it through the
        composed binder rather than the documents table, so a caller cannot
        turn a binder permission into a read of any document row the carrier
        owns — a driver's medical card, say, or another truck's paperwork.
        """
        carrier = await _make_carrier(db, admin_user, "BD000162")
        tractor = await _make_vehicle(db, carrier.id, "7943")
        other_truck = await _make_vehicle(db, carrier.id, "8055")

        # Same carrier, real document, just not in this truck's binder.
        elsewhere = await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=other_truck.id,
            document_type="Lease agreement",
        )
        driver = Driver(client_id=carrier.id, first_name="Rosa", last_name="R")
        await driver.save(db)
        personal = await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.driver,
            entity_id=driver.id,
            document_type="CDL front",
        )

        stub = MagicMock()
        stub.object_exists.return_value = True
        with patch("src.api.v1.endpoints.binder.get_s3_service", return_value=stub):
            for doc_id in (elsewhere.id, personal.id, 999_999):
                r = await client.get(
                    f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}"
                    f"/documents/{doc_id}/deliver",
                    headers=_auth(admin_token),
                )
                assert r.status_code == 404, f"{doc_id}: {r.text}"
                assert r.json()["detail"] == (
                    "That document is not in this truck's binder."
                )
        # Nothing was even asked of storage for a document it refused.
        stub.object_exists.assert_not_called()


# ---------------------------------------------------------------------------
# The cover logo
# ---------------------------------------------------------------------------

_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


class TestCoverLogo:
    @pytest.mark.asyncio
    async def test_upload_then_read_then_delete(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000170")

        stub = MagicMock()
        stub.upload_file.return_value = True
        with patch("src.api.v1.endpoints.binder.get_s3_service", return_value=stub):
            up = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/settings/cover-logo",
                headers=_auth(admin_token),
                files={"file": ("logo.png", _PNG, "image/png")},
            )
        assert up.status_code == 200, up.text
        assert up.json()["cover_page"]["has_logo"] is True
        # One object per carrier, under the tenant prefix the delivery tool
        # refuses to sign outside of.
        key = stub.upload_file.call_args[0][1]
        assert key.startswith(f"clients/{carrier.id}/")

        with _mock_binder_storage() as s3:
            s3.download_file.return_value = _PNG
            got = await client.get(
                f"/api/v1/carriers/{carrier.id}/binder/settings/cover-logo",
                headers=_auth(admin_token),
            )
        assert got.status_code == 200
        assert got.headers["content-type"] == "image/png"
        assert got.headers["x-content-type-options"] == "nosniff"
        assert got.content == _PNG

        gone = await client.delete(
            f"/api/v1/carriers/{carrier.id}/binder/settings/cover-logo",
            headers=_auth(admin_token),
        )
        assert gone.status_code == 200
        assert gone.json()["cover_page"]["has_logo"] is False

        # And the preview stops answering once the setting no longer points
        # at an object, even though the object itself is left in the bucket.
        with _mock_binder_storage() as s3:
            s3.download_file.return_value = _PNG
            after = await client.get(
                f"/api/v1/carriers/{carrier.id}/binder/settings/cover-logo",
                headers=_auth(admin_token),
            )
        assert after.status_code == 404
        s3.download_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_markup_wearing_a_png_filename_is_refused(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Sniffed, not trusted.

        The cover page is rendered for a third party with no relationship to
        the carrier that uploaded this, so the one thing the object must not be
        is markup served from our own origin.
        """
        carrier = await _make_carrier(db, admin_user, "BD000171")

        stub = MagicMock()
        stub.upload_file.return_value = True
        with patch("src.api.v1.endpoints.binder.get_s3_service", return_value=stub):
            r = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/settings/cover-logo",
                headers=_auth(admin_token),
                files={
                    "file": (
                        "logo.png",
                        b"<html><script>x</script></html>",
                        "image/png",
                    )
                },
            )
        assert r.status_code == 415
        assert "PNG, JPEG, or WebP" in r.json()["detail"]
        stub.upload_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_writing_the_logo_needs_settings_manage(
        self, client: AsyncClient, db: AsyncSession, admin_user: User
    ):
        """The logo is a setting, so it sits with the rest of the settings.

        ``fleet_manager`` holds every binder permission there is, including
        ``binder.manage`` — and still cannot change the carrier's letterhead,
        which is the same line ``PATCH /binder/settings`` draws.
        """
        carrier = await _make_carrier(db, admin_user, "BD000172")
        _, fm_token = await _user_with_role(
            db, carrier, "fleet_manager", "fm-logo@example.com", admin_user
        )

        stub = MagicMock()
        stub.upload_file.return_value = True
        with patch("src.api.v1.endpoints.binder.get_s3_service", return_value=stub):
            up = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/settings/cover-logo",
                headers=_auth(fm_token),
                files={"file": ("logo.png", _PNG, "image/png")},
            )
        assert up.status_code == 403
        stub.upload_file.assert_not_called()

        rm = await client.delete(
            f"/api/v1/carriers/{carrier.id}/binder/settings/cover-logo",
            headers=_auth(fm_token),
        )
        assert rm.status_code == 403

        # Reading it back for the settings preview is only binder.view.
        with _mock_binder_storage():
            preview = await client.get(
                f"/api/v1/carriers/{carrier.id}/binder/settings/cover-logo",
                headers=_auth(fm_token),
            )
        assert preview.status_code == 404
        assert preview.json()["detail"] == "No logo uploaded."


# ---------------------------------------------------------------------------
# The rest of the public surface
# ---------------------------------------------------------------------------


class TestPublicBinderFileRoutes:
    """``/pdf`` and ``/logo`` — proxied, never presigned.

    A presigned S3 URL outlives the token that authorized it, which would leave
    an inspector holding a working link to a carrier's paperwork after the
    binder link had died. Both of these therefore stream through the app, and
    both have to answer the same way an expired token does.
    """

    async def _share(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, usdot: str
    ) -> tuple[Client, Vehicle, dict]:
        carrier = await _make_carrier(db, admin_user, usdot)
        tractor = await _make_vehicle(db, carrier.id, "7943")
        await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=tractor.id,
            document_type="Lease agreement",
        )
        owner_token = create_access_token(subject=str(admin_user.id))
        made = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/share",
            headers=_auth(owner_token),
            json={},
        )
        assert made.status_code == 201, made.text
        return carrier, tractor, made.json()

    @pytest.mark.asyncio
    async def test_the_snapshot_downloads_as_one_pdf_and_counts_as_a_view(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The "download all" button, and it is a real opening of the binder."""
        carrier, _, share = await self._share(client, db, admin_user, "BD000180")

        with _mock_binder_storage():
            r = await client.get(f"/api/v1/public/binder/{share['token']}/pdf")
        assert r.status_code == 200, r.text
        assert r.headers["content-type"] == "application/pdf"
        assert r.content.startswith(b"%PDF")
        assert "attachment" in r.headers["content-disposition"]
        assert r.headers["cache-control"] == "private, no-store"

        owner_token = create_access_token(subject=str(admin_user.id))
        audit = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/shares/{share['id']}",
            headers=_auth(owner_token),
        )
        assert audit.json()["view_count"] == 1
        assert audit.json()["views"][0]["surface"] == "pdf"

    @pytest.mark.asyncio
    async def test_a_dead_token_yields_no_pdf(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier, _, share = await self._share(client, db, admin_user, "BD000181")
        owner_token = create_access_token(subject=str(admin_user.id))
        killed = await client.delete(
            f"/api/v1/carriers/{carrier.id}/binder/shares/{share['id']}",
            headers=_auth(owner_token),
        )
        assert killed.status_code == 200

        with _mock_binder_storage() as s3:
            r = await client.get(f"/api/v1/public/binder/{share['token']}/pdf")
        assert r.status_code == 404
        # Refused before anything was rendered or fetched.
        s3.download_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_logo_is_served_to_the_token_and_dies_with_it(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier, _, share = await self._share(client, db, admin_user, "BD000182")
        owner_token = create_access_token(subject=str(admin_user.id))

        # No logo configured: the cover falls back to the company name, and
        # this route says so rather than 500ing on a missing key.
        with _mock_binder_storage():
            none_yet = await client.get(f"/api/v1/public/binder/{share['token']}/logo")
        assert none_yet.status_code == 404
        assert none_yet.json()["detail"] == "No logo configured."

        stub = MagicMock()
        stub.upload_file.return_value = True
        with patch("src.api.v1.endpoints.binder.get_s3_service", return_value=stub):
            up = await client.post(
                f"/api/v1/carriers/{carrier.id}/binder/settings/cover-logo",
                headers=_auth(owner_token),
                files={"file": ("logo.png", _PNG, "image/png")},
            )
        assert up.status_code == 200, up.text

        with _mock_binder_storage() as s3:
            s3.download_file.return_value = _PNG
            r = await client.get(f"/api/v1/public/binder/{share['token']}/logo")
        assert r.status_code == 200
        assert r.content == _PNG
        assert r.headers["content-type"] == "image/png"
        assert r.headers["x-content-type-options"] == "nosniff"

        # An image loading inside a page that was already counted is not a
        # second opening of the binder.
        audit = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/shares/{share['id']}",
            headers=_auth(owner_token),
        )
        assert audit.json()["view_count"] == 0

        # And it stops with the link.
        link = (
            await db.exec(
                select(BinderShareLink).where(BinderShareLink.token == share["token"])
            )
        ).first()
        link.expires_at = datetime.now(UTC) - timedelta(hours=1)
        await link.save(db)

        with _mock_binder_storage() as s3:
            s3.download_file.return_value = _PNG
            expired = await client.get(f"/api/v1/public/binder/{share['token']}/logo")
        assert expired.status_code == 404
        s3.download_file.assert_not_called()


# ---------------------------------------------------------------------------
# The two manager-facing binary routes
# ---------------------------------------------------------------------------


class TestManagerBinaryRoutes:
    """Both stream bytes, so both stay off the agent surface — and both are
    reached here, because ``TestAgentSurfaceContract`` only asserts that they
    are *not* tools, which a broken route would satisfy too."""

    @pytest.mark.asyncio
    async def test_the_binder_downloads_as_one_pdf(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000190")
        tractor = await _make_vehicle(db, carrier.id, "7943")
        await _make_doc(
            db,
            client_id=carrier.id,
            entity_type=EntityType.vehicle,
            entity_id=tractor.id,
            document_type="Lease agreement",
        )

        with _mock_binder_storage():
            r = await client.get(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/pdf",
                headers=_auth(admin_token),
            )
        assert r.status_code == 200, r.text
        assert r.headers["content-type"] == "application/pdf"
        assert r.content.startswith(b"%PDF")
        assert "7943" in r.headers["content-disposition"]

    @pytest.mark.asyncio
    async def test_a_trailer_has_no_binder_to_print(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000191")
        trailer = await _make_vehicle(db, carrier.id, "T-900", vtype="trailer")

        with _mock_binder_storage():
            r = await client.get(
                f"/api/v1/carriers/{carrier.id}/binder/vehicles/{trailer.id}/pdf",
                headers=_auth(admin_token),
            )
        assert r.status_code == 400
        assert "composed for a tractor" in r.json()["detail"]

    @pytest.mark.asyncio
    async def test_the_share_qr_renders_and_is_carrier_scoped(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000192")
        tractor = await _make_vehicle(db, carrier.id, "7943")
        made = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/share",
            headers=_auth(admin_token),
            json={},
        )
        share_id = made.json()["id"]

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/shares/{share_id}/qr.png",
            headers=_auth(admin_token),
        )
        assert r.status_code == 200
        assert r.headers["content-type"] == "image/png"
        assert r.content.startswith(b"\x89PNG\r\n\x1a\n")
        # Tied to a token that expires — nothing may cache it past the link.
        assert r.headers["cache-control"] == "private, max-age=300"

        # Another carrier's link is not renderable through my own path.
        other_owner = User(
            email="other-qr-png@example.com",
            first_name="O",
            last_name="O",
            hashed_password="x",
            is_active=True,
            role=SystemRoleEnum.manager,
        )
        await other_owner.save(db)
        theirs = await _make_carrier(db, other_owner, "BD000193")
        their_truck = await _make_vehicle(db, theirs.id, "X-900")
        their_link = BinderShareLink(
            token="b" * 44,
            client_id=theirs.id,
            vehicle_id=their_truck.id,
            expires_at=datetime.now(UTC) + timedelta(hours=72),
            snapshot={},
            fingerprint="e" * 64,
        )
        await their_link.save(db)

        cross = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/shares/{their_link.id}/qr.png",
            headers=_auth(admin_token),
        )
        assert cross.status_code == 404
