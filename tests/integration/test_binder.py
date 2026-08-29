"""Integration tests for the truck-binder endpoints.

Two halves, and the second is the one that matters most:

* the carrier-facing surface — compose, share, revoke, readiness, settings —
  including the RBAC gates on each.
* the **public** surface, where the token is the only credential. Those tests
  assert what an anonymous caller cannot do: read an expired or revoked link,
  reach a file the snapshot never froze, or tell any of those failures apart.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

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
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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
        assert "Generated by Fleetmule for" in body["watermark"]

        documents = [d for s in body["sections"] for d in s["documents"]]
        assert documents, "the pending_review lease should still be shown"
        assert all("is_pending_review" not in d for d in documents)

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
            # Multipart, not binary-returning — but the JSON REST transport
            # cannot drive a multipart body, so a tool built from it is a tool
            # the model can only fail to call.
            "upload_binder_document_bulk",
        ):
            assert op_id not in exposed, (
                f"{op_id} streams binary; as an agent tool it would decode "
                "the bytes as text into the model's context. Mount it on "
                "binder.internal_router."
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
            json={
                "document_type": "Interstellar hauling permit",
                "filename": "x.pdf",
                "file_base64": "cGRm",
            },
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

    @pytest.mark.asyncio
    async def test_qr_card_pdf_downloads(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, "BD000114")
        tractor = await _make_vehicle(db, carrier.id, "U-505")

        card = await client.post(
            f"/api/v1/carriers/{carrier.id}/binder/vehicles/{tractor.id}/qr",
            headers=_auth(admin_token),
        )
        share_id = card.json()["share"]["id"]

        r = await client.get(
            f"/api/v1/carriers/{carrier.id}/binder/shares/{share_id}/qr-card.pdf",
            headers=_auth(admin_token),
        )
        assert r.status_code == 200
        assert r.headers["content-type"] == "application/pdf"
        assert r.content.startswith(b"%PDF")
