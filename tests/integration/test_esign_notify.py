"""
Integration tests for the rate-limited "Notify Again" endpoints.

POST /api/v1/carriers/{client_id}/esign/agreements/{agreement_id}/notify
POST /api/v1/carriers/{client_id}/esign/packages/{package_id}/notify

Both endpoints re-send the exact same signing email that was sent at
creation time to the still-pending signer(s), rate-limited to once per
15 minutes via the ``last_notified_at`` column added on
``EsignAgreement`` / ``EsignPackage``.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignAgreementStatus,
    EsignEvent,
    EsignEventType,
    EsignPackage,
    EsignPackageStatus,
    EsignSigner,
    EsignTemplate,
)
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from tests.conftest import give_carrier_access

_PATCH_EMAIL = "fleetmule_core.integrations.email.get_email_service"


async def _give_carrier_role(
    db: AsyncSession, user: User, carrier: Client, role_name: str
) -> None:
    """Give *user* legacy membership + a specific carrier-tier role.

    Unlike ``give_carrier_access`` (which always grants ``carrier_owner``),
    this lets tests exercise roles that lack ``esign.manage`` (e.g.
    ``viewer``) to verify the permission gate actually discriminates by
    role rather than just by "has some carrier membership".
    """
    membership_result = await db.exec(
        select(UserClientMembership).where(
            UserClientMembership.user_id == user.id,
            UserClientMembership.client_id == carrier.id,
        )
    )
    if membership_result.one_or_none() is None:
        db.add(
            UserClientMembership(
                user_id=user.id,
                client_id=carrier.id,
                access_scope="full",
            )
        )

    role_result = await db.exec(
        select(CarrierRole).where(CarrierRole.name == role_name)
    )
    role = role_result.one()
    ucr_result = await db.exec(
        select(UserCarrierRole).where(
            UserCarrierRole.user_id == user.id,
            UserCarrierRole.carrier_id == carrier.id,
            UserCarrierRole.carrier_role_id == role.id,
        )
    )
    if ucr_result.one_or_none() is None:
        db.add(
            UserCarrierRole(
                user_id=user.id,
                carrier_id=carrier.id,
                carrier_role_id=role.id,
            )
        )
    await db.commit()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_usdot_counter = 0


async def _make_carrier(db: AsyncSession, *, name: str = "Notify Co") -> Client:
    global _usdot_counter
    _usdot_counter += 1
    carrier = Client(
        name=name,
        usdot_number=f"NOTIFY{_usdot_counter:06d}",
        driver_count=1,
        vehicle_count=1,
    )
    await carrier.save(db)
    return carrier


async def _make_template(
    db: AsyncSession, client_id: int, *, suffix: str
) -> EsignTemplate:
    template = EsignTemplate(
        client_id=client_id,
        name=f"Notify Tpl {suffix}",
        category="contract",
        s3_key=f"docs/notify-{suffix}.pdf",
        fields_definition={},
    )
    await template.save(db)
    return template


async def _make_agreement(
    db: AsyncSession,
    *,
    client_id: int,
    template_id: int,
    signer_order_mode: str = "sequential",
    status: str = "pending",
    archived_at: datetime | None = None,
    last_notified_at: datetime | None = None,
    signers: list[dict] | None = None,
) -> EsignAgreement:
    agreement = EsignAgreement(
        client_id=client_id,
        template_id=template_id,
        entity_type="driver",
        entity_id=1,
        status=status,
        signer_order_mode=signer_order_mode,
        archived_at=archived_at,
        last_notified_at=last_notified_at,
    )
    await agreement.save(db)

    for signer_data in signers or [
        {"name": "Signer One", "email": "signer1@example.com", "order": 1}
    ]:
        signer = EsignSigner(agreement_id=agreement.id, **signer_data)
        await signer.save(db)

    # `EsignAgreement.signers` is lazy="selectin" and gets eagerly populated
    # (as an empty list) by CRUDMixin.save()'s session.refresh() call made
    # *before* the signers above existed. Expire it so the endpoint's own
    # selectinload query reloads it fresh from the DB instead of reusing the
    # stale empty collection cached on this identity-mapped object.
    db.expire(agreement, ["signers"])

    return agreement


async def _make_package(
    db: AsyncSession,
    *,
    client_id: int,
    status: str = "pending",
    archived_at: datetime | None = None,
    last_notified_at: datetime | None = None,
    signer_name: str = "Package Signer",
    signer_email: str = "pkg-signer@example.com",
) -> EsignPackage:
    package = EsignPackage(
        client_id=client_id,
        name="Notify Package",
        entity_type="driver",
        entity_id=1,
        signer_name=signer_name,
        signer_email=signer_email,
        status=status,
        archived_at=archived_at,
        last_notified_at=last_notified_at,
    )
    await package.save(db)
    return package


async def _add_package_agreement(
    db: AsyncSession,
    *,
    package: EsignPackage,
    template_id: int,
    order: int,
    signer_order_mode: str = "sequential",
    status: str = "pending",
    signers: list[dict] | None = None,
) -> EsignAgreement:
    agreement = EsignAgreement(
        client_id=package.client_id,
        template_id=template_id,
        entity_type=package.entity_type,
        entity_id=package.entity_id,
        status=status,
        package_id=package.id,
        package_order=order,
        signer_order_mode=signer_order_mode,
    )
    await agreement.save(db)

    for signer_data in signers or [
        {
            "name": package.signer_name,
            "email": package.signer_email,
            "order": 1,
        }
    ]:
        signer = EsignSigner(agreement_id=agreement.id, **signer_data)
        await signer.save(db)

    # See comment in _make_agreement: expire stale cached relationships so
    # the endpoint's selectinload query reloads fresh data.
    db.expire(agreement, ["signers"])
    db.expire(package, ["agreements"])

    return agreement


def _mock_email_service() -> MagicMock:
    svc = MagicMock()
    svc.send_esign_request.return_value = None
    svc.send_esign_package_request.return_value = None
    return svc


# ---------------------------------------------------------------------------
# Agreement notify
# ---------------------------------------------------------------------------


class TestNotifyAgreement:
    @pytest.mark.asyncio
    async def test_notify_sequential_sends_to_first_pending_signer_only(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        template = await _make_template(db, carrier.id, suffix="seq")
        agreement = await _make_agreement(
            db,
            client_id=carrier.id,
            template_id=template.id,
            signer_order_mode="sequential",
            signers=[
                {"name": "First Signer", "email": "first@example.com", "order": 1},
                {"name": "Second Signer", "email": "second@example.com", "order": 2},
            ],
        )

        mock_svc = _mock_email_service()
        with (
            patch(_PATCH_EMAIL, return_value=mock_svc),
            patch("src.utils.email_compat._SUPPORTS_IDEM", True),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/agreements/{agreement.id}/notify",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200, response.text
        assert response.json()["detail"] == "Reminder sent to 1 signer(s)"

        mock_svc.send_esign_request.assert_called_once()
        call_kwargs = mock_svc.send_esign_request.call_args.kwargs
        assert call_kwargs["signer_email"] == "first@example.com"
        assert call_kwargs["client_name"] == carrier.name
        assert f"/sign/{agreement.uuid}/" in call_kwargs["signing_url"]
        assert ":notify:" in call_kwargs["idempotency_key"]
        assert (
            call_kwargs["idempotency_key"]
            != f"esign:agr:{agreement.id}:sgn:{agreement.id}:req"
        )

        # An email_sent event was written for the notified signer.
        events_result = await db.exec(
            select(EsignEvent).where(
                EsignEvent.agreement_id == agreement.id,
                EsignEvent.type == EsignEventType.email_sent,
            )
        )
        events = events_result.all()
        assert len(events) == 1
        assert "first@example.com" in events[0].description
        assert admin_user.email in events[0].description

        assert agreement.last_notified_at is not None

    @pytest.mark.asyncio
    async def test_notify_parallel_skips_already_signed_signers(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        template = await _make_template(db, carrier.id, suffix="par")
        agreement = await _make_agreement(
            db,
            client_id=carrier.id,
            template_id=template.id,
            signer_order_mode="parallel",
            status="partially_signed",
            signers=[
                {
                    "name": "Signed Signer",
                    "email": "signed@example.com",
                    "order": 1,
                    "status": "signed",
                },
                {
                    "name": "Pending Signer A",
                    "email": "pending-a@example.com",
                    "order": 2,
                },
                {
                    "name": "Pending Signer B",
                    "email": "pending-b@example.com",
                    "order": 3,
                },
            ],
        )

        mock_svc = _mock_email_service()
        with patch(_PATCH_EMAIL, return_value=mock_svc):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/agreements/{agreement.id}/notify",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200, response.text
        assert response.json()["detail"] == "Reminder sent to 2 signer(s)"
        assert mock_svc.send_esign_request.call_count == 2
        emailed = {
            c.kwargs["signer_email"] for c in mock_svc.send_esign_request.call_args_list
        }
        assert emailed == {"pending-a@example.com", "pending-b@example.com"}

    @pytest.mark.asyncio
    async def test_notify_within_rate_limit_returns_429(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        template = await _make_template(db, carrier.id, suffix="429")
        agreement = await _make_agreement(
            db,
            client_id=carrier.id,
            template_id=template.id,
            last_notified_at=datetime.now(UTC) - timedelta(minutes=5),
        )

        with patch(_PATCH_EMAIL, return_value=_mock_email_service()):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/agreements/{agreement.id}/notify",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 429
        detail = response.json()["detail"]
        assert "minute" in detail.lower()

    @pytest.mark.asyncio
    async def test_notify_after_rate_limit_window_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        template = await _make_template(db, carrier.id, suffix="after429")
        agreement = await _make_agreement(
            db,
            client_id=carrier.id,
            template_id=template.id,
            last_notified_at=datetime.now(UTC) - timedelta(minutes=16),
        )

        with patch(_PATCH_EMAIL, return_value=_mock_email_service()):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/agreements/{agreement.id}/notify",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200, response.text

    @pytest.mark.asyncio
    async def test_notify_completed_agreement_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        template = await _make_template(db, carrier.id, suffix="completed")
        agreement = await _make_agreement(
            db, client_id=carrier.id, template_id=template.id, status="completed"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/agreements/{agreement.id}/notify",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_notify_voided_agreement_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        template = await _make_template(db, carrier.id, suffix="voided")
        agreement = await _make_agreement(
            db, client_id=carrier.id, template_id=template.id, status="voided"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/agreements/{agreement.id}/notify",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_notify_archived_agreement_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        template = await _make_template(db, carrier.id, suffix="archived")
        agreement = await _make_agreement(
            db,
            client_id=carrier.id,
            template_id=template.id,
            archived_at=datetime.now(UTC),
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/agreements/{agreement.id}/notify",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_notify_all_signers_signed_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        template = await _make_template(db, carrier.id, suffix="allsigned")
        agreement = await _make_agreement(
            db,
            client_id=carrier.id,
            template_id=template.id,
            status="partially_signed",
            signers=[
                {
                    "name": "Signed Only",
                    "email": "signed-only@example.com",
                    "order": 1,
                    "status": "signed",
                }
            ],
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/agreements/{agreement.id}/notify",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400
        assert "no pending signers" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_notify_cross_carrier_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier_a = await _make_carrier(db, name="Tenant A")
        carrier_b = await _make_carrier(db, name="Tenant B")
        await give_carrier_access(db, admin_user, carrier_b)
        template = await _make_template(db, carrier_a.id, suffix="cross")
        agreement = await _make_agreement(
            db, client_id=carrier_a.id, template_id=template.id
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier_b.id}/esign/agreements/{agreement.id}/notify",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_notify_without_carrier_role_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        carrier = await _make_carrier(db)
        # Note: test_user is NOT given carrier access.
        template = await _make_template(db, carrier.id, suffix="norole")
        agreement = await _make_agreement(
            db, client_id=carrier.id, template_id=template.id
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/agreements/{agreement.id}/notify",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_notify_with_viewer_role_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """A user WITH carrier membership but only the ``viewer`` role
        (which lacks ``esign.manage``) must still be denied — the 403
        check must discriminate by permission, not merely by membership.
        """
        carrier = await _make_carrier(db)
        await _give_carrier_role(db, test_user, carrier, "viewer")
        template = await _make_template(db, carrier.id, suffix="viewerrole")
        agreement = await _make_agreement(
            db, client_id=carrier.id, template_id=template.id
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/agreements/{agreement.id}/notify",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_notify_with_carrier_admin_role_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Sanity-check the positive side of the permission gate: a user
        with the ``carrier_admin`` role (which does have ``esign.manage``)
        is allowed through.
        """
        carrier = await _make_carrier(db)
        await _give_carrier_role(db, test_user, carrier, "carrier_admin")
        template = await _make_template(db, carrier.id, suffix="adminrole")
        agreement = await _make_agreement(
            db, client_id=carrier.id, template_id=template.id
        )

        with patch(_PATCH_EMAIL, return_value=_mock_email_service()):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/agreements/{agreement.id}/notify",
                headers={"Authorization": f"Bearer {test_token}"},
            )

        assert response.status_code == 200, response.text

    @pytest.mark.asyncio
    async def test_notify_package_child_agreement_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Notifying an agreement that belongs to a package via the
        agreement-level endpoint must be rejected — it would bypass the
        package-level rate limit. Callers must use the package notify
        action instead.
        """
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        template = await _make_template(db, carrier.id, suffix="pkgchild")
        package = await _make_package(db, client_id=carrier.id)
        agreement = await _add_package_agreement(
            db, package=package, template_id=template.id, order=1
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/agreements/{agreement.id}/notify",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400
        assert "package" in response.json()["detail"].lower()


# ---------------------------------------------------------------------------
# Package notify
# ---------------------------------------------------------------------------


class TestNotifyPackage:
    @pytest.mark.asyncio
    async def test_notify_sequential_package_sends_one_email(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        template1 = await _make_template(db, carrier.id, suffix="pkg-seq-1")
        template2 = await _make_template(db, carrier.id, suffix="pkg-seq-2")
        package = await _make_package(db, client_id=carrier.id)
        await _add_package_agreement(
            db, package=package, template_id=template1.id, order=1
        )
        await _add_package_agreement(
            db, package=package, template_id=template2.id, order=2
        )

        mock_svc = _mock_email_service()
        with (
            patch(_PATCH_EMAIL, return_value=mock_svc),
            patch("src.utils.email_compat._SUPPORTS_IDEM", True),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/packages/{package.id}/notify",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200, response.text
        mock_svc.send_esign_package_request.assert_called_once()
        mock_svc.send_esign_request.assert_not_called()

        call_kwargs = mock_svc.send_esign_package_request.call_args.kwargs
        assert call_kwargs["signer_email"] == package.signer_email
        assert call_kwargs["document_count"] == 2
        assert f"/sign/package/{package.uuid}/" in call_kwargs["signing_url"]
        assert ":notify:" in call_kwargs["idempotency_key"]

        events_result = await db.exec(
            select(EsignEvent).where(EsignEvent.type == EsignEventType.email_sent)
        )
        events = events_result.all()
        assert len(events) == 2  # one per child agreement

        assert package.last_notified_at is not None

    @pytest.mark.asyncio
    async def test_notify_parallel_package_sends_per_pending_signer(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        template1 = await _make_template(db, carrier.id, suffix="pkg-par-1")
        template2 = await _make_template(db, carrier.id, suffix="pkg-par-2")
        package = await _make_package(db, client_id=carrier.id, status="in_progress")
        await _add_package_agreement(
            db,
            package=package,
            template_id=template1.id,
            order=1,
            signer_order_mode="parallel",
            status="partially_signed",
            signers=[
                {
                    "name": "Signed",
                    "email": "signed@example.com",
                    "order": 1,
                    "status": "signed",
                },
                {"name": "Pending A", "email": "pending-a@example.com", "order": 2},
            ],
        )
        await _add_package_agreement(
            db,
            package=package,
            template_id=template2.id,
            order=2,
            signer_order_mode="parallel",
            signers=[
                {"name": "Pending B", "email": "pending-b@example.com", "order": 1}
            ],
        )

        mock_svc = _mock_email_service()
        with (
            patch(_PATCH_EMAIL, return_value=mock_svc),
            patch("src.utils.email_compat._SUPPORTS_IDEM", True),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/packages/{package.id}/notify",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200, response.text
        mock_svc.send_esign_package_request.assert_not_called()
        assert mock_svc.send_esign_request.call_count == 2
        emailed = {
            c.kwargs["signer_email"] for c in mock_svc.send_esign_request.call_args_list
        }
        assert emailed == {"pending-a@example.com", "pending-b@example.com"}
        for c in mock_svc.send_esign_request.call_args_list:
            assert ":notify:" in c.kwargs["idempotency_key"]

    @pytest.mark.asyncio
    async def test_notify_package_within_rate_limit_returns_429(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        template = await _make_template(db, carrier.id, suffix="pkg429")
        package = await _make_package(
            db,
            client_id=carrier.id,
            last_notified_at=datetime.now(UTC) - timedelta(minutes=5),
        )
        await _add_package_agreement(
            db, package=package, template_id=template.id, order=1
        )

        with patch(_PATCH_EMAIL, return_value=_mock_email_service()):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/packages/{package.id}/notify",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 429
        assert "minute" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_notify_package_after_rate_limit_window_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        template = await _make_template(db, carrier.id, suffix="pkgafter429")
        package = await _make_package(
            db,
            client_id=carrier.id,
            last_notified_at=datetime.now(UTC) - timedelta(minutes=16),
        )
        await _add_package_agreement(
            db, package=package, template_id=template.id, order=1
        )

        with patch(_PATCH_EMAIL, return_value=_mock_email_service()):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/packages/{package.id}/notify",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200, response.text

    @pytest.mark.asyncio
    async def test_notify_completed_package_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        package = await _make_package(
            db, client_id=carrier.id, status=EsignPackageStatus.completed
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/packages/{package.id}/notify",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_notify_voided_package_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        package = await _make_package(
            db, client_id=carrier.id, status=EsignPackageStatus.voided
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/packages/{package.id}/notify",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_notify_archived_package_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db)
        await give_carrier_access(db, admin_user, carrier)
        package = await _make_package(
            db, client_id=carrier.id, archived_at=datetime.now(UTC)
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/packages/{package.id}/notify",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_notify_package_cross_carrier_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier_a = await _make_carrier(db, name="Pkg Tenant A")
        carrier_b = await _make_carrier(db, name="Pkg Tenant B")
        await give_carrier_access(db, admin_user, carrier_b)
        package = await _make_package(db, client_id=carrier_a.id)

        response = await client.post(
            f"/api/v1/carriers/{carrier_b.id}/esign/packages/{package.id}/notify",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_notify_package_without_carrier_role_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        carrier = await _make_carrier(db)
        # Note: test_user is NOT given carrier access.
        package = await _make_package(db, client_id=carrier.id)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/packages/{package.id}/notify",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_notify_package_with_viewer_role_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """A user WITH carrier membership but only the ``viewer`` role
        (which lacks ``esign.manage``) must still be denied.
        """
        carrier = await _make_carrier(db)
        await _give_carrier_role(db, test_user, carrier, "viewer")
        package = await _make_package(db, client_id=carrier.id)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/packages/{package.id}/notify",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_notify_package_with_carrier_admin_role_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Sanity-check the positive side of the permission gate: a user
        with the ``carrier_admin`` role (which does have ``esign.manage``)
        is allowed through.
        """
        carrier = await _make_carrier(db)
        await _give_carrier_role(db, test_user, carrier, "carrier_admin")
        template = await _make_template(db, carrier.id, suffix="pkgadminrole")
        package = await _make_package(db, client_id=carrier.id)
        await _add_package_agreement(
            db, package=package, template_id=template.id, order=1
        )

        with (
            patch(_PATCH_EMAIL, return_value=_mock_email_service()),
            patch("src.utils.email_compat._SUPPORTS_IDEM", True),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/packages/{package.id}/notify",
                headers={"Authorization": f"Bearer {test_token}"},
            )

        assert response.status_code == 200, response.text
