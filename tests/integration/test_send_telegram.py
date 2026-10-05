"""
Integration tests for POST /api/v1/carriers/{client_id}/documents/send-telegram
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_client_with_membership(
    db: AsyncSession, user: User, *, usdot: str = "9000001"
) -> Client:
    """Create a carrier and assign *user* as carrier_owner.

    Under RBAC v2 all users — including admin/super_admin — must hold an
    explicit ``user_carrier_roles`` row.  ``auto_assign_carrier_owner`` creates
    the carrier_owner row that satisfies ``require_carrier_permission`` checks.
    """
    c = Client(
        name="TG Test Client",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await c.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=c)
    return c


async def _make_client_with_carrier_owner(
    db: AsyncSession, user: User, *, usdot: str = "9000001"
) -> Client:
    """Membership + carrier_owner role — for admin tests that need carrier access."""
    c = await _make_client_with_membership(db, user, usdot=usdot)
    await auto_assign_carrier_owner(db, user=user, carrier=c)
    return c


async def _make_doc_with_file(
    db: AsyncSession,
    client_id: int,
    *,
    entity_type: EntityType = EntityType.driver,
    entity_id: int = 1,
    s3_key: str = "clients/1/driver/1/CDL/cdl.pdf",
    filename: str = "cdl.pdf",
) -> tuple[EntityDocument, EntityDocumentFile]:
    doc = EntityDocument(
        client_id=client_id,
        entity_type=entity_type,
        entity_id=entity_id,
        document_type="CDL",
        status=DocumentStatus.valid,
    )
    await doc.save(db)
    f = EntityDocumentFile(
        document_id=doc.id,
        s3_key=s3_key,
        filename=filename,
        mime_type="application/pdf",
        size_bytes=1024,
    )
    await f.save(db)
    return doc, f


async def _make_driver(db: AsyncSession, client_id: int) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Test",
        last_name="Driver",
    )
    await driver.save(db)
    return driver


async def _make_vehicle(
    db: AsyncSession, client_id: int, unit_number: str = "T-001"
) -> Vehicle:
    vehicle = Vehicle(
        client_id=client_id,
        unit_number=unit_number,
    )
    await vehicle.save(db)
    return vehicle


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSendTelegramEndpoint:
    """Test POST /api/v1/carriers/{client_id}/documents/send-telegram"""

    @pytest.mark.asyncio
    async def test_send_telegram_no_chat_id_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """User without telegram_chat_id gets 400."""
        # Ensure no telegram_chat_id
        admin_user.telegram_chat_id = None
        await admin_user.save(db)

        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9100001")

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/send-telegram",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400
        assert (
            "telegram_chat_id" in resp.json()["detail"].lower()
            or "telegram" in resp.json()["detail"].lower()
        )

    @pytest.mark.asyncio
    async def test_send_telegram_no_bot_token_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Server without TELEGRAM_BOT_TOKEN configured returns 400."""
        admin_user.telegram_chat_id = "123456789"
        await admin_user.save(db)

        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9100002")

        # Patch settings so bot token is empty
        mock_settings = MagicMock()
        mock_settings.TELEGRAM_BOT_TOKEN = SecretStr("")

        with patch(
            "src.api.v1.endpoints.documents.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/send-telegram",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 400
        assert (
            "not configured" in resp.json()["detail"].lower()
            or "telegram" in resp.json()["detail"].lower()
        )

    @pytest.mark.asyncio
    async def test_send_telegram_no_documents_returns_zero_counts(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        mock_s3,
    ):
        """Client with no documents returns sent_count=0, failed_count=0."""
        admin_user.telegram_chat_id = "123456789"
        await admin_user.save(db)

        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9100003")

        mock_settings = MagicMock()
        mock_settings.TELEGRAM_BOT_TOKEN = SecretStr("test-bot-token")
        mock_s3 = MagicMock()

        with (
            patch(
                "src.api.v1.endpoints.documents.get_settings",
                return_value=mock_settings,
            ),
            patch(
                "src.api.v1.endpoints.documents.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.telegram_share_service.TelegramShareService.send_document",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/send-telegram",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["sent_count"] == 0
        assert data["failed_count"] == 0
        assert data["errors"] == []

    @pytest.mark.asyncio
    async def test_send_telegram_happy_path_all_sent(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Happy path: documents exist, S3 and Telegram succeed — sent_count equals file count."""
        admin_user.telegram_chat_id = "123456789"
        await admin_user.save(db)

        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9100004")
        await _make_doc_with_file(
            db,
            c.id,
            entity_type=EntityType.carrier,
            entity_id=c.id,
            s3_key="clients/1/carrier/auth.pdf",
            filename="auth.pdf",
        )
        await _make_doc_with_file(
            db,
            c.id,
            entity_type=EntityType.carrier,
            entity_id=c.id,
            s3_key="clients/1/carrier/ucr.pdf",
            filename="ucr.pdf",
        )

        mock_settings = MagicMock()
        mock_settings.TELEGRAM_BOT_TOKEN = SecretStr("test-bot-token")

        mock_s3 = MagicMock()
        mock_s3.download_object = AsyncMock(return_value=b"fake-pdf-bytes")

        with (
            patch(
                "src.api.v1.endpoints.documents.get_settings",
                return_value=mock_settings,
            ),
            patch(
                "src.api.v1.endpoints.documents.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.telegram_share_service.TelegramShareService.send_document",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/send-telegram",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["sent_count"] == 2
        assert data["failed_count"] == 0
        assert data["errors"] == []

    @pytest.mark.asyncio
    async def test_send_telegram_s3_failure_counts_in_failed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When S3 download returns None, the file counts as failed."""
        admin_user.telegram_chat_id = "123456789"
        await admin_user.save(db)

        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9100005")
        await _make_doc_with_file(
            db,
            c.id,
            entity_type=EntityType.carrier,
            entity_id=c.id,
            s3_key="clients/1/carrier/auth.pdf",
            filename="auth.pdf",
        )

        mock_settings = MagicMock()
        mock_settings.TELEGRAM_BOT_TOKEN = SecretStr("test-bot-token")

        mock_s3 = MagicMock()
        mock_s3.download_object = AsyncMock(return_value=None)

        with (
            patch(
                "src.api.v1.endpoints.documents.get_settings",
                return_value=mock_settings,
            ),
            patch(
                "src.api.v1.endpoints.documents.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/send-telegram",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["sent_count"] == 0
        assert data["failed_count"] == 1
        assert len(data["errors"]) == 1

    @pytest.mark.asyncio
    async def test_send_telegram_telegram_failure_counts_in_failed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When Telegram API returns failure, the file counts as failed."""
        admin_user.telegram_chat_id = "123456789"
        await admin_user.save(db)

        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9100006")
        await _make_doc_with_file(
            db,
            c.id,
            entity_type=EntityType.carrier,
            entity_id=c.id,
            s3_key="clients/1/carrier/auth.pdf",
            filename="auth.pdf",
        )

        mock_settings = MagicMock()
        mock_settings.TELEGRAM_BOT_TOKEN = SecretStr("test-bot-token")

        mock_s3 = MagicMock()
        mock_s3.download_object = AsyncMock(return_value=b"fake-bytes")

        with (
            patch(
                "src.api.v1.endpoints.documents.get_settings",
                return_value=mock_settings,
            ),
            patch(
                "src.api.v1.endpoints.documents.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.telegram_share_service.TelegramShareService.send_document",
                new_callable=AsyncMock,
                return_value=False,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/send-telegram",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["sent_count"] == 0
        assert data["failed_count"] == 1
        assert len(data["errors"]) == 1

    @pytest.mark.asyncio
    async def test_send_telegram_permission_denied(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_token: str,
    ):
        """User without a carrier role on the carrier is denied (403).

        Under RBAC v2 there is no admin bypass — all users must hold an
        explicit ``user_carrier_roles`` row.  Creating the carrier WITHOUT
        calling ``auto_assign_carrier_owner`` for ``test_user`` ensures the
        permission check fails.
        """
        c = Client(name="No-Access Carrier", usdot_number="9100007")
        await c.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/send-telegram",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_send_telegram_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """No auth token returns 401."""
        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9100008")

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/send-telegram",
        )

        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# Driver-scoped send-telegram endpoint
# ---------------------------------------------------------------------------


class TestSendDriverDocumentsToTelegram:
    """Test POST /api/v1/carriers/{client_id}/documents/drivers/{driver_id}/send-telegram"""

    @pytest.mark.asyncio
    async def test_send_driver_docs_unauthenticated(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """No auth token returns 401."""
        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9200001")
        driver = await _make_driver(db, c.id)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/drivers/{driver.id}/send-telegram",
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_send_driver_docs_missing_telegram_chat_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """User without telegram_chat_id gets 400."""
        admin_user.telegram_chat_id = None
        await admin_user.save(db)

        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9200002")
        driver = await _make_driver(db, c.id)

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/drivers/{driver.id}/send-telegram",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400
        assert "telegram" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_send_driver_docs_missing_bot_token(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Server without TELEGRAM_BOT_TOKEN configured returns 400."""
        admin_user.telegram_chat_id = "123456789"
        await admin_user.save(db)

        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9200003")
        driver = await _make_driver(db, c.id)

        mock_settings = MagicMock()
        mock_settings.TELEGRAM_BOT_TOKEN = SecretStr("")

        with patch(
            "src.api.v1.endpoints.documents.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/drivers/{driver.id}/send-telegram",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 400
        assert (
            "not configured" in resp.json()["detail"].lower()
            or "telegram" in resp.json()["detail"].lower()
        )

    @pytest.mark.asyncio
    async def test_send_driver_docs_driver_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-existent driver_id returns 404."""
        admin_user.telegram_chat_id = "123456789"
        await admin_user.save(db)

        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9200004")

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/drivers/999999/send-telegram",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_send_driver_docs_no_documents(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        mock_s3,
    ):
        """Driver with no documents returns sent_count=0, failed_count=0."""
        admin_user.telegram_chat_id = "123456789"
        await admin_user.save(db)

        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9200005")
        driver = await _make_driver(db, c.id)

        mock_settings = MagicMock()
        mock_settings.TELEGRAM_BOT_TOKEN = SecretStr("test-bot-token")
        mock_s3 = MagicMock()

        with (
            patch(
                "src.api.v1.endpoints.documents.get_settings",
                return_value=mock_settings,
            ),
            patch(
                "src.api.v1.endpoints.documents.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.telegram_share_service.TelegramShareService.send_document",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/drivers/{driver.id}/send-telegram",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["sent_count"] == 0
        assert data["failed_count"] == 0
        assert data["errors"] == []

    @pytest.mark.asyncio
    async def test_send_driver_docs_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Happy path: driver documents exist, S3 and Telegram succeed — sent_count matches file count."""
        admin_user.telegram_chat_id = "123456789"
        await admin_user.save(db)

        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9200006")
        driver = await _make_driver(db, c.id)

        await _make_doc_with_file(
            db,
            c.id,
            entity_type=EntityType.driver,
            entity_id=driver.id,
            s3_key=f"clients/{c.id}/driver/{driver.id}/CDL/cdl.pdf",
            filename="cdl.pdf",
        )
        await _make_doc_with_file(
            db,
            c.id,
            entity_type=EntityType.driver,
            entity_id=driver.id,
            s3_key=f"clients/{c.id}/driver/{driver.id}/MedCard/med.pdf",
            filename="med.pdf",
        )

        mock_settings = MagicMock()
        mock_settings.TELEGRAM_BOT_TOKEN = SecretStr("test-bot-token")

        mock_s3 = MagicMock()
        mock_s3.download_object = AsyncMock(return_value=b"fake-pdf-bytes")

        with (
            patch(
                "src.api.v1.endpoints.documents.get_settings",
                return_value=mock_settings,
            ),
            patch(
                "src.api.v1.endpoints.documents.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.telegram_share_service.TelegramShareService.send_document",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/drivers/{driver.id}/send-telegram",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["sent_count"] == 2
        assert data["failed_count"] == 0
        assert data["errors"] == []


# ---------------------------------------------------------------------------
# Vehicle-scoped send-telegram endpoint
# ---------------------------------------------------------------------------


class TestSendVehicleDocumentsToTelegram:
    """Test POST /api/v1/carriers/{client_id}/documents/vehicles/{vehicle_id}/send-telegram"""

    @pytest.mark.asyncio
    async def test_send_vehicle_docs_unauthenticated(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """No auth token returns 401."""
        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9300001")
        vehicle = await _make_vehicle(db, c.id, unit_number="V-001")

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/vehicles/{vehicle.id}/send-telegram",
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_send_vehicle_docs_missing_telegram_chat_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """User without telegram_chat_id gets 400."""
        admin_user.telegram_chat_id = None
        await admin_user.save(db)

        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9300002")
        vehicle = await _make_vehicle(db, c.id, unit_number="V-002")

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/vehicles/{vehicle.id}/send-telegram",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400
        assert "telegram" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_send_vehicle_docs_missing_bot_token(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Server without TELEGRAM_BOT_TOKEN configured returns 400."""
        admin_user.telegram_chat_id = "123456789"
        await admin_user.save(db)

        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9300003")
        vehicle = await _make_vehicle(db, c.id, unit_number="V-003")

        mock_settings = MagicMock()
        mock_settings.TELEGRAM_BOT_TOKEN = SecretStr("")

        with patch(
            "src.api.v1.endpoints.documents.get_settings",
            return_value=mock_settings,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/vehicles/{vehicle.id}/send-telegram",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 400
        assert (
            "not configured" in resp.json()["detail"].lower()
            or "telegram" in resp.json()["detail"].lower()
        )

    @pytest.mark.asyncio
    async def test_send_vehicle_docs_vehicle_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-existent vehicle_id returns 404."""
        admin_user.telegram_chat_id = "123456789"
        await admin_user.save(db)

        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9300004")

        resp = await client.post(
            f"/api/v1/carriers/{c.id}/documents/vehicles/999999/send-telegram",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_send_vehicle_docs_no_documents(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        mock_s3,
    ):
        """Vehicle with no documents returns sent_count=0, failed_count=0."""
        admin_user.telegram_chat_id = "123456789"
        await admin_user.save(db)

        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9300005")
        vehicle = await _make_vehicle(db, c.id, unit_number="V-005")

        mock_settings = MagicMock()
        mock_settings.TELEGRAM_BOT_TOKEN = SecretStr("test-bot-token")
        mock_s3 = MagicMock()

        with (
            patch(
                "src.api.v1.endpoints.documents.get_settings",
                return_value=mock_settings,
            ),
            patch(
                "src.api.v1.endpoints.documents.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.telegram_share_service.TelegramShareService.send_document",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/vehicles/{vehicle.id}/send-telegram",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["sent_count"] == 0
        assert data["failed_count"] == 0
        assert data["errors"] == []

    @pytest.mark.asyncio
    async def test_send_vehicle_docs_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Happy path: vehicle documents exist, S3 and Telegram succeed — sent_count matches file count."""
        admin_user.telegram_chat_id = "123456789"
        await admin_user.save(db)

        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9300006")
        vehicle = await _make_vehicle(db, c.id, unit_number="V-006")

        await _make_doc_with_file(
            db,
            c.id,
            entity_type=EntityType.vehicle,
            entity_id=vehicle.id,
            s3_key=f"clients/{c.id}/vehicle/{vehicle.id}/Registration/reg.pdf",
            filename="reg.pdf",
        )
        await _make_doc_with_file(
            db,
            c.id,
            entity_type=EntityType.vehicle,
            entity_id=vehicle.id,
            s3_key=f"clients/{c.id}/vehicle/{vehicle.id}/Inspection/insp.pdf",
            filename="insp.pdf",
        )

        mock_settings = MagicMock()
        mock_settings.TELEGRAM_BOT_TOKEN = SecretStr("test-bot-token")

        mock_s3 = MagicMock()
        mock_s3.download_object = AsyncMock(return_value=b"fake-pdf-bytes")

        with (
            patch(
                "src.api.v1.endpoints.documents.get_settings",
                return_value=mock_settings,
            ),
            patch(
                "src.api.v1.endpoints.documents.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.telegram_share_service.TelegramShareService.send_document",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/vehicles/{vehicle.id}/send-telegram",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["sent_count"] == 2
        assert data["failed_count"] == 0
        assert data["errors"] == []


class TestSendTelegramSkipsForeignKeys:
    """File keys came from request bodies before they were checked, and
    sending downloads each one (ENG-993)."""

    @pytest.mark.asyncio
    async def test_a_file_naming_another_carrier_is_not_downloaded(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        admin_user.telegram_chat_id = "123456789"
        await admin_user.save(db)
        c = await _make_client_with_carrier_owner(db, admin_user, usdot="9100901")
        own = f"clients/{c.id}/carrier/{c.id}/Insurance/coi.pdf"
        foreign = f"clients/{c.id + 1000}/driver/7/CDL/cdl.pdf"
        await _make_doc_with_file(
            db, c.id, entity_type=EntityType.carrier, entity_id=c.id, s3_key=own
        )
        await _make_doc_with_file(
            db, c.id, entity_type=EntityType.carrier, entity_id=c.id, s3_key=foreign
        )
        settings = MagicMock()
        settings.TELEGRAM_BOT_TOKEN = SecretStr("test-bot-token")
        s3 = MagicMock()
        s3.download_object = AsyncMock(return_value=b"%PDF")

        with (
            patch("src.api.v1.endpoints.documents.get_settings", return_value=settings),
            patch("src.api.v1.endpoints.documents.get_s3_service", return_value=s3),
            patch(
                "fleetmule_core.services.telegram_share_service.TelegramShareService.send_document",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{c.id}/documents/send-telegram",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200, resp.text
        assert [c.args[0] for c in s3.download_object.await_args_list] == [own]
