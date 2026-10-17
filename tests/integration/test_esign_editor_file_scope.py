"""Which files the template editor's staff routes may read (ENG-1147).

The preview stamps sample values onto the PDF named by ``s3_key`` and returns
the result, and field detection returns what it read off the file, so whatever
key either accepts is a file the caller gets to see. The global preview was
gated on a read key that managers hold, and both global routes took any
``clients/`` or ``esign/`` key, which let staff read any carrier's stored
documents. The preview now accepts the files ``is_readable_key`` allows: a
carrier's own and global template files on the carrier route, global template
files only on the global one. Global field detection takes global template
files only.
"""

from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from httpx import AsyncClient
from sqlmodel import select

from src.core.security import create_access_token
from tests.conftest import give_carrier_access
from tests.fakes import FakeRedis

_MINIMAL_PDF = (
    b"%PDF-1.4\n"
    b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
    b"3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R>>endobj\n"
    b"xref\n0 4\n"
    b"0000000000 65535 f\r\n"
    b"0000000009 00000 n\r\n"
    b"0000000058 00000 n\r\n"
    b"0000000115 00000 n\r\n"
    b"trailer<</Size 4/Root 1 0 R>>\n"
    b"startxref\n190\n%%EOF\n"
)

GLOBAL_KEY = "esign/templates/global/0b6f/library-form.pdf"


def _overlay_body(s3_key: str | None) -> dict:
    return {
        "template_name": "Preview",
        "renderer_type": "pdf_overlay",
        "overlay_config": {},
        "s3_key": s3_key,
    }


@pytest.fixture
def s3():
    s3 = MagicMock()
    s3.download_file.return_value = _MINIMAL_PDF
    with patch("fleetmule_core.integrations.s3.get_s3_service", return_value=s3):
        yield s3


async def _carrier(db, name: str, dot: str) -> Client:
    carrier = Client(name=name, usdot_number=dot, driver_count=1, vehicle_count=1)
    await carrier.save(db)
    return carrier


async def _person(db, email: str) -> tuple[User, dict]:
    user = User(
        email=email,
        first_name="Pat",
        last_name="Person",
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    token = create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
    )
    return user, {"Authorization": f"Bearer {token}"}


async def _grant(db, user: User, carrier: Client, role_name: str) -> None:
    role = (
        await db.exec(select(CarrierRole).where(CarrierRole.name == role_name))
    ).one()
    db.add(
        UserCarrierRole(user_id=user.id, carrier_id=carrier.id, carrier_role_id=role.id)
    )
    await db.commit()


class TestCarrierPreview:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "key_template",
        [
            "esign/attachments/{own}/5d1c/contract.pdf",
            "esign/{own}/legacy.pdf",
            "clients/{own}/esign/seeded.pdf",
        ],
    )
    async def test_member_previews_own_template_file(
        self, db, client: AsyncClient, s3, key_template: str
    ):
        carrier = await _carrier(db, "Own Files Co", "4470001")
        user, headers = await _person(db, "owner-preview@example.com")
        await give_carrier_access(db, user, carrier)
        key = key_template.format(own=carrier.id)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/preview-pdf",
            json=_overlay_body(key),
            headers=headers,
        )

        assert response.status_code == 200, response.text
        assert response.headers["content-type"] == "application/pdf"
        s3.download_file.assert_called_once_with(key)

    @pytest.mark.asyncio
    async def test_member_previews_global_template_file(
        self, db, client: AsyncClient, s3
    ):
        carrier = await _carrier(db, "Library Co", "4470002")
        user, headers = await _person(db, "library-preview@example.com")
        await give_carrier_access(db, user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/preview-pdf",
            json=_overlay_body(GLOBAL_KEY),
            headers=headers,
        )

        assert response.status_code == 200, response.text
        s3.download_file.assert_called_once_with(GLOBAL_KEY)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "key_template",
        [
            "clients/{other}/driver/7/CDL Front/license.pdf",
            "esign/attachments/{other}/5d1c/contract.pdf",
            "esign/{other}/legacy.pdf",
            "esign/attachments/{own}/../{other}/contract.pdf",
            "esign/agreements/0b6f/signed.pdf",
        ],
    )
    async def test_file_outside_the_carrier_is_refused_unread(
        self, db, client: AsyncClient, s3, key_template: str
    ):
        own = await _carrier(db, "Asking Co", "4470003")
        other = await _carrier(db, "Other Co", "4470004")
        user, headers = await _person(db, "asking-preview@example.com")
        await give_carrier_access(db, user, own)
        key = key_template.format(own=own.id, other=other.id)

        response = await client.post(
            f"/api/v1/carriers/{own.id}/esign/preview-pdf",
            json=_overlay_body(key),
            headers=headers,
        )

        assert response.status_code == 400, response.text
        assert response.json()["detail"] == "Invalid PDF reference."
        s3.download_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_non_member_is_refused(self, db, client: AsyncClient, s3):
        carrier = await _carrier(db, "Closed Co", "4470005")
        elsewhere = await _carrier(db, "Elsewhere Co", "4470006")
        user, headers = await _person(db, "outsider-preview@example.com")
        await give_carrier_access(db, user, elsewhere)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/preview-pdf",
            json=_overlay_body(f"esign/attachments/{carrier.id}/5d1c/contract.pdf"),
            headers=headers,
        )

        assert response.status_code == 403, response.text
        s3.download_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_member_without_esign_manage_is_refused(
        self, db, client: AsyncClient, s3
    ):
        carrier = await _carrier(db, "Recruiting Co", "4470007")
        user, headers = await _person(db, "recruiter-preview@example.com")
        await _grant(db, user, carrier, "recruiter")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/preview-pdf",
            json=_overlay_body(f"esign/attachments/{carrier.id}/5d1c/contract.pdf"),
            headers=headers,
        )

        assert response.status_code == 403, response.text
        s3.download_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_form_template_previews_without_a_file(
        self, db, client: AsyncClient, s3
    ):
        carrier = await _carrier(db, "Form Co", "4470008")
        user, headers = await _person(db, "form-preview@example.com")
        await give_carrier_access(db, user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/preview-pdf",
            json={"template_name": "Form", "content_html": "<p>{{driver_name}}</p>"},
            headers=headers,
        )

        assert response.status_code == 200, response.text
        assert response.content.startswith(b"%PDF")
        s3.download_file.assert_not_called()


class TestGlobalPreview:
    @pytest.mark.asyncio
    async def test_manager_is_refused(self, client: AsyncClient, test_token: str, s3):
        response = await client.post(
            "/api/v1/esign/preview-pdf",
            json=_overlay_body(GLOBAL_KEY),
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403, response.text
        s3.download_file.assert_not_called()

    @staticmethod
    async def _previews_global_file(client: AsyncClient, s3, token: str) -> None:
        response = await client.post(
            "/api/v1/esign/preview-pdf",
            json=_overlay_body(GLOBAL_KEY),
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200, response.text
        s3.download_file.assert_called_once_with(GLOBAL_KEY)

    @pytest.mark.asyncio
    async def test_admin_previews_global_template_file(
        self, client: AsyncClient, admin_token: str, s3
    ):
        await self._previews_global_file(client, s3, admin_token)

    @pytest.mark.asyncio
    async def test_super_admin_previews_global_template_file(
        self, client: AsyncClient, super_admin_token: str, s3
    ):
        await self._previews_global_file(client, s3, super_admin_token)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "key_template",
        [
            "clients/{carrier}/driver/7/CDL Front/license.pdf",
            "esign/attachments/{carrier}/5d1c/contract.pdf",
        ],
    )
    async def test_platform_admin_cannot_read_a_carrier_file(
        self, db, client: AsyncClient, super_admin_token: str, s3, key_template: str
    ):
        carrier = await _carrier(db, "Someone Co", "4470009")

        response = await client.post(
            "/api/v1/esign/preview-pdf",
            json=_overlay_body(key_template.format(carrier=carrier.id)),
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 400, response.text
        s3.download_file.assert_not_called()


class TestGlobalFieldDetection:
    @pytest.fixture(autouse=True)
    def detect(self):
        """No real model call, whichever way a test goes."""
        detect = AsyncMock(return_value=({"page_count": 1}, 10, 5, {}))
        with (
            patch("src.services.overlay_ai_jobs.make_redis", return_value=FakeRedis()),
            patch("src.services.overlay_ai_service.detect_overlay_fields", new=detect),
        ):
            yield detect

    @pytest.mark.asyncio
    async def test_global_template_file_is_accepted(
        self, client: AsyncClient, super_admin_token: str, s3
    ):
        response = await client.post(
            "/api/v1/esign/ai-detect-overlay",
            json={"s3_key": GLOBAL_KEY},
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 200, response.text
        # Submitting and running the job each read the file.
        downloaded = {call.args[0] for call in s3.download_file.call_args_list}
        assert downloaded == {GLOBAL_KEY}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "key_template",
        [
            "clients/{carrier}/driver/7/CDL Front/license.pdf",
            "esign/attachments/{carrier}/5d1c/contract.pdf",
        ],
    )
    async def test_carrier_file_is_refused_unread(
        self, db, client: AsyncClient, super_admin_token: str, s3, key_template: str
    ):
        carrier = await _carrier(db, "Detected Co", "4470010")

        response = await client.post(
            "/api/v1/esign/ai-detect-overlay",
            json={"s3_key": key_template.format(carrier=carrier.id)},
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 403, response.text
        s3.download_file.assert_not_called()
