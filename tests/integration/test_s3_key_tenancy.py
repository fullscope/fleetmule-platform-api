"""A carrier may only reference S3 objects that are its own (ENG-993).

Every carrier's files share one bucket and a presigned URL is minted for any
key it is handed, so each route that takes a key from a request body checks it
before storing it, and the routes that hand a stored key back check it again.
"""

from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.esign import EsignTemplate
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.services.binder_service import fetch_document_file
from src.utils.s3_keys import (
    GLOBAL_TEMPLATE_PREFIX,
    is_carrier_key,
    names_other_carrier,
)


async def _carrier(db: AsyncSession, usdot: str, owner: User | None = None) -> Client:
    carrier = Client(name=f"Carrier {usdot}", usdot_number=usdot)
    await carrier.save(db)
    if owner is not None:
        await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
    return carrier


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class TestKeyRules:
    @pytest.mark.parametrize(
        "key",
        [
            "clients/7/driver/1/CDL/cdl.pdf",
            "esign/7/x.pdf",
            "esign/attachments/7/u/x.pdf",
        ],
    )
    def test_own_upload_prefixes_are_the_carriers(self, key: str):
        assert is_carrier_key(key, 7)
        assert not names_other_carrier(key, 7)

    @pytest.mark.parametrize(
        "key",
        [
            "clients/70/driver/1/CDL/cdl.pdf",
            "clients/8/x.pdf",
            "esign/attachments/8/u/x.pdf",
            "permits/8/1/2/permit.pdf",
            "documents/generated/8/x.pdf",
            "clients/7/../8/x.pdf",
        ],
    )
    def test_another_carriers_key_is_neither(self, key: str):
        assert not is_carrier_key(key, 7)
        assert names_other_carrier(key, 7)

    @pytest.mark.parametrize(
        "key",
        [
            "esign/agreements/0b8e/signed.pdf",
            "pev/consent-docs/12/x.pdf",
            "permits/7/1/2/permit.pdf",
            GLOBAL_TEMPLATE_PREFIX + "u/x.pdf",
        ],
    )
    def test_server_written_layouts_are_not_refused_on_read(self, key: str):
        """Read-time refusal must not hide files the platform itself filed."""
        assert not names_other_carrier(key, 7)
        assert not is_carrier_key(key, 7)

    def test_shared_prefix_is_only_admitted_where_asked(self):
        key = GLOBAL_TEMPLATE_PREFIX + "u/x.pdf"
        assert is_carrier_key(key, 7, shared=(GLOBAL_TEMPLATE_PREFIX,))
        assert not is_carrier_key(key, 7)


class TestBinderFileKeys:
    @pytest.mark.asyncio
    async def test_a_foreign_key_is_not_fetched(self):
        binder_file = MagicMock(s3_key="clients/8/vehicle/1/Permit/p.pdf")
        with patch(
            "src.services.binder_service.fetch_binder_file", return_value=b"%PDF"
        ) as fetch:
            assert await fetch_document_file(binder_file, 7) is None
            assert await fetch_document_file(binder_file, 8) == b"%PDF"
        assert fetch.call_count == 1


class TestExportReaders:
    @pytest.mark.asyncio
    async def test_export_drops_foreign_keys_and_off_prefix_claim_files(self):
        from src.services import document_export as de

        def item(key: str, source: str) -> de.ExportItem:
            return de.ExportItem(
                category=de.ExportCategory.incident,
                s3_key=key,
                filename=key.rsplit("/", 1)[-1],
                entity_label=None,
                document_type="",
                source=source,
            )

        entity = [
            item("clients/7/driver/1/CDL/own.pdf", "entity_document_file:1"),
            item("clients/8/driver/1/CDL/foreign.pdf", "entity_document_file:2"),
            item("esign/agreements/u/signed.pdf", "entity_document_file:3"),
        ]
        incidents = [
            item(
                "clients/7/incidents/1/attachments/claim/own.pdf",
                "claim_event_attachment:1",
            ),
            item("esign/agreements/u/claim.pdf", "claim_event_attachment:2"),
        ]
        carrier = MagicMock(id=7)
        with (
            patch.object(de, "_entity_types_for", return_value=[EntityType.driver]),
            patch.object(de, "_collect_entity_documents", return_value=entity),
            patch.object(de, "_collect_incidents", return_value=incidents),
        ):
            items = await de.collect_items(
                MagicMock(), carrier, MagicMock(), {de.ExportCategory.incident}
            )

        assert [i.filename for i in items] == ["own.pdf", "signed.pdf", "own.pdf"]
