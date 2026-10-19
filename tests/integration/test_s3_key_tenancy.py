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
from fleetmule_core.models.esign import EsignAgreement, EsignStatus, EsignTemplate
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.services.binder_service import fetch_document_file
from src.utils.s3_keys import (
    GLOBAL_TEMPLATE_PREFIX,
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
    def test_another_carriers_key_is_refused(self, key: str):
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


async def _agreement_key(db: AsyncSession, carrier: Client) -> str:
    template = EsignTemplate(
        client_id=carrier.id,
        name="Tenancy Doc",
        category="contract",
        s3_key=f"esign/{carrier.id}/tenancy.pdf",
        fields_definition={},
        status=EsignStatus.active,
    )
    await template.save(db)
    agreement = EsignAgreement(
        client_id=carrier.id,
        template_id=template.id,
        entity_type="driver",
        entity_id=1,
        status="completed",
    )
    await agreement.save(db)
    return f"esign/agreements/{agreement.uuid}/signed.pdf"


class TestBinderFileKeys:
    """A binder file is a document file: served by the download route's rule."""

    @pytest.mark.asyncio
    async def test_only_the_carriers_own_files_are_fetched(self, db: AsyncSession):
        mine = await _carrier(db, "S3K0010")
        theirs = await _carrier(db, "S3K0011")
        own_agreement = await _agreement_key(db, mine)
        their_agreement = await _agreement_key(db, theirs)
        keys = {
            f"clients/{mine.id}/vehicle/1/Permit/p.pdf": True,
            f"clients/{theirs.id}/vehicle/1/Permit/p.pdf": False,
            own_agreement: True,
            their_agreement: False,
        }
        with patch(
            "src.services.binder_service.fetch_binder_file", return_value=b"%PDF"
        ) as fetch:
            for key, served in keys.items():
                got = await fetch_document_file(db, MagicMock(s3_key=key), mine.id)
                assert (got == b"%PDF") is served, key
        assert fetch.call_count == 2


class TestExportReaders:
    @pytest.mark.asyncio
    async def test_each_source_is_held_to_its_own_downloads_rule(
        self, db: AsyncSession
    ):
        from src.services import document_export as de

        mine = await _carrier(db, "S3K0012")
        theirs = await _carrier(db, "S3K0013")
        own_agreement = await _agreement_key(db, mine)
        their_agreement = await _agreement_key(db, theirs)

        def item(key: str, source: str, name: str) -> de.ExportItem:
            return de.ExportItem(
                category=de.ExportCategory.incident,
                s3_key=key,
                filename=name,
                entity_label=None,
                document_type="",
                source=source,
            )

        entity = [
            item(
                f"clients/{mine.id}/driver/1/CDL/a.pdf", "entity_document_file:1", "own"
            ),
            item(
                f"clients/{theirs.id}/driver/1/CDL/b.pdf",
                "entity_document_file:2",
                "x1",
            ),
            item(own_agreement, "entity_document_file:3", "own-agreement"),
            item(their_agreement, "entity_document_file:4", "x2"),
        ]
        incidents = [
            item(
                f"clients/{mine.id}/incidents/1/attachments/claim/c.pdf",
                "claim_event_attachment:1",
                "own-claim",
            ),
            item(own_agreement, "claim_event_attachment:2", "x3"),
            item(
                f"clients/{theirs.id}/incidents/1/i.pdf", "incident_attachment:1", "x4"
            ),
        ]
        with (
            patch.object(de, "_entity_types_for", return_value=[EntityType.driver]),
            patch.object(de, "_collect_entity_documents", return_value=entity),
            patch.object(de, "_collect_incidents", return_value=incidents),
        ):
            items = await de.collect_items(
                db, mine, MagicMock(), {de.ExportCategory.incident}
            )

        assert sorted(i.filename for i in items) == [
            "own",
            "own-agreement",
            "own-claim",
        ]
