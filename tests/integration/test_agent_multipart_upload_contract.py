"""The wire contract between the agent REST client and the upload endpoints.

The agent package builds multipart requests for every ``UploadFile`` route on
the agent surface. Its own tests assert what it hands to httpx; nothing there
can assert that FastAPI parses the result, because that package deliberately
does not depend on FastAPI. This is the other half: the same shapes it emits,
posted at the real endpoints.

The shapes matter because two of them are easy to get wrong and fail only at
runtime. A ``list[UploadFile]`` arrives as several parts sharing one field
name — encode it any other way and the endpoint sees one file or none. Form
fields travelling beside a file are untyped text, so a boolean has to be
spelled the way pydantic reads it back.
"""

from __future__ import annotations

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(name="Agent Upload Carrier", usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _grant_owner(db: AsyncSession, user: User, carrier: Client) -> None:
    membership = UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _part(name: str, field: str = "files") -> tuple[str, tuple[str, bytes, str]]:
    """One multipart part in the list-of-tuples form the agent client emits."""
    return (field, (name, b"%PDF-1.4 fake", "application/pdf"))


class TestListUploadWireShape:
    """``list[UploadFile]`` is several parts sharing one field name."""

    @pytest.mark.asyncio
    async def test_repeated_parts_are_parsed_as_separate_files(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Twenty-one repeated parts must trip the endpoint's own 20-file cap.

        Tripping it is the assertion: the count can only be 21 if FastAPI
        rebuilt the list from the repeated field name. An encoding that
        collapsed them into one value would sail past the cap instead.
        """
        carrier = await _carrier(db, "AGTUP001")
        await _grant_owner(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/bulk-intake",
            files=[_part(f"doc{i}.pdf") for i in range(21)],
            headers=_auth(admin_token),
        )

        assert response.status_code == 400, response.text
        assert "20" in response.text

    @pytest.mark.asyncio
    async def test_empty_file_list_is_rejected_not_misparsed(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """No parts at all must read as "no files", not as one empty file."""
        carrier = await _carrier(db, "AGTUP002")
        await _grant_owner(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/documents/bulk-intake",
            files=[],
            headers=_auth(admin_token),
        )

        assert response.status_code in (400, 422), response.text


class TestSingleUploadWireShape:
    """A lone ``UploadFile`` beside ordinary form fields."""

    @pytest.mark.asyncio
    async def test_file_and_form_fields_travel_together(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A boolean form field must arrive parseable beside the file.

        ``str(True)`` gives "True", which pydantic rejects — the client sends
        the lowercase spelling instead. Posting at a dispute that does not
        exist isolates the parse: reaching the 404 means the body was read,
        whereas a bad field value would have failed at 422 first.
        """
        carrier = await _carrier(db, "AGTUP003")
        await _grant_owner(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/disputes/999999/documents/upload",
            files=[_part("evidence.pdf", field="file")],
            data={"is_lawyer_doc": "true"},
            headers=_auth(admin_token),
        )

        assert response.status_code != 422, response.text
        assert response.status_code == 404, response.text
