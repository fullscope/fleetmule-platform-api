"""The two halves of "which vault row is this portal's login" must agree.

``resolve_permit_credential`` here is the **read** side: it is what
``_load_config_and_credential`` hands the portal automation to sign in with.
``portal_login_service.writable_credential`` in ``fleetmule-core`` is the
**write** side: it is the row Molly's setup flow rotates. If the two ever pick
differently, a rotation writes one row while the portal keeps signing in with
another — a login that silently stays broken, with no error anywhere and
nothing in either repo's own tests to notice.

They are two functions because neither repo can call the other's: core cannot
import from this one, and this one cannot import a core module that a pinned
release may not carry. So this is the seam, and a set comparison across the
shapes that actually occur is the only thing holding it.

The one case where they *do* differ is asserted too, because it is deliberate
and a reader finding it later would otherwise read it as the bug this file
exists to catch: a blank seeded shell is not a login, so the read side skips it
and the write side aims at it. They agree again the instant it is written,
which is what makes the divergence safe.
"""

from __future__ import annotations

import pytest
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
from fleetmule_core.models.credential import ClientCredential, CredentialStatus
from fleetmule_core.models.permit import PermitType
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.permit_credential_service import resolve_permit_credential
from tests.conftest import requires_portal_login_core

pytestmark = requires_portal_login_core

PORTAL = PermitType.oregon


@pytest.fixture()
async def carrier(db: AsyncSession) -> Carrier:
    carrier = Carrier(name="Acme Logistics", usdot_number="DOT-RES-1")
    await carrier.save(db)
    return carrier


async def _credential(
    db: AsyncSession,
    carrier: Carrier,
    *,
    portal_name: str,
    permit_type: PermitType | None = PORTAL,
    username: str = "acct",
    password: str = "pw",
    status: CredentialStatus = CredentialStatus.submitted,
) -> ClientCredential:
    credential = ClientCredential(
        client_id=carrier.id,
        permit_type=permit_type,
        portal_name=portal_name,
        username=username,
        password=password,
        status=status,
    )
    await credential.save(db)
    return credential


async def _config(
    db: AsyncSession, carrier: Carrier, *, credential_id: int | None = None
) -> CarrierPermitConfig:
    config = CarrierPermitConfig(
        client_id=carrier.id, permit_type=PORTAL, credential_id=credential_id
    )
    await config.save(db)
    return config


async def _both(db: AsyncSession, carrier: Carrier) -> tuple[int | None, int | None]:
    """``(read side, write side)`` — the credential id each would pick."""
    from fleetmule_core.services.portal_login_service import writable_credential

    read = await resolve_permit_credential(db, carrier.id, PORTAL)
    write = await writable_credential(db, carrier.id, PORTAL)
    return (read.id if read else None, write.id if write else None)


async def test_a_carrier_with_nothing_stored_agrees_on_nothing(
    db: AsyncSession, carrier: Carrier
) -> None:
    assert await _both(db, carrier) == (None, None)


async def test_the_config_link_wins_on_both_sides(
    db: AsyncSession, carrier: Carrier
) -> None:
    """The carrier picked this row by hand; neither side may pick another."""
    linked = await _credential(db, carrier, portal_name="Oregon (ours)")
    await _credential(db, carrier, portal_name="Oregon (old)")
    await _config(db, carrier, credential_id=linked.id)

    assert await _both(db, carrier) == (linked.id, linked.id)


async def test_the_permit_type_binding_wins_when_no_config_links_one(
    db: AsyncSession, carrier: Carrier
) -> None:
    bound = await _credential(db, carrier, portal_name="Oregon WMT")
    await _credential(db, carrier, portal_name="Some other login", permit_type=None)
    await _config(db, carrier)

    assert await _both(db, carrier) == (bound.id, bound.id)


async def test_the_tie_break_is_the_same_on_both_sides(
    db: AsyncSession, carrier: Carrier
) -> None:
    """Two rows bound to one portal is a mess; picking different ones is worse.

    Verified beats submitted, and the newest row breaks a tie within a status —
    asserted here rather than in either repo, because the *agreement* is the
    property and each side's own test could pin a different rule and pass.
    """
    await _credential(db, carrier, portal_name="Oregon A")
    verified = await _credential(
        db, carrier, portal_name="Oregon B", status=CredentialStatus.verified
    )
    await _credential(db, carrier, portal_name="Oregon C")

    read, write = await _both(db, carrier)
    assert read == write == verified.id


async def test_the_newest_wins_within_one_status(
    db: AsyncSession, carrier: Carrier
) -> None:
    await _credential(db, carrier, portal_name="Oregon A")
    newest = await _credential(db, carrier, portal_name="Oregon B")

    read, write = await _both(db, carrier)
    assert read == write == newest.id


async def test_a_blank_shell_is_the_one_deliberate_divergence(
    db: AsyncSession, carrier: Carrier
) -> None:
    """``ensure_permit_portal_credentials`` seeds empty rows for every portal.

    The read side skips them — an empty username and password is not a login —
    and the write side aims at them, because writing into the seeded row is how
    the carrier ends up with one row rather than two. They agree again the
    moment it is written, which is the half that matters.
    """
    from fleetmule_core.services.portal_login_service import writable_credential

    shell = await _credential(
        db,
        carrier,
        portal_name="oregon_permit_portal",
        username="",
        password="",
        status=CredentialStatus.missing,
    )

    assert await _both(db, carrier) == (None, shell.id)

    shell.username = "acct-9"
    shell.password = "pw"
    shell.status = CredentialStatus.submitted
    await shell.save(db)

    read = await resolve_permit_credential(db, carrier.id, PORTAL)
    write = await writable_credential(db, carrier.id, PORTAL)
    assert read.id == write.id == shell.id


async def test_a_row_only_a_keyword_match_reaches_is_left_to_the_read_side(
    db: AsyncSession, carrier: Carrier
) -> None:
    """A legacy row with no ``permit_type`` is a guess, and a write must not guess.

    The read side salvages it; the write side answers ``None``, which means
    "create a properly bound row" — and once that row exists and the config
    points at it, the read side's first tier finds it and the guess is retired.
    """
    await _credential(db, carrier, portal_name="Oregon WMT login", permit_type=None)

    read, write = await _both(db, carrier)
    assert read is not None
    assert write is None
