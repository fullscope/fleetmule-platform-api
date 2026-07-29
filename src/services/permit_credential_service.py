"""Permit portal credentials: seeding and resolution.

A vault row is bound to a state permit portal by its ``permit_type`` column —
set explicitly by the operator when they add the login. ``portal_name`` is free
text (carriers name rows whatever makes sense to them) and must never be the
thing that decides which portal a login belongs to; it is only a last-resort
fallback here for rows created before the explicit binding existed.
"""

import re

import structlog
from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
from fleetmule_core.models.credential import ClientCredential, CredentialStatus
from fleetmule_core.models.permit import PermitType
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

logger = structlog.get_logger()

# Portal definitions matching the naming convention in permit_automation.py:
# portal_name = f"{permit_type}_permit_portal"
PERMIT_PORTAL_DEFINITIONS = [
    {
        "permit_type": PermitType.oregon,
        "portal_name": "oregon_permit_portal",
        "portal_url": "https://www.oregontruckingonline.com",
        "notes": "Oregon CMV permit (free, annual renewal)",
    },
    {
        "permit_type": PermitType.new_york,
        "portal_name": "new_york_permit_portal",
        "portal_url": "https://www.tax.ny.gov/online/hut/",
        "notes": "NY Highway Use Tax permit ($1.50/truck, biennial)",
    },
    {
        "permit_type": PermitType.kentucky,
        "portal_name": "kentucky_permit_portal",
        "portal_url": "https://drive.ky.gov/motor-carriers/",
        "notes": "Kentucky KYU Weight Distance permit (free, annual)",
    },
    {
        "permit_type": PermitType.new_mexico,
        "portal_name": "new_mexico_permit_portal",
        "portal_url": "https://www.tax.newmexico.gov/online-services/",
        "notes": "New Mexico CMV permit ($10/year, annual)",
    },
    {
        "permit_type": PermitType.california_ctc,
        "portal_name": "california_ctc_permit_portal",
        "portal_url": "https://www.dmv.ca.gov/portal/commercial-vehicles/",
        "notes": "California Carrier Transport Certificate (variable cost)",
    },
    {
        "permit_type": PermitType.lease_agreement,
        "portal_name": "lease_agreement_permit_portal",
        "portal_url": None,
        "notes": "Lease agreement filing (free, annual)",
    },
]

# Keyword aliases used ONLY to salvage legacy rows that predate the explicit
# ``permit_type`` binding. Matching is whole-token (see ``_name_matches``), so
# short aliases like "ky" hit "KY permits" but not "Kyle's login".
PERMIT_PORTAL_ALIASES: dict[PermitType, tuple[str, ...]] = {
    PermitType.kentucky: ("kentucky", "kyu", "kytc", "kyid", "ky"),
    PermitType.oregon: ("oregon", "wmt", "oregontrucking", "tol", "or"),
    PermitType.new_mexico: ("new mexico", "newmexico", "tap", "wdt", "nm"),
    PermitType.new_york: ("new york", "newyork", "oscar", "hut", "ny"),
    PermitType.california_ctc: (
        "california",
        "clean truck check",
        "cleantruckcheck",
        "ctc",
        "arb",
        "ca",
    ),
}


def _normalize_portal_name(portal_name: str | None) -> str:
    """Lower-case and split a free-text portal name into space-joined tokens."""
    return re.sub(r"[^a-z0-9]+", " ", (portal_name or "").lower()).strip()


def _name_matches(portal_name: str | None, permit_type: PermitType) -> bool:
    """True when *portal_name* mentions *permit_type*'s portal by keyword.

    Whole-token match against the normalized name, and only when no OTHER
    portal's keywords match too — a row named "NY + NM logins" is ambiguous, and
    guessing there would hand the automation the wrong portal's login.
    """
    padded = f" {_normalize_portal_name(portal_name)} "
    if padded.isspace():
        return False

    def hits(pt: PermitType) -> bool:
        return any(
            f" {alias} " in padded for alias in PERMIT_PORTAL_ALIASES.get(pt, ())
        )

    if not hits(permit_type):
        return False
    return not any(
        other != permit_type and hits(other) for other in PERMIT_PORTAL_ALIASES
    )


def _is_usable(credential: ClientCredential) -> bool:
    """True when the row actually carries a login (not a blank seeded shell)."""
    return bool(
        (credential.username or "").strip() and (credential.password or "").strip()
    )


def _status_rank(credential: ClientCredential) -> int:
    """Prefer a verified login, then a submitted one, over anything else."""
    order = {CredentialStatus.verified: 0, CredentialStatus.submitted: 1}
    return order.get(credential.status, 2)


async def resolve_permit_credential(
    db: AsyncSession, client_id: int, permit_type: PermitType | str
) -> ClientCredential | None:
    """Return the vault login to use for *client_id*'s *permit_type* portal.

    Resolution order, most explicit first:

    1. The credential linked on the carrier's ``CarrierPermitConfig`` for this
       portal — the carrier picked it there by hand.
    2. A credential explicitly bound to the portal (``permit_type`` column).
    3. The legacy seeded ``<permit_type>_permit_portal`` row.
    4. A free-text ``portal_name`` that unambiguously names the portal.

    Blank seeded shells (no username/password) are never returned; ``None``
    means the carrier has no usable login for this portal.
    """
    permit_type = PermitType(permit_type)

    stmt = select(ClientCredential).where(ClientCredential.client_id == client_id)
    result = await db.execute(stmt)
    credentials = [c for c in result.scalars().all() if _is_usable(c)]
    if not credentials:
        return None

    by_id = {c.id: c for c in credentials}

    config_stmt = select(CarrierPermitConfig).where(
        CarrierPermitConfig.client_id == client_id,
        CarrierPermitConfig.permit_type == permit_type,
    )
    config_result = await db.execute(config_stmt)
    config = config_result.scalars().first()

    tiers: list[tuple[str, list[ClientCredential]]] = [
        (
            "permit_config",
            [by_id[config.credential_id]]
            if config and config.credential_id in by_id
            else [],
        ),
        ("permit_type", [c for c in credentials if c.permit_type == permit_type]),
        (
            "legacy_portal_name",
            [
                c
                for c in credentials
                if c.portal_name == f"{permit_type.value}_permit_portal"
            ],
        ),
        (
            "portal_name_keyword",
            [c for c in credentials if _name_matches(c.portal_name, permit_type)],
        ),
    ]

    for source, matches in tiers:
        if not matches:
            continue
        chosen = sorted(matches, key=lambda c: (_status_rank(c), -(c.id or 0)))[0]
        logger.info(
            "permit_credential_resolved",
            client_id=client_id,
            permit_type=permit_type.value,
            credential_id=chosen.id,
            portal_name=chosen.portal_name,
            source=source,
        )
        return chosen

    return None


async def link_credential_to_permit_config(
    db: AsyncSession, credential: ClientCredential
) -> CarrierPermitConfig | None:
    """Attach a portal-bound credential to that portal's config, if it has none.

    Carriers routinely add the login first and never come back to the permits
    settings to select it, leaving the portal configured but unusable. Only an
    *unlinked* config is touched — an explicit choice already made there wins.
    """
    if credential.permit_type is None or credential.id is None:
        return None

    stmt = select(CarrierPermitConfig).where(
        CarrierPermitConfig.client_id == credential.client_id,
        CarrierPermitConfig.permit_type == credential.permit_type,
        CarrierPermitConfig.credential_id.is_(None),  # type: ignore[union-attr]
    )
    result = await db.execute(stmt)
    config = result.scalars().first()
    if config is None:
        return None

    config.credential_id = credential.id
    config.credential_verified = False
    await config.save(db)
    logger.info(
        "permit_config_credential_auto_linked",
        client_id=credential.client_id,
        permit_type=credential.permit_type.value,
        config_id=config.id,
        credential_id=credential.id,
    )
    return config


async def ensure_permit_portal_credentials(
    db: AsyncSession, client_id: int
) -> list[ClientCredential]:
    """Create default credential records for each permit portal.

    Idempotent — skips portals that already have a credential record.
    Created credentials have status=missing and is_system=True.
    """
    created = []
    for defn in PERMIT_PORTAL_DEFINITIONS:
        stmt = select(ClientCredential).where(
            ClientCredential.client_id == client_id,
            ClientCredential.portal_name == defn["portal_name"],
        )
        result = await db.execute(stmt)
        existing = result.scalars().first()
        if existing:
            # Rows seeded before the explicit portal binding existed.
            if existing.permit_type is None:
                existing.permit_type = defn["permit_type"]
                await existing.save(db)
            continue

        credential = ClientCredential(
            client_id=client_id,
            permit_type=defn["permit_type"],
            portal_name=defn["portal_name"],
            portal_url=defn["portal_url"],
            username="",
            password="",
            status=CredentialStatus.missing,
            is_system=True,
            notes=defn["notes"],
        )
        await credential.save(db)
        created.append(credential)
        logger.info(
            "permit_portal_credential_created",
            client_id=client_id,
            portal_name=defn["portal_name"],
        )

    return created
