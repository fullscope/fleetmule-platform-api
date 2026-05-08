"""Service for seeding default permit portal credentials for carriers."""

import structlog
from fleetmule_core.models.credential import ClientCredential, CredentialStatus
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

logger = structlog.get_logger()

# Portal definitions matching the naming convention in permit_automation.py:
# portal_name = f"{permit_type}_permit_portal"
PERMIT_PORTAL_DEFINITIONS = [
    {
        "portal_name": "oregon_permit_portal",
        "portal_url": "https://www.oregontruckingonline.com",
        "notes": "Oregon CMV permit (free, annual renewal)",
    },
    {
        "portal_name": "new_york_permit_portal",
        "portal_url": "https://www.tax.ny.gov/online/hut/",
        "notes": "NY Highway Use Tax permit ($1.50/truck, biennial)",
    },
    {
        "portal_name": "kentucky_permit_portal",
        "portal_url": "https://drive.ky.gov/motor-carriers/",
        "notes": "Kentucky KYU Weight Distance permit (free, annual)",
    },
    {
        "portal_name": "new_mexico_permit_portal",
        "portal_url": "https://www.tax.newmexico.gov/online-services/",
        "notes": "New Mexico CMV permit ($10/year, annual)",
    },
    {
        "portal_name": "california_ctc_permit_portal",
        "portal_url": "https://www.dmv.ca.gov/portal/commercial-vehicles/",
        "notes": "California Carrier Transport Certificate (variable cost)",
    },
    {
        "portal_name": "lease_agreement_permit_portal",
        "portal_url": None,
        "notes": "Lease agreement filing (free, annual)",
    },
]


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
            continue

        credential = ClientCredential(
            client_id=client_id,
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
