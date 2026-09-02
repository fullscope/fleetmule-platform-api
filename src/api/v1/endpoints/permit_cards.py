"""Owner-level permit payment-card pool + per-carrier assignment.

Mounted globally at ``/api/v1/users/me/permit-cards`` (owner-account-scoped,
gated by :func:`require_billing_manager` — the owner, or a member holding both
the Admin and Billing Manager roles, acting on the owner's account). The account
keeps a pool of raw cards (encrypted) used to pay state permit portals, and
assigns which card each carrier uses. Separate from Stripe balance top-ups.

Managing the pool is the pay tier; a carrier's *assigned* card stays visible to
any member with ``permits.view`` (via ``/carriers/{id}/permits/assigned-card``)
and is used during permit runs regardless of who triggers them.
"""

from __future__ import annotations

from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.user import User
from fleetmule_core.models.user_payment_card import UserPaymentCard
from fleetmule_core.services.billing import balance_service, card_service
from sqlmodel import select

from src.api.deps import AsyncSessionDep
from src.deps.rbac import require_billing_manager
from src.schemas.permit import (
    PermitCardAssignmentRead,
    PermitCardAssignmentUpdate,
    PermitCardCreate,
    PermitCardRead,
    PermitCardUpdate,
)

logger = structlog.get_logger()

router = APIRouter()

BillingManagerDep = Annotated[User, Depends(require_billing_manager)]


def _card_read(card: UserPaymentCard) -> PermitCardRead:
    return PermitCardRead(
        id=card.id,
        card_label=card.card_label,
        card_holder_name=card.card_holder_name,
        card_last_four=card.card_last_four,
        billing_address=card.billing_address,
        billing_city=card.billing_city,
        billing_state=card.billing_state,
        billing_zip=card.billing_zip,
        billing_email=card.billing_email,
        billing_phone=card.billing_phone,
        is_active=card.is_active,
        created_at=card.created_at,
    )


# ---------------------------------------------------------------------------
# Card pool CRUD
# ---------------------------------------------------------------------------
@router.get("", response_model=list[PermitCardRead])
async def list_permit_cards(
    owner: BillingManagerDep, db: AsyncSessionDep
) -> list[PermitCardRead]:
    """List the owner's permit-card pool."""
    cards = await card_service.list_permit_cards(db, owner.id)
    return [_card_read(c) for c in cards]


@router.post("", response_model=PermitCardRead, status_code=status.HTTP_201_CREATED)
async def create_permit_card(
    card_in: PermitCardCreate, owner: BillingManagerDep, db: AsyncSessionDep
) -> PermitCardRead:
    """Add a raw card to the owner's permit-card pool (encrypted at rest)."""
    card = await card_service.create_card(
        db,
        owner,
        card_label=card_in.card_label,
        card_holder_name=card_in.card_holder_name,
        card_number=card_in.card_number,
        card_expiry=card_in.card_expiry,
        card_cvv=card_in.card_cvv,
        billing_address=card_in.billing_address,
        billing_city=card_in.billing_city,
        billing_state=card_in.billing_state,
        billing_zip=card_in.billing_zip,
        billing_email=card_in.billing_email,
        billing_phone=card_in.billing_phone,
    )
    return _card_read(card)


@router.patch("/{card_id}", response_model=PermitCardRead)
async def update_permit_card(
    card_id: int,
    card_in: PermitCardUpdate,
    owner: BillingManagerDep,
    db: AsyncSessionDep,
) -> PermitCardRead:
    """Update a permit card's label / holder / billing (not the PAN)."""
    card = await card_service.get_card(db, owner.id, card_id)
    if card is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Card not found"
        )
    for field, value in card_in.model_dump(exclude_unset=True).items():
        setattr(card, field, value)
    await card.save(db)
    return _card_read(card)


@router.delete("/{card_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_permit_card(
    card_id: int, owner: BillingManagerDep, db: AsyncSessionDep
) -> None:
    """Soft-delete a permit card. Carrier assignments to it SET-NULL."""
    card = await card_service.get_card(db, owner.id, card_id)
    if card is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Card not found"
        )
    await card_service.delete_card(db, card)


# ---------------------------------------------------------------------------
# Per-carrier assignment
# ---------------------------------------------------------------------------
async def _owned_carriers(db: AsyncSessionDep, owner: User) -> list[Client]:
    ids = await balance_service.list_owned_carrier_ids(db, owner.id)
    if not ids:
        return []
    result = await db.exec(select(Client).where(Client.id.in_(ids)))
    return list(result.all())


@router.get("/assignments", response_model=list[PermitCardAssignmentRead])
async def list_assignments(
    owner: BillingManagerDep, db: AsyncSessionDep
) -> list[PermitCardAssignmentRead]:
    """List the owner's carriers, their chosen card, and the card actually used.

    Resolved in memory against the owner's pool rather than per carrier, which
    mirrors ``card_service.assigned_permit_card_for_carrier`` exactly (every
    carrier here is owned by ``owner``) without N round-trips.
    """
    carriers = await _owned_carriers(db, owner)
    assignments = await card_service.assignments_for_carriers(
        db, [c.id for c in carriers]
    )
    # Same query + ordering the resolver uses, so `pool[0]` is the same fallback
    # card a permit run would pick.
    pool = await card_service.permit_cards_for_owner(db, owner.id)
    by_id = {c.id: c for c in pool}
    fallback = pool[0] if pool else None

    rows: list[PermitCardAssignmentRead] = []
    for c in carriers:
        chosen_id = assignments.get(c.id)
        chosen = by_id.get(chosen_id) if chosen_id is not None else None
        effective = chosen or fallback
        rows.append(
            PermitCardAssignmentRead(
                carrier_id=c.id,
                carrier_name=c.name,
                card_id=chosen_id,
                effective_card_id=effective.id if effective else None,
                effective_card_label=effective.card_label if effective else None,
                effective_card_last_four=(
                    effective.card_last_four if effective else None
                ),
                is_fallback=chosen is None and effective is not None,
                assignment_is_stale=chosen_id is not None and chosen is None,
            )
        )
    return rows


@router.put("/assignments/{carrier_id}", response_model=PermitCardAssignmentRead)
async def set_assignment(
    carrier_id: int,
    payload: PermitCardAssignmentUpdate,
    owner: BillingManagerDep,
    db: AsyncSessionDep,
) -> PermitCardAssignmentRead:
    """Assign (or clear) which permit card a carrier the owner owns uses."""
    carrier = await Client.find(db, carrier_id)
    if carrier is None or carrier.owner_id != owner.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Carrier not found"
        )
    if payload.card_id is not None:
        card = await card_service.get_card(db, owner.id, payload.card_id)
        if card is None or not card.is_active:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Card not found",
            )
    await card_service.set_carrier_card(db, carrier_id, payload.card_id)
    # Clearing means "use my default card", not "use nothing" — materialise the
    # owner's first card so the carrier is never left without one configured.
    effective = await card_service.ensure_carrier_permit_card(db, carrier_id)
    row = await card_service.get_assignment(db, carrier_id)
    return PermitCardAssignmentRead(
        carrier_id=carrier.id,
        carrier_name=carrier.name,
        card_id=row.card_id if row else None,
        effective_card_id=effective.id if effective else None,
        effective_card_label=effective.card_label if effective else None,
        effective_card_last_four=effective.card_last_four if effective else None,
        is_fallback=False,
        assignment_is_stale=False,
    )
