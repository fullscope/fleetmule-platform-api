from typing import Any

import structlog
from fastapi import APIRouter, Depends, status
from fleetmule_core.models.payment_card import ClientPaymentCard
from sqlmodel import select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    PaymentCardDep,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.permit import (
    ClientPaymentCardCreate,
    ClientPaymentCardRead,
    ClientPaymentCardUpdate,
)

router = APIRouter()
logger = structlog.get_logger()


@router.get(
    "/",
    response_model=FleetPage[ClientPaymentCardRead],
    dependencies=[Depends(require_carrier_permission("permits.credentials"))],
    operation_id="list_payment_cards",
)
async def list_payment_cards(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
) -> Any:
    """List active payment cards for this carrier."""
    stmt = (
        select(ClientPaymentCard)
        .where(ClientPaymentCard.client_id == client.id)
        .where(ClientPaymentCard.is_active == True)  # noqa: E712
    )

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": ClientPaymentCard.created_at,
            "card_label": ClientPaymentCard.card_label,
        },
        default_column=ClientPaymentCard.created_at,
    )

    return await paginate(db, stmt)


@router.post(
    "/",
    response_model=ClientPaymentCardRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("permits.credentials"))],
    operation_id="create_payment_card",
)
async def create_payment_card(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    card_in: ClientPaymentCardCreate,
) -> Any:
    """Create a new payment card for this carrier."""
    from fleetmule_core.db.encryption import get_encryption_service

    data = card_in.model_dump()
    data["client_id"] = client.id
    data["card_last_four"] = card_in.card_number[-4:] if card_in.card_number else ""

    # Remove plaintext values before constructing — encrypt explicitly below
    plaintext_number = data.pop("card_number")
    plaintext_expiry = data.pop("card_expiry")
    plaintext_cvv = data.pop("card_cvv")

    enc = get_encryption_service()
    card = ClientPaymentCard(**data)
    card.card_number = enc.encrypt(plaintext_number)
    card.card_expiry = enc.encrypt(plaintext_expiry)
    card.card_cvv = enc.encrypt(plaintext_cvv)
    await card.save(db)
    logger.info(
        "payment_card_created",
        card_id=card.id,
        client_id=client.id,
        user_id=current_user.id,
    )
    return card


@router.patch(
    "/{card_id}",
    response_model=ClientPaymentCardRead,
    dependencies=[Depends(require_carrier_permission("permits.credentials"))],
    operation_id="update_payment_card",
)
async def update_payment_card(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    card_in: ClientPaymentCardUpdate,
    card: PaymentCardDep,
) -> Any:
    """Partially update a payment card."""
    update_data = card_in.model_dump(exclude_unset=True)

    for field, value in update_data.items():
        setattr(card, field, value)

    await card.save(db)
    logger.info(
        "payment_card_updated",
        card_id=card.id,
        client_id=card.client_id,
        user_id=current_user.id,
    )
    return card


@router.delete(
    "/{card_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("permits.credentials"))],
    operation_id="delete_payment_card",
)
async def delete_payment_card(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    card: PaymentCardDep,
) -> None:
    """Soft-delete a payment card by setting is_active=False."""
    card.is_active = False
    await card.save(db)
    logger.info(
        "payment_card_deleted",
        card_id=card.id,
        client_id=card.client_id,
        user_id=current_user.id,
    )
