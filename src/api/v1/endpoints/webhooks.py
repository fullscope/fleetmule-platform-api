from typing import Any

from fastapi import APIRouter, Request, status

from src.api.deps import AsyncSessionDep

router = APIRouter()


@router.post("/checkr")
async def checkr_webhook(
    request: Request,
    db: AsyncSessionDep,
) -> Any:
    """Handle Checkr webhooks."""
    payload = await request.json()

    # Verify signature (TODO)

    # Process event
    event_type = payload.get("type")
    print(f"Received Checkr event: {event_type}")

    # TODO: Update candidate/driver status based on background check result

    return {"status": "received"}


@router.post("/resend")
async def resend_webhook(
    request: Request,
    db: AsyncSessionDep,
) -> Any:
    """Handle Resend email webhooks."""
    payload = await request.json()
    # Process event
    event_type = payload.get("type")
    print(f"Received Resend event: {event_type}")

    return {"status": "received"}
