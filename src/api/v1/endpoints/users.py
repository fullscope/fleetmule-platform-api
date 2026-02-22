from typing import Any

from fastapi import APIRouter, HTTPException, status

from src.api.deps import ActiveUser, AsyncSessionDep, CurrentUser
from src.core.security import get_password_hash, verify_password
from src.schemas.user import UserPublic, UserUpdate

router = APIRouter()


@router.get("/me", response_model=UserPublic)
async def read_user_me(current_user: CurrentUser) -> Any:
    """
    Get current logged-in user.
    """
    return current_user


@router.patch("/me", response_model=UserPublic)
async def update_user_me(
    *, db: AsyncSessionDep, user_in: UserUpdate, current_user: CurrentUser
) -> Any:
    """
    Update own user profile.
    """
    update_data = user_in.model_dump(exclude_unset=True)

    if "password" in update_data:
        if not update_data.get("current_password"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Current password is required to set a new password",
            )
        if not verify_password(
            update_data["current_password"], current_user.hashed_password
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Incorrect current password",
            )
        current_user.hashed_password = get_password_hash(update_data["password"])

    for field, value in update_data.items():
        if field not in ["password", "current_password"]:
            setattr(current_user, field, value)

    await current_user.save(db)
    return current_user
