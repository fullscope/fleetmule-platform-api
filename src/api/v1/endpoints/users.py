from typing import An, Any

from fastapi import APIRouter

from src.api.deps import ActiveUser, AsyncSessionDep, CurrentUser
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

    for field, value in update_data.items():
        setattr(current_user, field, value)

    await current_user.save(db)
    return current_user
