# tests/unit/test_models.py
import pytest
from sqlalchemy.ext.asyncio import (
    AsyncSession,
)

from src.db.models import User


@pytest.mark.asyncio
async def test_user_creation(db: AsyncSession, sample_user):
    user = User(**sample_user)
    await user.save(db)

    assert user.id is not None
    assert user.email == sample_user["email"]
