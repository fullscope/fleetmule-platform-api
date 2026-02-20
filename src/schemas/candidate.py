from typing import Optional

from pydantic import ConfigDict
from sqlmodel import SQLModel


from src.db.models.driver import LifecycleStage


class StageUpdate(SQLModel):
    stage: LifecycleStage
    notes: Optional[str] = None
