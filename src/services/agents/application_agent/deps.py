"""Application dependencies for the agent."""

from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models.driver_application import DriverApplication


@dataclass
class ApplicationDeps:
    driver_application: DriverApplication
    db: AsyncSession
