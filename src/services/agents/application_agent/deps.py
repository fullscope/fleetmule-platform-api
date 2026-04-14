"""Application dependencies for the agent."""

from dataclasses import dataclass

from fleetmule_core.models.driver_application import DriverApplication
from sqlalchemy.ext.asyncio import AsyncSession


@dataclass
class ApplicationDeps:
    driver_application: DriverApplication
    db: AsyncSession
