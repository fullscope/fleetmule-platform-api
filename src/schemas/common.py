from pydantic import AnyUrl
from sqlmodel import SQLModel


class DownloadUrlResponse(SQLModel):
    """Generic response model for download URLs."""

    url: AnyUrl
