from sqlmodel import SQLModel
from pydantic import FileUrl

class DownloadUrlResponse(SQLModel):
    """Generic response model for download URLs."""

    url: FileUrl
