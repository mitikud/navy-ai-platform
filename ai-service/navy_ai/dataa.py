from datetime import datetime, timezone

from pydantic import BaseModel, Field


class Document(BaseModel):

    document_id: str

    filename: str

    content: str = Field(min_length=1)

    source: str

    content_hash: str

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        )
    )