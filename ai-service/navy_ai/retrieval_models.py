from enum import Enum

from pydantic import BaseModel, Field, ConfigDict


class SimilarityMetric(str, Enum):

    COSINE = "cosine"

    EUCLIDEAN = "euclidean"

    MANHATTAN = "manhattan"


class VectorDocument(BaseModel):

    model_config = ConfigDict(
        allow_inf_nan=False
    )

    document_id: str = Field(min_length=1)

    title: str = Field(min_length=1)

    content: str = Field(min_length=1)

    embedding: list[float] = Field(
        min_length=1
    )

    category: str

    metadata: dict[str, str] = Field(
        default_factory=dict
    )


class SearchResult(BaseModel):

    document_id: str

    title: str

    content: str

    category: str

    metadata: dict[str, str]

    score: float

    metric: SimilarityMetric

    rank: int = Field(ge=1)