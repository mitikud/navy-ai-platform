from pydantic import BaseModel, Field


class DataProfile(BaseModel):

    dataset_name: str

    row_count: int = Field(ge=0)

    column_count: int = Field(ge=0)

    columns: list[str]

    data_types: dict[str, str]

    missing_values: dict[str, int]

    duplicate_rows: int = Field(ge=0)

    unique_values: dict[str, int]

    memory_bytes: int = Field(ge=0)