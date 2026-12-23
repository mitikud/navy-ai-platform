# 2. Pydantic
# Pydantic is a data validation and serialization library commonly used with FastAPI and AI applications.

# Install
# python -m pip install "pydantic>=2,<3"

# Create an AI request model

from httpx2 import request
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):

    member_id: str

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    temperature: float = Field(
        default=0.2,
        ge=0,
        le=1
    )


# Create a valid request:
request = ChatRequest(
    member_id="MEM-001",
    question="How do I apply for a loan?"
)

print(request.model_dump())

# Invalid request
from pydantic import ValidationError

try:

    request = ChatRequest(
        member_id="MEM-001",
        question="",
        temperature=5
    )

except ValidationError as error:
    print(error)


# 3. AI structured output
# We can define the structure expected from an AI model.

from pydantic import BaseModel, Field


class Source(BaseModel):

    document_id: str
    title: str


class AIResponse(BaseModel):

    answer: str

    sources: list[Source]

    relevance_score: float = Field(
        ge=0,
        le=1
    )

    human_review_required: bool