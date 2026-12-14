"""Request and response models for the evidence navigator API."""

from pydantic import BaseModel, ConfigDict, Field, field_validator


class QueryRequest(BaseModel):
    """A general workflow question; patient-identifying information is prohibited."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=2_000,
        description=(
            "A general hospital discharge workflow question. "
            "Do not include patient-identifying information."
        ),
    )

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        question = value.strip()
        if not question:
            raise ValueError("The question must contain non-whitespace text.")
        return question


class CitationResponse(BaseModel):
    """A traceable excerpt that supports a returned answer."""

    passage_id: str
    source_id: str
    source_title: str
    source_url: str
    page_reviewed: str
    section: str
    excerpt: str


class QueryResponse(BaseModel):
    """An answer or abstention with supporting source passages."""

    answer: str
    citations: list[CitationResponse]
    abstained: bool
    abstention_reason: str | None = None
