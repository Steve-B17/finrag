from typing import Literal
from pydantic import BaseModel, Field


class Citation(BaseModel):
    company: str
    page: int
    quote: str
    chunk_type: str


class Latency(BaseModel):
    retrieval: float = 0.0
    rerank: float = 0.0
    llm: float = 0.0


class FinRAGResponse(BaseModel):
    answer: str
    citations: list[Citation]
    confidence: Literal["high", "medium", "low"]
    unverified_numbers: list[str]
    latency_ms: Latency
    filters_applied: dict = Field(default_factory=dict)


class QueryRequest(BaseModel):
    query: str = Field(min_length=3)
    companies: list[str] | None = None  # UI filter toggles override the router
    fiscal_years: list[int] | None = None


# What the LLM returns; chunk index -> metadata is mapped server-side (no hallucinated pages)
class LLMCitation(BaseModel):
    chunk: int
    quote: str


class LLMOutput(BaseModel):
    answer: str
    citations: list[LLMCitation]
    confidence: Literal["high", "medium", "low"]
