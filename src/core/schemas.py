from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)


class PageHit(BaseModel):
    doc_id: str
    tenant_id: str
    page_num: int
    maxsim_score: float
    evidence_bbox: BoundingBox
    snippet: str


class VisualQueryRequest(BaseModel):
    tenant_id: str = Field(min_length=2, max_length=64)
    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)


class VisualRAGResponse(BaseModel):
    status: str
    answer: str
    hits: list[PageHit]
    security_warnings: list[str]
    unverified_claims: list[str]
    latency_ms: float
    index_memory_kb: float
