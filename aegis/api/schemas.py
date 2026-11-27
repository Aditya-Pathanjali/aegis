"""API request and response schemas."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from aegis.models.schemas import ApprovalAction

QUERY_MIN, QUERY_MAX = 3, 2000
FEEDBACK_MAX = 2000


class RunCreateRequest(BaseModel):
    """Start a run on the bundled sample dataset (upload a CSV with multipart instead)."""

    query: str = Field(min_length=QUERY_MIN, max_length=QUERY_MAX)
    require_approval: bool = False
    verify_claims: bool = True


class DecisionRequest(BaseModel):
    action: ApprovalAction
    feedback: Optional[str] = Field(default=None, max_length=FEEDBACK_MAX)


class RunTotals(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: Optional[float] = None
    duration_s: float = 0.0


class RunSummary(BaseModel):
    id: str
    query: str
    status: str
    created_at: str
    updated_at: str
    finished_at: Optional[str] = None
    title: Optional[str] = None
    verify_claims: bool = True
    require_approval: bool = False
    dataset_name: Optional[str] = None
    claims_checked: Optional[int] = None
    claims_supported: Optional[int] = None
    error: Optional[str] = None
    totals: RunTotals = Field(default_factory=RunTotals)


class RunDetail(RunSummary):
    dataset: Optional[Dict[str, Any]] = None
    retry_count: int = 0
    max_reanalyses: int = 0
    plan: Optional[Dict[str, Any]] = None
    subtask_results: List[Dict[str, Any]] = Field(default_factory=list)
    findings: List[Dict[str, Any]] = Field(default_factory=list)
    verification: Optional[Dict[str, Any]] = None
    report: Optional[Dict[str, Any]] = None
    approval: Optional[Dict[str, Any]] = None
    evidence: Dict[str, Any] = Field(default_factory=dict)
    chunks: Dict[str, Any] = Field(default_factory=dict)
    events: List[Dict[str, Any]] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    version: str
    llm_ready: bool
    llm_problem: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    documents: int
    chunks: int
    sample_dataset: Optional[str] = None


class DocumentInfo(BaseModel):
    doc_id: str
    title: str
    source: str = ""
    chunk_count: int = 0


class DatasetResponse(BaseModel):
    name: str
    is_sample: bool
    row_count: int
    columns: List[str]
    description: str = ""
    preview: List[Dict[str, Any]] = Field(default_factory=list)
    units: Optional[List[Dict[str, Any]]] = None
