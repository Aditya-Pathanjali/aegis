"""API request and response schemas."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from aegis.models.llm_outputs import EvidenceRef
from aegis.models.schemas import (
    ApprovalAction,
    ExecutionPlan,
    FinalReport,
    HumanApprovalRequest,
    TraceEvent,
    VerificationResult,
)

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


class DatasetInfo(BaseModel):
    name: str
    is_sample: bool = False
    row_count: int = 0
    columns: List[str] = Field(default_factory=list)
    description: str = ""


class SubtaskResult(BaseModel):
    subtask_id: str
    agent_role: str
    summary: str = ""
    limitations: List[str] = Field(default_factory=list)
    tool_call_ids: List[str] = Field(default_factory=list)


class FindingView(BaseModel):
    statement: str
    evidence: List[EvidenceRef] = Field(default_factory=list)
    subtask_id: str
    agent_role: str


class EvidenceItem(BaseModel):
    """One tool call an agent made: what it asked for and exactly what came back."""

    call_id: str
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    output: Any = None
    success: bool = True
    error: Optional[str] = None
    duration_ms: float = 0.0
    subtask_id: str = ""
    agent_role: str = ""


class ChunkItem(BaseModel):
    """A passage from a reference document that document search returned."""

    chunk_id: str
    title: str = ""
    source: str = ""
    content: str = ""
    relevance_score: Optional[float] = None
    call_id: str = ""


class RunDetail(RunSummary):
    dataset: Optional[DatasetInfo] = None
    retry_count: int = 0
    max_reanalyses: int = 0
    plan: Optional[ExecutionPlan] = None
    subtask_results: List[SubtaskResult] = Field(default_factory=list)
    findings: List[FindingView] = Field(default_factory=list)
    verification: Optional[VerificationResult] = None
    report: Optional[FinalReport] = None
    approval: Optional[HumanApprovalRequest] = None
    evidence: Dict[str, EvidenceItem] = Field(default_factory=dict)
    chunks: Dict[str, ChunkItem] = Field(default_factory=dict)
    events: List[TraceEvent] = Field(default_factory=list)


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
    varying_columns: List[str] = Field(default_factory=list)


class UnitSeries(BaseModel):
    unit_number: int
    last_cycle: int
    latest: float
    trend: float
    points: List[List[float]]


class EvalModeSummary(BaseModel):
    runs: int = 0
    answered: int = 0
    failed: int = 0
    answer_statements: int = 0
    answer_statements_supported: int = 0
    answer_support_rate: Optional[float] = None
    numbers_stated: int = 0
    numbers_unsupported: int = 0
    unsupported_number_rate: Optional[float] = None
    ranking_questions: int = 0
    ranking_top1_correct: int = 0
    ranking_mean_hit_rate: Optional[float] = None
    fact_questions: int = 0
    facts_correct: int = 0
    document_questions: int = 0
    documents_correct: int = 0
    claims_made: int = 0
    claims_kept: Optional[int] = None
    mean_duration_s: Optional[float] = None
    total_tokens: int = 0
    total_llm_calls: int = 0
    total_cost_usd: Optional[float] = None


class EvalQuestion(BaseModel):
    id: str
    type: str
    question: str
    k: int = 3


class EvalRow(BaseModel):
    question_id: str
    mode: str
    run_id: Optional[str] = None
    status: Optional[str] = None
    error: Optional[str] = None
    answer: List[str] = Field(default_factory=list)
    support: Optional[Dict[str, Optional[int]]] = None
    numbers: Optional[Dict[str, Any]] = None
    accuracy: Optional[Dict[str, Any]] = None
    claims_made: Optional[int] = None
    claims_kept: Optional[int] = None
    duration_s: Optional[float] = None


class EvaluationResults(BaseModel):
    generated_at: str
    provider: Optional[str] = None
    model: Optional[str] = None
    method: str = ""
    questions: List[EvalQuestion] = Field(default_factory=list)
    modes: Dict[str, EvalModeSummary] = Field(default_factory=dict)
    rows: List[EvalRow] = Field(default_factory=list)


class SeriesResponse(BaseModel):
    column: str
    min: float
    max: float
    window: int
    units: List[UnitSeries]
