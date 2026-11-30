"""HTTP API for Aegis."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from aegis import __version__
from aegis.api.schemas import (
    DatasetResponse,
    DecisionRequest,
    DocumentInfo,
    EvaluationResults,
    HealthResponse,
    RunCreateRequest,
    RunDetail,
    RunSummary,
    SeriesResponse,
)
from aegis.config import get_settings
from aegis.rag.retriever import get_rag_knowledge_base
from aegis.services.datasets import (
    Dataset,
    DatasetError,
    load_csv_bytes,
    load_sample_dataset,
    unit_overview,
    unit_series,
    varying_columns,
)
from aegis.services.runs import (
    RUN_ID_PATTERN,
    RunNotFoundError,
    RunStateError,
    get_run_manager,
)

router = APIRouter(prefix="/api")

SSE_KEEPALIVE_S = 15.0


def _check_run_id(run_id: str) -> None:
    if not RUN_ID_PATTERN.match(run_id):
        raise HTTPException(status_code=404, detail="Run not found.")


def _llm_problem() -> Optional[str]:
    """None when an LLM provider can be built from the current settings; else why not."""
    from aegis.llm import get_llm_provider
    from aegis.llm.errors import LLMNotConfiguredError

    try:
        get_llm_provider(get_settings())
        return None
    except LLMNotConfiguredError as exc:
        return str(exc)


def _document_list() -> List[Dict[str, Any]]:
    try:
        return get_rag_knowledge_base().vector_store.list_documents()
    except Exception:
        return []


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    problem = _llm_problem()
    docs = _document_list()
    sample = load_sample_dataset()
    return HealthResponse(
        status="ok",
        version=__version__,
        llm_ready=problem is None,
        llm_problem=problem,
        provider=settings.provider,
        model=settings.model,
        documents=len(docs),
        chunks=sum(int(d.get("chunk_count", 0)) for d in docs),
        sample_dataset=sample.name if sample else None,
    )


@router.get("/dataset", response_model=DatasetResponse)
def sample_dataset() -> DatasetResponse:
    """The bundled dataset that runs use when no CSV is uploaded."""
    sample = load_sample_dataset()
    if sample is None:
        raise HTTPException(status_code=404, detail="No sample dataset is installed.")
    preview = json.loads(sample.frame.head(5).to_json(orient="records"))
    return DatasetResponse(
        **sample.info(), preview=preview, units=unit_overview(sample), varying_columns=varying_columns(sample)
    )


@router.get("/dataset/series", response_model=SeriesResponse)
def sample_dataset_series(column: str = "sensor_11", points: int = 40) -> SeriesResponse:
    """Each engine's smoothed history of one column, for charts. Computed from the data, not by a model."""
    sample = load_sample_dataset()
    if sample is None:
        raise HTTPException(status_code=404, detail="No sample dataset is installed.")
    try:
        series = unit_series(sample, column, points=max(5, min(points, 200)))
    except DatasetError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    if series is None:
        raise HTTPException(status_code=422, detail="This dataset has no unit_number and time_cycles columns.")
    return SeriesResponse(**series)


@router.get("/evaluation", response_model=EvaluationResults)
def evaluation() -> EvaluationResults:
    """The latest evaluation summary (scripts/evaluate.py), or 404 when none has run."""
    path = get_settings().eval_results
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Not measured yet. Run scripts/evaluate.py to measure.")
    return EvaluationResults.model_validate_json(path.read_text(encoding="utf-8"))


@router.get("/documents", response_model=List[DocumentInfo])
def documents() -> List[DocumentInfo]:
    return [DocumentInfo(**d) for d in _document_list()]


async def _parse_run_request(request: Request) -> tuple[RunCreateRequest, Optional[Dataset]]:
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        try:
            payload = RunCreateRequest(
                query=str(form.get("query") or ""),
                require_approval=str(form.get("require_approval", "false")).lower() in ("1", "true", "on", "yes"),
                verify_claims=str(form.get("verify_claims", "true")).lower() in ("1", "true", "on", "yes"),
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors(include_url=False, include_context=False))
        upload = form.get("file")
        dataset: Optional[Dataset] = None
        if upload is not None and hasattr(upload, "read"):
            raw = await upload.read()
            try:
                dataset = load_csv_bytes(raw, getattr(upload, "filename", None) or "upload.csv")
            except DatasetError as exc:
                raise HTTPException(status_code=422, detail=str(exc))
        return payload, dataset

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Send JSON, or multipart/form-data with a CSV file.")
    try:
        payload = RunCreateRequest.model_validate(body)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors(include_url=False, include_context=False))
    return payload, None


@router.post("/runs", response_model=RunSummary, status_code=status.HTTP_202_ACCEPTED)
async def create_run(request: Request) -> RunSummary:
    """Starts an analysis. Uses the uploaded CSV if there is one, else the sample dataset."""
    problem = _llm_problem()
    if problem is not None:
        raise HTTPException(status_code=503, detail=f"The language model is not set up: {problem}")

    payload, dataset = await _parse_run_request(request)
    query = payload.query.strip()
    if len(query) < 3:
        raise HTTPException(status_code=422, detail="Ask a question of at least 3 characters.")
    if dataset is None:
        dataset = load_sample_dataset()

    run = get_run_manager().submit(
        query=query,
        dataset=dataset,
        require_approval=payload.require_approval,
        verify_claims=payload.verify_claims,
    )
    return RunSummary(**run.summary())


@router.get("/runs", response_model=List[RunSummary])
def list_runs(limit: int = 50) -> List[RunSummary]:
    limit = max(1, min(limit, 200))
    return [RunSummary(**s) for s in get_run_manager().list(limit=limit)]


@router.get("/runs/{run_id}", response_model=RunDetail)
def get_run(run_id: str) -> RunDetail:
    _check_run_id(run_id)
    try:
        return RunDetail(**get_run_manager().get(run_id).detail())
    except RunNotFoundError:
        raise HTTPException(status_code=404, detail="Run not found.")


@router.post("/runs/{run_id}/decision", response_model=RunSummary, status_code=status.HTTP_202_ACCEPTED)
def decide(run_id: str, body: DecisionRequest) -> RunSummary:
    _check_run_id(run_id)
    feedback = (body.feedback or "").strip() or None
    try:
        run = get_run_manager().decide(run_id, body.action, feedback)
    except RunNotFoundError:
        raise HTTPException(status_code=404, detail="Run not found.")
    except RunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return RunSummary(**run.summary())


@router.post("/runs/{run_id}/cancel", response_model=RunSummary, status_code=status.HTTP_202_ACCEPTED)
def cancel(run_id: str) -> RunSummary:
    _check_run_id(run_id)
    try:
        run = get_run_manager().cancel(run_id)
    except RunNotFoundError:
        raise HTTPException(status_code=404, detail="Run not found.")
    except RunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return RunSummary(**run.summary())


def _sse(message: Dict[str, Any]) -> str:
    return f"event: {message['type']}\ndata: {json.dumps(message['data'], ensure_ascii=False)}\n\n"


@router.get("/runs/{run_id}/events")
async def run_events(run_id: str, request: Request) -> StreamingResponse:
    """Server-sent events: the run's history first, then live updates until it ends.

    Event types: `trace` (a TraceEvent), `status` ({status, error, totals}) and `end`.
    """
    _check_run_id(run_id)
    manager = get_run_manager()
    try:
        history, sub = manager.subscribe(run_id, asyncio.get_running_loop())
    except RunNotFoundError:
        raise HTTPException(status_code=404, detail="Run not found.")

    async def stream() -> AsyncIterator[str]:
        try:
            for message in history:
                yield _sse(message)
            if sub is None:
                return
            while True:
                if await request.is_disconnected():
                    return
                try:
                    message = await asyncio.wait_for(sub.queue.get(), timeout=SSE_KEEPALIVE_S)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                yield _sse(message)
                if message["type"] == "end":
                    return
        finally:
            if sub is not None:
                manager.unsubscribe(run_id, sub)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
