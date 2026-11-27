"""Runs analyses in this process and streams their progress.

One `RunManager` owns every run. A run executes the LangGraph workflow on a worker thread
(a small thread pool limits how many run at once). Each trace event is stored on the run and
pushed to any connected browser. When a run pauses for approval, its orchestrator (and the
in-memory LangGraph checkpoint inside it) stays in memory until the person decides.

Runs are saved as JSON in `runs_dir` whenever their status changes, so history survives a
restart. A run that was still active when the server stopped is reloaded as failed: its
checkpoint lived in memory and cannot be resumed.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from aegis.config import Settings, get_settings
from aegis.llm.base import LLMProvider
from aegis.llm.errors import LLMNotConfiguredError
from aegis.models.schemas import (
    AgentExecutionResult,
    ApprovalAction,
    HumanApprovalRequest,
    TaskStatus,
    TraceEvent,
)
from aegis.orchestration.graph import MAX_REANALYSES, AegisOrchestrator
from aegis.services.datasets import Dataset
from aegis.tools.context import TaskContext

logger = logging.getLogger(__name__)

TERMINAL_STATUSES = frozenset(
    {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.REJECTED, TaskStatus.CANCELLED}
)
RUN_ID_PATTERN = re.compile(r"^run-[0-9a-f]{12}$")


class RunNotFoundError(KeyError):
    """No run with this ID exists."""


class RunStateError(RuntimeError):
    """The run is not in a state that allows this action."""


class RunCancelled(Exception):
    """Raised inside a run's thread to stop it after a cancel request."""


class RunTimedOut(Exception):
    """Raised inside a run's thread when it exceeds its time limit."""


class _GuardedLLM:
    """Wraps the run's LLM so a cancel or timeout stops the very next LLM call.

    A Python thread cannot be killed, so the check happens before every call instead.
    """

    def __init__(self, inner: LLMProvider, cancel_event: threading.Event, deadline: float, timeout_s: int):
        self._inner = inner
        self._cancel = cancel_event
        self._deadline = deadline
        self._timeout_s = timeout_s

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def check(self) -> None:
        if self._cancel.is_set():
            raise RunCancelled()
        if time.monotonic() > self._deadline:
            raise RunTimedOut(f"The run took longer than its {self._timeout_s}-second limit.")

    def chat(self, *args: Any, **kwargs: Any) -> Any:
        self.check()
        return self._inner.chat(*args, **kwargs)

    def structured(self, *args: Any, **kwargs: Any) -> Any:
        self.check()
        return self._inner.structured(*args, **kwargs)


def _now() -> datetime:
    return datetime.now(UTC)


def _jsonable(value: Any) -> Any:
    """Pydantic models and plain values to JSON-safe data."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", by_alias=False)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


class _Subscriber:
    def __init__(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop
        self.queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()

    def push(self, message: Dict[str, Any]) -> bool:
        try:
            self.loop.call_soon_threadsafe(self.queue.put_nowait, message)
            return True
        except RuntimeError:  # the event loop has closed
            return False


class Run:
    """One analysis run. All mutable fields are guarded by `lock`."""

    def __init__(
        self,
        run_id: str,
        query: str,
        dataset: Optional[Dataset],
        require_approval: bool,
        verify_claims: bool,
    ):
        self.id = run_id
        self.query = query
        self.dataset_info: Optional[Dict[str, Any]] = dataset.info() if dataset else None
        self.require_approval = require_approval
        self.verify_claims = verify_claims
        self.created_at = _now()
        self.updated_at = self.created_at
        self.finished_at: Optional[datetime] = None
        self.status: TaskStatus = TaskStatus.QUEUED
        self.error: Optional[str] = None
        self.events: List[TraceEvent] = []
        self.state: Dict[str, Any] = {}
        self.active_seconds = 0.0
        self.segment_started: Optional[float] = None

        self.lock = threading.RLock()
        self.cancel_event = threading.Event()
        self.subscribers: List[_Subscriber] = []

        # Live-only objects, released when the run reaches a final status.
        self.dataset = dataset
        self.orchestrator: Optional[AegisOrchestrator] = None
        self.task_context: Optional[TaskContext] = None

    # ----- events -------------------------------------------------------------------------

    def _broadcast(self, message: Dict[str, Any]) -> None:
        self.subscribers = [s for s in self.subscribers if s.push(message)]

    def add_event(self, event: TraceEvent) -> None:
        with self.lock:
            self.events.append(event)
            self.updated_at = _now()
            self._broadcast({"type": "trace", "data": _jsonable(event)})

    def system_event(self, event_type: str, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        self.add_event(
            TraceEvent(
                event_id=uuid.uuid4().hex[:12],
                task_id=self.id,
                agent_role=None,
                event_type=event_type,
                message=message,
                details=details or {},
            )
        )

    def set_status(self, status: TaskStatus, error: Optional[str] = None, broadcast: bool = True) -> None:
        with self.lock:
            self.status = status
            if error is not None:
                self.error = error
            self.updated_at = _now()
            if status in TERMINAL_STATUSES and self.finished_at is None:
                self.finished_at = self.updated_at
            if broadcast:
                self.broadcast_status()

    def broadcast_status(self) -> None:
        with self.lock:
            self._broadcast({"type": "status", "data": self.status_payload()})
            if self.status in TERMINAL_STATUSES:
                self._broadcast({"type": "end", "data": {}})

    def status_payload(self) -> Dict[str, Any]:
        return {"status": self.status.value, "error": self.error, "totals": self.totals()}

    # ----- timing -------------------------------------------------------------------------

    def start_segment(self) -> None:
        with self.lock:
            self.segment_started = time.monotonic()

    def end_segment(self) -> None:
        with self.lock:
            if self.segment_started is not None:
                self.active_seconds += time.monotonic() - self.segment_started
                self.segment_started = None

    # ----- views --------------------------------------------------------------------------

    def totals(self) -> Dict[str, Any]:
        with self.lock:
            llm_events = [e for e in self.events if e.call_count > 0]
            costs = [e.cost_usd for e in llm_events]
            running = time.monotonic() - self.segment_started if self.segment_started is not None else 0.0
            return {
                "llm_calls": sum(e.call_count for e in llm_events),
                "input_tokens": sum(e.input_tokens for e in llm_events),
                "output_tokens": sum(e.output_tokens for e in llm_events),
                "total_tokens": sum(e.token_usage for e in llm_events),
                # None means at least one call had no price in pricing.yaml: never guess a cost.
                "cost_usd": round(sum(c for c in costs if c is not None), 6)
                if costs and all(c is not None for c in costs)
                else (0.0 if not costs else None),
                "duration_s": round(self.active_seconds + running, 2),
            }

    def summary(self) -> Dict[str, Any]:
        with self.lock:
            report = self.state.get("final_report")
            v_res = self.state.get("verification_result")
            return {
                "id": self.id,
                "query": self.query,
                "status": self.status.value,
                "created_at": self.created_at.isoformat(),
                "updated_at": self.updated_at.isoformat(),
                "finished_at": self.finished_at.isoformat() if self.finished_at else None,
                "title": getattr(report, "title", None),
                "verify_claims": self.verify_claims,
                "require_approval": self.require_approval,
                "dataset_name": (self.dataset_info or {}).get("name"),
                "claims_checked": len(v_res.claims) if v_res is not None else None,
                "claims_supported": v_res.metrics.supported if v_res is not None else None,
                "error": self.error,
                "totals": self.totals(),
            }

    def detail(self) -> Dict[str, Any]:
        with self.lock:
            state = self.state
            data = self.summary()
            results = state.get("specialist_results") or {}
            values: List[AgentExecutionResult] = list(results.values()) if isinstance(results, dict) else list(results)
            plan = state.get("plan")
            approval: Optional[HumanApprovalRequest] = state.get("human_approval")

            evidence: Dict[str, Any] = {}
            chunks: Dict[str, Any] = {}
            findings: List[Dict[str, Any]] = []
            for res in values:
                for tc in res.tool_calls:
                    if not tc.call_id:
                        continue
                    evidence[tc.call_id] = {
                        "call_id": tc.call_id,
                        "tool_name": tc.tool_name,
                        "arguments": _jsonable(tc.arguments),
                        "output": _jsonable(tc.output),
                        "success": tc.success,
                        "error": tc.error,
                        "duration_ms": tc.execution_time_ms,
                        "subtask_id": res.subtask_id,
                        "agent_role": res.agent_role.value,
                    }
                    if isinstance(tc.output, dict):
                        for item in tc.output.get("evidence") or []:
                            if isinstance(item, dict) and item.get("chunk_id"):
                                chunks[str(item["chunk_id"])] = {**_jsonable(item), "call_id": tc.call_id}
                for f in res.findings:
                    findings.append(
                        {
                            "statement": f.statement,
                            "evidence": [_jsonable(ref) for ref in f.evidence],
                            "subtask_id": res.subtask_id,
                            "agent_role": res.agent_role.value,
                        }
                    )

            data.update(
                {
                    "dataset": self.dataset_info,
                    "retry_count": state.get("retry_count", 0),
                    "max_reanalyses": MAX_REANALYSES,
                    "plan": _jsonable(plan) if plan is not None else None,
                    "subtask_results": [
                        {
                            "subtask_id": r.subtask_id,
                            "agent_role": r.agent_role.value,
                            "summary": r.output_summary,
                            "limitations": list(r.limitations),
                            "tool_call_ids": [tc.call_id for tc in r.tool_calls if tc.call_id],
                        }
                        for r in values
                    ],
                    "findings": findings,
                    "verification": _jsonable(state.get("verification_result")),
                    "report": _jsonable(state.get("final_report")),
                    "approval": _jsonable(approval) if approval is not None else None,
                    "evidence": evidence,
                    "chunks": chunks,
                    "events": [_jsonable(e) for e in self.events],
                }
            )
            # The report repeats the whole trace; the run already carries it once in `events`.
            if isinstance(data.get("report"), dict):
                data["report"].pop("agent_execution_trace", None)
            return data

    def release(self) -> None:
        """Frees the live-only objects once the run can no longer resume."""
        with self.lock:
            if self.task_context is not None:
                self.task_context.cleanup()
            self.task_context = None
            self.orchestrator = None
            self.dataset = None


class StoredRun:
    """A finished run loaded from disk. Read-only."""

    def __init__(self, data: Dict[str, Any]):
        self.data = data
        self.id = data["id"]
        self.status = TaskStatus(data["status"])

    def summary(self) -> Dict[str, Any]:
        keys = (
            "id", "query", "status", "created_at", "updated_at", "finished_at", "title",
            "verify_claims", "require_approval", "dataset_name", "claims_checked",
            "claims_supported", "error", "totals",
        )
        return {k: self.data.get(k) for k in keys}

    def detail(self) -> Dict[str, Any]:
        return dict(self.data)


LLMFactory = Callable[[], LLMProvider]


class RunManager:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        llm_factory: Optional[LLMFactory] = None,
        runs_dir: Optional[Path] = None,
    ):
        self.settings = settings or get_settings()
        self._llm_factory = llm_factory
        self.runs_dir = Path(runs_dir or self.settings.runs_dir)
        self._runs: Dict[str, Run] = {}
        self._stored: Dict[str, StoredRun] = {}
        self._lock = threading.Lock()
        # Serialises writes so a slow early save can never overwrite a later one.
        self._save_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=self.settings.max_concurrent_tasks, thread_name_prefix="aegis-run"
        )
        self._load_history()

    # ----- persistence --------------------------------------------------------------------

    def _load_history(self) -> None:
        if not self.runs_dir.is_dir():
            return
        for path in sorted(self.runs_dir.glob("run-*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not RUN_ID_PATTERN.match(str(data.get("id", ""))):
                    continue
                if TaskStatus(data["status"]) not in TERMINAL_STATUSES:
                    # Its checkpoint was in memory, so it cannot continue after a restart.
                    data["status"] = TaskStatus.FAILED.value
                    data["error"] = "The server stopped before this run finished."
                    with self._save_lock:
                        self._write(data)
                self._stored[data["id"]] = StoredRun(data)
            except Exception as exc:
                logger.warning("Skipping unreadable run file %s: %s", path.name, exc)

    def _write(self, data: Dict[str, Any]) -> None:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        target = self.runs_dir / f"{data['id']}.json"
        tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(tmp, target)
                return
            except PermissionError:
                # Windows briefly locks a file another process (antivirus, indexer) is reading.
                if attempt == 4:
                    tmp.unlink(missing_ok=True)
                    raise
                time.sleep(0.05 * (attempt + 1))

    def _save(self, run: Run) -> None:
        # Lock order is always run.lock, then _save_lock. Holding the run's lock while saving
        # means saves of one run land in order, and nobody reads a status the file lacks.
        try:
            with run.lock:
                data = run.detail()
                with self._save_lock:
                    self._write(data)
        except Exception as exc:  # saving history must never break a run
            logger.exception("Could not save run %s: %s", run.id, exc)

    def _settle(self, run: Run, status: TaskStatus, error: Optional[str] = None) -> None:
        """Records a status that waits on someone (approval) or ends the run: save, then announce."""
        with run.lock:
            run.set_status(status, error, broadcast=False)
            self._save(run)
            run.broadcast_status()

    # ----- lookups ------------------------------------------------------------------------

    def get(self, run_id: str) -> Run | StoredRun:
        with self._lock:
            run = self._runs.get(run_id) or self._stored.get(run_id)
        if run is None:
            raise RunNotFoundError(run_id)
        return run

    def _live(self, run_id: str) -> Run:
        run = self.get(run_id)
        if not isinstance(run, Run):
            raise RunStateError("This run finished before the server restarted and is read-only.")
        return run

    def list(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            items = [r.summary() for r in self._runs.values()]
            items += [r.summary() for rid, r in self._stored.items() if rid not in self._runs]
        items.sort(key=lambda s: s.get("created_at") or "", reverse=True)
        return items[:limit]

    # ----- actions ------------------------------------------------------------------------

    def submit(
        self,
        query: str,
        dataset: Optional[Dataset],
        require_approval: bool = False,
        verify_claims: bool = True,
    ) -> Run:
        run = Run(
            run_id=f"run-{uuid.uuid4().hex[:12]}",
            query=query,
            dataset=dataset,
            require_approval=require_approval,
            verify_claims=verify_claims,
        )
        with self._lock:
            self._runs[run.id] = run
        run.system_event(
            "run_start",
            "Run queued.",
            {"dataset": run.dataset_info, "verify_claims": verify_claims, "require_approval": require_approval},
        )
        self._save(run)
        self._executor.submit(self._execute, run, None)
        return run

    def decide(self, run_id: str, action: ApprovalAction, feedback: Optional[str]) -> Run:
        run = self._live(run_id)
        with run.lock:
            if run.status != TaskStatus.WAITING_APPROVAL or run.orchestrator is None:
                raise RunStateError(f"This run is not waiting for a decision (status: {run.status.value}).")
            if action == ApprovalAction.REQUEST_REANALYSIS and run.state.get("retry_count", 0) >= MAX_REANALYSES:
                raise RunStateError(f"This run was already sent back {MAX_REANALYSES} times.")
            approval = run.state.get("human_approval")
            if approval is not None:
                approval.status = "decision_queued"
            run.set_status(TaskStatus.QUEUED)
        self._save(run)
        decision = {"action": action.value, "feedback": feedback}
        self._executor.submit(self._execute, run, decision)
        return run

    def cancel(self, run_id: str) -> Run:
        run = self._live(run_id)
        with run.lock:
            if run.status in TERMINAL_STATUSES:
                raise RunStateError(f"This run already ended (status: {run.status.value}).")
            run.cancel_event.set()
            waiting = run.status == TaskStatus.WAITING_APPROVAL
        if waiting:
            # Nothing is executing, so the cancel takes effect now.
            self._finish(run, TaskStatus.CANCELLED, None)
        else:
            run.system_event("cancel_requested", "Stopping the run after the current step.")
        return run

    def subscribe(self, run_id: str, loop: asyncio.AbstractEventLoop) -> Tuple[List[Dict[str, Any]], Optional[_Subscriber]]:
        """History so far plus a live queue, taken atomically so no event is missed or repeated."""
        run = self.get(run_id)
        if isinstance(run, StoredRun):
            data = run.detail()
            history = [{"type": "trace", "data": e} for e in data.get("events", [])]
            history.append({"type": "status", "data": {"status": data["status"], "error": data.get("error"), "totals": data.get("totals")}})
            history.append({"type": "end", "data": {}})
            return history, None
        with run.lock:
            history = [{"type": "trace", "data": _jsonable(e)} for e in run.events]
            history.append({"type": "status", "data": run.status_payload()})
            if run.status in TERMINAL_STATUSES:
                history.append({"type": "end", "data": {}})
                return history, None
            sub = _Subscriber(loop)
            run.subscribers.append(sub)
            return history, sub

    def unsubscribe(self, run_id: str, sub: _Subscriber) -> None:
        try:
            run = self.get(run_id)
        except RunNotFoundError:
            return
        if isinstance(run, Run):
            with run.lock:
                run.subscribers = [s for s in run.subscribers if s is not sub]

    def shutdown(self) -> None:
        with self._lock:
            runs = list(self._runs.values())
        for run in runs:
            run.cancel_event.set()
        self._executor.shutdown(wait=False, cancel_futures=True)

    # ----- execution (worker thread) ------------------------------------------------------

    def _make_llm(self) -> LLMProvider:
        if self._llm_factory is not None:
            return self._llm_factory()
        from aegis.llm import get_llm_provider

        return get_llm_provider(self.settings)

    def _execute(self, run: Run, decision: Optional[Dict[str, Any]]) -> None:
        if run.cancel_event.is_set():
            self._finish(run, TaskStatus.CANCELLED, None)
            return

        run.start_segment()
        run.set_status(TaskStatus.PLANNING if decision is None else TaskStatus.EXECUTING)
        timeout = self.settings.task_timeout_s

        def on_node(current_state: Dict[str, Any]) -> None:
            with run.lock:
                run.state = dict(current_state)
                status = current_state.get("status")
                if isinstance(status, TaskStatus) and status not in TERMINAL_STATUSES and status != run.status:
                    if status != TaskStatus.WAITING_APPROVAL:
                        run.set_status(status)
            if run.cancel_event.is_set():
                raise RunCancelled()

        try:
            if decision is None:
                llm = _GuardedLLM(self._make_llm(), run.cancel_event, time.monotonic() + timeout, timeout)
                ctx = TaskContext(dataset=run.dataset.frame if run.dataset else None, task_id=run.id)
                orchestrator = AegisOrchestrator(llm_provider=llm, task_context=ctx, trace_callback=run.add_event)
                with run.lock:
                    run.task_context = ctx
                    run.orchestrator = orchestrator
                initial_state = {
                    "task_id": run.id,
                    "query": run.query,
                    "has_dataset": run.dataset is not None,
                    "dataset_name": run.dataset.name if run.dataset else None,
                    "dataset_summary": run.dataset.prompt_summary() if run.dataset else None,
                    "require_human_approval": run.require_approval,
                    "verify_claims": run.verify_claims,
                    "retry_count": 0,
                    "human_feedback": None,
                    "current_subtask_index": 0,
                    "specialist_results": {},
                    "trace_events": [],
                    "status": TaskStatus.PLANNING,
                    "errors": [],
                }
                run.system_event("run_started", "Run started.")
                final = orchestrator.run(initial_state, on_node_finish=on_node)
            else:
                orchestrator = run.orchestrator
                if orchestrator is None:
                    raise RuntimeError("The run's workflow is no longer in memory.")
                # A fresh time limit for each continuation after a decision.
                inner = orchestrator.llm
                if isinstance(inner, _GuardedLLM):
                    inner._deadline = time.monotonic() + timeout
                final = orchestrator.resume(run.id, decision, on_node_finish=on_node)

            with run.lock:
                run.state = dict(final)
            status = final.get("status")
            if status == TaskStatus.WAITING_APPROVAL:
                run.end_segment()
                self._settle(run, TaskStatus.WAITING_APPROVAL)
                return
            if status in (TaskStatus.COMPLETED, TaskStatus.REJECTED):
                run.system_event("complete", "Run finished." if status == TaskStatus.COMPLETED else "Run ended: report rejected.")
                self._finish(run, status, None)
                return
            self._finish(run, TaskStatus.FAILED, f"The workflow stopped unexpectedly (status: {status}).")
        except RunCancelled:
            self._finish(run, TaskStatus.CANCELLED, None)
        except RunTimedOut as exc:
            self._finish(run, TaskStatus.FAILED, str(exc))
        except LLMNotConfiguredError as exc:
            self._finish(run, TaskStatus.FAILED, f"The language model is not set up: {exc}")
        except Exception as exc:
            logger.exception("Run %s failed", run.id)
            self._finish(run, TaskStatus.FAILED, f"{type(exc).__name__}: {exc}")

    def _finish(self, run: Run, status: TaskStatus, error: Optional[str]) -> None:
        run.end_segment()
        if status == TaskStatus.CANCELLED:
            run.system_event("cancelled", "Run cancelled.")
        elif status == TaskStatus.FAILED:
            run.system_event("error", error or "Run failed.")
        self._settle(run, status, error)
        run.release()


_manager: Optional[RunManager] = None
_manager_lock = threading.Lock()


def get_run_manager() -> RunManager:
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = RunManager()
        return _manager


def set_run_manager(manager: Optional[RunManager]) -> None:
    """Replaces the shared manager (None resets it). Used by the app lifespan and tests."""
    global _manager
    with _manager_lock:
        if _manager is not None and _manager is not manager:
            _manager.shutdown()
        _manager = manager


__all__ = [
    "RUN_ID_PATTERN",
    "Run",
    "RunManager",
    "RunNotFoundError",
    "RunStateError",
    "StoredRun",
    "TERMINAL_STATUSES",
    "get_run_manager",
    "set_run_manager",
]
