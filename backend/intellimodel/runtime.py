"""
Pipeline runtime — the single front-door-agnostic API over the graph.

Both the REST server and the MCP server call into here; neither talks to the
graph directly. State lives in a SQLite checkpointer (one thread_id per job),
so it survives process restarts and supports time-travel.

Key operations:
  * ``start_pipeline``  — create a job and run until the first interrupt.
  * ``get_status``      — current stage, pending decision, and result fields.
  * ``resume``          — answer the pending decision and continue.
  * ``rewind_to_stage`` — fork back to an earlier stage (downstream is redone).
"""
from __future__ import annotations

import sqlite3
import threading
from typing import Any, Dict, List, Optional

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from . import schemas as _schemas
from .config import DATA_DIR, job_dir
from .graph import STAGE_TO_NODE, build_graph
from .schemas import (
    ClarificationQuestion,
    ClarificationRound,
    DatasetProfile,
    ImprovementResult,
    IntelliModelState,
    ModelMetrics,
    ModelRec,
    PreprocessingPlan,
    PreprocessStep,
    Recommendations,
    SanityCheckResult,
    SanityIssue,
    Stage,
    TaskType,
    ValidationResult,
)

# Our own state types the checkpoint serializer must be allowed to round-trip.
_ALLOWED_STATE_TYPES = (
    IntelliModelState, DatasetProfile, ClarificationQuestion, ClarificationRound,
    PreprocessStep, PreprocessingPlan, ModelRec, Recommendations, ModelMetrics,
    ValidationResult, ImprovementResult, SanityIssue, SanityCheckResult, TaskType, Stage,
)

_DB_PATH = DATA_DIR / "intellimodel_graph.sqlite"
_lock = threading.Lock()
_graph = None  # compiled graph singleton


def _get_graph():
    global _graph
    if _graph is None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(_DB_PATH), check_same_thread=False)
        # Allow our own Pydantic state models to round-trip through the msgpack
        # checkpoint serializer (otherwise langgraph warns and will block them).
        serde = JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_STATE_TYPES)
        saver = SqliteSaver(conn, serde=serde)
        try:
            saver.setup()
        except Exception:
            pass
        _graph = build_graph(checkpointer=saver)
    return _graph


def _config(job_id: str) -> dict:
    return {"configurable": {"thread_id": job_id}}


def _pending_decision(snapshot) -> Optional[Dict[str, Any]]:
    """Return the payload of the interrupt the graph is waiting on, if any."""
    for task in (snapshot.tasks or ()):
        interrupts = getattr(task, "interrupts", None) or ()
        for itr in interrupts:
            return itr.value
    return None


def _snapshot_to_status(job_id: str, snapshot) -> Dict[str, Any]:
    values = snapshot.values or {}
    try:
        state = IntelliModelState.model_validate(values)
    except Exception:
        state = None

    pending = _pending_decision(snapshot)
    stages_seen = _stages_seen(job_id)
    status: Dict[str, Any] = {
        "job_id": job_id,
        "stage": (values.get("stage").value if hasattr(values.get("stage"), "value") else values.get("stage")),
        "awaiting": pending["type"] if isinstance(pending, dict) else None,
        "pending": pending,
        "error": values.get("error"),
        "next_nodes": list(snapshot.next or ()),
        "rewindable_stages": stages_seen,
    }
    if state is not None:
        status.update({
            "task_type": state.task_type.value if state.task_type else None,
            "recommendations": [r.model_dump() for r in state.recommendations],
            "selected_for_validation": state.selected_for_validation,
            "validation": {k: vr.model_dump() for k, vr in state.validation.items()},
            "improvement": state.improvement.model_dump() if state.improvement else None,
            "chosen_model": state.chosen_model,
            "artifact_path": state.artifact_path,
            "deployment_ready": state.deployment_ready,
            "clarifications": [c.model_dump() for c in state.clarifications],
        })
    return status


def _stages_seen(job_id: str) -> List[str]:
    seen: List[str] = []
    try:
        for snap in _get_graph().get_state_history(_config(job_id)):
            st = (snap.values or {}).get("stage")
            st = st.value if hasattr(st, "value") else st
            if st and st not in seen and st != Stage.error.value:
                seen.append(st)
    except Exception:
        pass
    return seen


# ---------------------------------------------------------------------------
# Public operations
# ---------------------------------------------------------------------------
def start_pipeline(job_id: str, dataset_path: str, target_column: str, goal: str = "") -> Dict[str, Any]:
    """Create a job and run until the first interrupt (or completion/error)."""
    job_dir(job_id)  # ensure per-job working dirs exist
    initial = IntelliModelState(
        job_id=job_id, dataset_path=dataset_path, target_column=target_column, goal=goal,
    )
    graph = _get_graph()
    with _lock:
        graph.invoke(initial, _config(job_id))
        snapshot = graph.get_state(_config(job_id))
    return _snapshot_to_status(job_id, snapshot)


def get_status(job_id: str) -> Dict[str, Any]:
    graph = _get_graph()
    snapshot = graph.get_state(_config(job_id))
    if not snapshot.created_at and not (snapshot.values or {}):
        raise KeyError(f"Job '{job_id}' not found.")
    return _snapshot_to_status(job_id, snapshot)


def load_state(job_id: str) -> IntelliModelState:
    """Return the full typed state for a job (used by the predictor)."""
    snapshot = _get_graph().get_state(_config(job_id))
    values = snapshot.values or {}
    if not values:
        raise KeyError(f"Job '{job_id}' not found.")
    return IntelliModelState.model_validate(values)


def resume(job_id: str, value: Any) -> Dict[str, Any]:
    """Answer the pending decision (Command(resume=value)) and continue."""
    graph = _get_graph()
    with _lock:
        graph.invoke(Command(resume=value), _config(job_id))
        snapshot = graph.get_state(_config(job_id))
    return _snapshot_to_status(job_id, snapshot)


def rewind_to_stage(job_id: str, stage: str) -> Dict[str, Any]:
    """Fork the run back to ``stage``; everything downstream will be redone.

    Finds the most recent checkpoint that was about to enter the stage's node
    and replays from there (a new branch). The caller is responsible for warning
    the user that downstream progress is discarded.
    """
    target_node = STAGE_TO_NODE.get(stage)
    if not target_node:
        raise ValueError(f"Unknown rewind stage '{stage}'. Valid: {sorted(set(STAGE_TO_NODE))}")
    graph = _get_graph()
    with _lock:
        target_cfg = None
        for snap in graph.get_state_history(_config(job_id)):
            if target_node in (snap.next or ()):
                target_cfg = snap.config
                break
        if target_cfg is None:
            raise ValueError(f"No checkpoint found to rewind to stage '{stage}'.")
        graph.invoke(None, target_cfg)  # replay/fork from the chosen checkpoint
        snapshot = graph.get_state(_config(job_id))
    return _snapshot_to_status(job_id, snapshot)
