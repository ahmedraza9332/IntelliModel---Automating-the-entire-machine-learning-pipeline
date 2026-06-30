"""
IntelliModel MCP server — exposes the FULL pipeline to AI agents.

Every tool is a thin wrapper over the same :mod:`intellimodel.runtime` /
:mod:`intellimodel.predict` layer the REST API uses, so agents and the web UI
drive one shared graph (and can watch each other's jobs by job_id).

Run (stdio transport)::

    python -m intellimodel.mcp_server

Typical agent flow:
    start_pipeline -> (poll get_status) -> submit_clarification
      -> submit_model_selection -> submit_review(action="train", model=...)
      -> submit_deploy(True) -> predict(...)
At any point: rewind_to_stage(job_id, stage) to redo from an earlier stage.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from uuid import uuid4

from mcp.server.fastmcp import FastMCP

from . import runtime
from .predict import get_predictor

mcp = FastMCP("IntelliModel")


# ---------------------------------------------------------------------------
# Plain implementations (kept separate so they are unit-testable)
# ---------------------------------------------------------------------------
def _start(dataset_path: str, target_column: str, goal: str = "") -> Dict[str, Any]:
    job_id = uuid4().hex[:12]
    status = runtime.start_pipeline(job_id, dataset_path, target_column, goal)
    status["job_id"] = job_id
    return status


def _status(job_id: str) -> Dict[str, Any]:
    return runtime.get_status(job_id)


def _submit_clarification(job_id: str, answers: Dict[str, str]) -> Dict[str, Any]:
    return runtime.resume(job_id, answers)


def _submit_model_selection(job_id: str, models: List[str]) -> Dict[str, Any]:
    return runtime.resume(job_id, models)


def _submit_review(job_id: str, action: str, model: Optional[str] = None) -> Dict[str, Any]:
    return runtime.resume(job_id, {"action": action, "model": model})


def _submit_improvement(job_id: str, accept: bool) -> Dict[str, Any]:
    return runtime.resume(job_id, {"accept": accept})


def _submit_deploy(job_id: str, deploy: bool = True) -> Dict[str, Any]:
    return runtime.resume(job_id, {"deploy": deploy})


def _rewind(job_id: str, stage: str) -> Dict[str, Any]:
    return runtime.rewind_to_stage(job_id, stage)


def _feature_schema(job_id: str) -> Dict[str, Any]:
    predictor = get_predictor(runtime.load_state(job_id))
    return {
        "job_id": job_id,
        "processed_features": predictor.feature_names(),
        "raw_features": predictor.raw_feature_names(),
        "target_column": predictor.target_column,
    }


def _list_models(job_id: str) -> Dict[str, Any]:
    status = runtime.get_status(job_id)
    return {
        "job_id": job_id,
        "recommendations": status.get("recommendations", []),
        "validation": status.get("validation", {}),
        "chosen_model": status.get("chosen_model"),
    }


def _predict(job_id: str, features: Dict[str, Any], raw: bool = False) -> Dict[str, Any]:
    predictor = get_predictor(runtime.load_state(job_id))
    value = predictor.predict_raw(features) if raw else predictor.predict_processed(features)
    return {"job_id": job_id, "prediction": value, "target_column": predictor.target_column, "raw": raw}


# ---------------------------------------------------------------------------
# Tool registrations (docstrings become the agent-facing descriptions)
# ---------------------------------------------------------------------------
@mcp.tool()
def start_pipeline(dataset_path: str, target_column: str, goal: str = "") -> Dict[str, Any]:
    """Start a new ML pipeline run on a CSV. Returns a job_id and the first
    decision the pipeline is waiting on (see status['awaiting'])."""
    return _start(dataset_path, target_column, goal)


@mcp.tool()
def get_status(job_id: str) -> Dict[str, Any]:
    """Get the current stage, the pending decision ('awaiting' + 'pending'),
    results so far, and the list of stages you can rewind to."""
    return _status(job_id)


@mcp.tool()
def submit_clarification(job_id: str, answers: Dict[str, str]) -> Dict[str, Any]:
    """Answer the clarifying questions (map of question text -> answer)."""
    return _submit_clarification(job_id, answers)


@mcp.tool()
def submit_model_selection(job_id: str, models: List[str]) -> Dict[str, Any]:
    """Choose which recommended model names to validate."""
    return _submit_model_selection(job_id, models)


@mcp.tool()
def submit_review(job_id: str, action: str, model: Optional[str] = None) -> Dict[str, Any]:
    """After validation, decide what to do next: action='train' (with model=name),
    'improve' (with model=name), or 'rerecommend'."""
    return _submit_review(job_id, action, model)


@mcp.tool()
def submit_improvement(job_id: str, accept: bool) -> Dict[str, Any]:
    """After an improvement pass, accept (True) or reject (False) the improved model."""
    return _submit_improvement(job_id, accept)


@mcp.tool()
def submit_deploy(job_id: str, deploy: bool = True) -> Dict[str, Any]:
    """After training, mark the model deployable (True) or stop (False)."""
    return _submit_deploy(job_id, deploy)


@mcp.tool()
def rewind_to_stage(job_id: str, stage: str) -> Dict[str, Any]:
    """Jump the run back to an earlier stage (downstream progress is discarded).
    Valid stages: clarify, preprocess, model_selection, validate, improve, train, deploy."""
    return _rewind(job_id, stage)


@mcp.tool()
def get_feature_schema(job_id: str) -> Dict[str, Any]:
    """Return the processed and raw feature names a trained job expects for prediction."""
    return _feature_schema(job_id)


@mcp.tool()
def list_models(job_id: str) -> Dict[str, Any]:
    """Return recommended models, validation metrics, and the chosen model."""
    return _list_models(job_id)


@mcp.tool()
def predict(job_id: str, features: Dict[str, Any], raw: bool = False) -> Dict[str, Any]:
    """Predict with a trained job. Set raw=True to pass original column values
    (they are preprocessed automatically); raw=False expects processed features."""
    return _predict(job_id, features, raw)


def main() -> None:
    mcp.run()  # stdio transport


if __name__ == "__main__":
    main()
