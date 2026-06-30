"""
IntelliModel REST API (runtime-backed).

The new HTTP surface for the React UI. Unlike the legacy ``api_server.py`` there
is no in-memory ``_jobs`` dict and no ``job.status`` string machine — all state
lives in the graph checkpointer (:mod:`intellimodel.runtime`). Long-running
steps run in background threads; the UI polls ``GET /api/status`` or subscribes
to ``GET /api/stream``.

Run::

    uvicorn intellimodel.api:app --host 0.0.0.0 --port 9000
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .config import job_dir
from . import runtime
from .predict import get_predictor

# ---------------------------------------------------------------------------
# Background-execution bookkeeping (busy/error per job — NOT pipeline state)
# ---------------------------------------------------------------------------
_busy: set[str] = set()
_errors: Dict[str, str] = {}
_pending_inputs: Dict[str, Dict[str, Any]] = {}  # job_id -> {csv,target,goal}
_job_owners: Dict[str, int] = {}                  # job_id -> user_id (for basic ownership)
_bg_lock = threading.Lock()


def _run_bg(job_id: str, fn, *args) -> None:
    def task() -> None:
        with _bg_lock:
            _busy.add(job_id)
            _errors.pop(job_id, None)
        try:
            fn(*args)
        except Exception as exc:  # surface in status; do not crash the server
            with _bg_lock:
                _errors[job_id] = str(exc)
        finally:
            with _bg_lock:
                _busy.discard(job_id)
    threading.Thread(target=task, daemon=True).start()


def _status_payload(job_id: str) -> Dict[str, Any]:
    busy = job_id in _busy
    err = _errors.get(job_id)
    try:
        status = runtime.get_status(job_id)
    except KeyError:
        # Job started but no checkpoint written yet (still in the first node).
        status = {"job_id": job_id, "stage": "starting", "awaiting": None}
    status["busy"] = busy
    if err and not status.get("error"):
        status["error"] = err
    return status


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------

def _get_user_from_request(request: Request):
    """Return the signed-in UserRecord, or None if not authenticated."""
    try:
        from auth.router import get_current_user_optional  # type: ignore[import]
        return get_current_user_optional(request)
    except Exception:
        return None


def require_auth(request: Request):
    """FastAPI dependency: require a valid im_session cookie.

    Returns the UserRecord on success; raises HTTP 401 otherwise.
    The /api/health endpoint is intentionally excluded from this dependency.
    """
    user = _get_user_from_request(request)
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Please sign in with Google.",
        )
    return user


# ---------------------------------------------------------------------------
# Lifespan — initialise auth DB tables on startup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app_: FastAPI):
    try:
        from auth.db import get_connection, init_db  # type: ignore[import]
        conn = get_connection()
        try:
            init_db(conn)
            print("[INFO] Auth DB initialised.")
        finally:
            conn.close()
    except Exception as exc:
        print(f"[WARN] Auth DB init skipped: {exc}")
    yield


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="IntelliModel API", version="2.0.0", lifespan=lifespan)

_origins_env = os.getenv("INTELLIMODEL_CORS_ORIGINS", "").strip()
_allow_origins = (
    [o.strip() for o in _origins_env.split(",") if o.strip()]
    if _origins_env
    else [
        "http://localhost:5173",
        "http://localhost:3000",
        "http://localhost:8080",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:8080",
    ]
)
# Explicit origins (not "*") so credentialed requests are accepted by browsers.
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount auth routes (Google sign-in, /me, logout).
try:
    from auth.router import router as auth_router  # type: ignore[import]
    app.include_router(auth_router)
    print("[INFO] Auth router mounted.")
except Exception as _auth_exc:
    print(f"[WARN] auth router not mounted: {_auth_exc}")


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------
class ClarifyBody(BaseModel):
    answers: Dict[str, str]


class SelectBody(BaseModel):
    models: List[str]


class ReviewBody(BaseModel):
    action: str               # "train" | "improve" | "rerecommend"
    model: Optional[str] = None


class ImproveDecisionBody(BaseModel):
    accept: bool


class DeployBody(BaseModel):
    deploy: bool = True


class RewindBody(BaseModel):
    stage: str


class PredictBody(BaseModel):
    features: Dict[str, Any]
    raw: bool = False


# ---------------------------------------------------------------------------
# Upload + start  (protected)
# ---------------------------------------------------------------------------
@app.post("/api/upload", status_code=201)
async def upload(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    goal: str = Form(""),
    user=Depends(require_auth),
) -> Dict[str, Any]:
    target_column = target_column.strip()
    if not target_column:
        raise HTTPException(400, "'target_column' cannot be empty.")
    if len(goal.strip()) < 10:
        raise HTTPException(400, "'goal' is too short — give at least 10 characters of dataset context.")
    name = Path(file.filename or "dataset.csv").name
    if Path(name).suffix.lower() != ".csv":
        raise HTTPException(415, "Only .csv files are supported.")
    contents = await file.read()
    if not contents:
        raise HTTPException(400, "Uploaded file is empty.")
    import pandas as pd
    try:
        try:
            peek = pd.read_csv(io.BytesIO(contents), nrows=5, encoding="utf-8")
        except UnicodeDecodeError:
            peek = pd.read_csv(io.BytesIO(contents), nrows=5, encoding="latin-1")
    except Exception as exc:
        raise HTTPException(400, f"File is not a valid CSV: {exc}")
    if peek.shape[1] < 2:
        raise HTTPException(400, "Dataset needs at least 2 columns (one feature + target).")
    if target_column not in peek.columns:
        raise HTTPException(400, f"Target '{target_column}' not in CSV. Columns: {list(peek.columns)}")

    job_id = uuid.uuid4().hex
    out = job_dir(job_id)
    csv_path = out / name
    csv_path.write_bytes(contents)
    with _bg_lock:
        _pending_inputs[job_id] = {"csv": str(csv_path), "target": target_column, "goal": goal.strip()}
        _job_owners[job_id] = user.id
    return {
        "job_id": job_id,
        "filename": name,
        "target_column": target_column,
        "status": "uploaded",
    }


@app.post("/api/start/{job_id}")
def start(job_id: str, user=Depends(require_auth)) -> Dict[str, Any]:
    with _bg_lock:
        inp = _pending_inputs.get(job_id)
    if not inp:
        raise HTTPException(404, f"No uploaded dataset for job '{job_id}'. Upload first.")
    _run_bg(job_id, runtime.start_pipeline, job_id, inp["csv"], inp["target"], inp["goal"])
    return {"job_id": job_id, "status": "started"}


# ---------------------------------------------------------------------------
# Status + stream  (protected)
# ---------------------------------------------------------------------------
@app.get("/api/status/{job_id}")
def status(job_id: str, user=Depends(require_auth)) -> Dict[str, Any]:
    return _status_payload(job_id)


@app.get("/api/stream/{job_id}")
async def stream(job_id: str, user=Depends(require_auth)):
    async def gen():
        last = None
        idle = 0
        while True:
            payload = _status_payload(job_id)
            key = (payload.get("stage"), payload.get("awaiting"), payload.get("busy"), payload.get("error"))
            if key != last:
                last = key
                yield f"data: {json.dumps(payload)}\n\n"
            terminal = payload.get("stage") == "deployed" or payload.get("error")
            if terminal and not payload.get("busy"):
                idle += 1
                if idle > 2:
                    yield f"data: {json.dumps({'done': True, **payload})}\n\n"
                    break
            await asyncio.sleep(0.5)
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------------------
# HITL decision endpoints  (protected)
# ---------------------------------------------------------------------------
@app.post("/api/clarify/{job_id}")
def clarify(job_id: str, body: ClarifyBody, user=Depends(require_auth)) -> Dict[str, Any]:
    _run_bg(job_id, runtime.resume, job_id, body.answers)
    return {"job_id": job_id, "status": "resumed"}


@app.post("/api/select/{job_id}")
def select(job_id: str, body: SelectBody, user=Depends(require_auth)) -> Dict[str, Any]:
    if not body.models:
        raise HTTPException(400, "models cannot be empty.")
    _run_bg(job_id, runtime.resume, job_id, body.models)
    return {"job_id": job_id, "status": "resumed"}


@app.post("/api/review/{job_id}")
def review(job_id: str, body: ReviewBody, user=Depends(require_auth)) -> Dict[str, Any]:
    _run_bg(job_id, runtime.resume, job_id, {"action": body.action, "model": body.model})
    return {"job_id": job_id, "status": "resumed"}


@app.post("/api/improve_decision/{job_id}")
def improve_decision(job_id: str, body: ImproveDecisionBody, user=Depends(require_auth)) -> Dict[str, Any]:
    _run_bg(job_id, runtime.resume, job_id, {"accept": body.accept})
    return {"job_id": job_id, "status": "resumed"}


@app.post("/api/deploy/{job_id}")
def deploy(job_id: str, body: DeployBody, user=Depends(require_auth)) -> Dict[str, Any]:
    _run_bg(job_id, runtime.resume, job_id, {"deploy": body.deploy})
    return {"job_id": job_id, "status": "resumed"}


@app.post("/api/rewind/{job_id}")
def rewind(job_id: str, body: RewindBody, user=Depends(require_auth)) -> Dict[str, Any]:
    _run_bg(job_id, runtime.rewind_to_stage, job_id, body.stage)
    return {"job_id": job_id, "status": "rewinding", "stage": body.stage}


# ---------------------------------------------------------------------------
# Prediction  (protected)
# ---------------------------------------------------------------------------
@app.post("/api/predict/{job_id}")
def predict(job_id: str, body: PredictBody, user=Depends(require_auth)) -> Dict[str, Any]:
    try:
        predictor = get_predictor(runtime.load_state(job_id))
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))
    try:
        value = predictor.predict_raw(body.features) if body.raw else predictor.predict_processed(body.features)
    except Exception as exc:
        raise HTTPException(400, f"Prediction failed: {exc}")
    return {"job_id": job_id, "prediction": value, "target_column": predictor.target_column, "raw": body.raw}


@app.get("/api/features/{job_id}")
def features(job_id: str, user=Depends(require_auth)) -> Dict[str, Any]:
    try:
        predictor = get_predictor(runtime.load_state(job_id))
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))
    return {
        "job_id": job_id,
        "processed_features": predictor.feature_names(),
        "raw_features": predictor.raw_feature_names(),
        "target_column": predictor.target_column,
    }


# ---------------------------------------------------------------------------
# Health (public — no auth)
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "busy_jobs": len(_busy)}
