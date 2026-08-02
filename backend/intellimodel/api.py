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
from .retrain import retrain_with_new_data

# ---------------------------------------------------------------------------
# Background-execution bookkeeping (busy/error per job — NOT pipeline state)
# ---------------------------------------------------------------------------
_busy: set[str] = set()
_errors: Dict[str, str] = {}
_pending_inputs: Dict[str, Dict[str, Any]] = {}  # job_id -> {csv,target,goal}
_job_owners: Dict[str, int] = {}                  # job_id -> user_id (for basic ownership)
_bg_lock = threading.Lock()

# Retrain tracking — separate from pipeline _busy so they don't interfere
_retrain_status: Dict[str, Dict[str, Any]] = {}   # job_id -> {busy, result, error}
_retrain_lock = threading.Lock()

# Cap uploads so a single request cannot exhaust server memory. Override with
# INTELLIMODEL_MAX_UPLOAD_MB (default 500 MB).
try:
    MAX_UPLOAD_BYTES = int(float(os.getenv("INTELLIMODEL_MAX_UPLOAD_MB", "500")) * 1024 * 1024)
except ValueError:
    MAX_UPLOAD_BYTES = 500 * 1024 * 1024


async def _read_capped(file: UploadFile, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    """Read an UploadFile in chunks, rejecting anything over ``max_bytes``.

    Reading in chunks (rather than ``await file.read()``) means an oversized
    upload is refused before it is fully buffered into memory.
    """
    chunks: List[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File too large (limit {max_bytes // (1024 * 1024)} MB).",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _sync_job_history(job_id: str) -> None:
    """Write current pipeline state to user_jobs table (best-effort)."""
    user_id = _job_owners.get(job_id)
    if user_id is None:
        return
    try:
        status = runtime.get_status(job_id)
    except Exception:
        return
    stage = status.get("stage") or "uploaded"
    task_type = status.get("task_type")
    chosen_model = status.get("chosen_model")
    artifact_path = status.get("artifact_path")
    validation = status.get("validation") or {}
    improvement = status.get("improvement")

    # Build metrics: prefer improvement metrics if accepted, else validation metrics.
    metrics = None
    if chosen_model and improvement and improvement.get("metrics_improved"):
        metrics = improvement.get("improved_metrics")
    elif chosen_model and chosen_model in validation:
        metrics = validation[chosen_model].get("metrics")

    import json as _json
    metrics_json = _json.dumps(metrics) if metrics else None
    trained_at = None
    if stage in ("trained", "deployed"):
        from auth.db import _iso, _utc_now  # type: ignore[import]
        trained_at = _iso(_utc_now())

    try:
        from auth.db import get_connection, upsert_user_job  # type: ignore[import]
        conn = get_connection()
        try:
            upsert_user_job(
                conn,
                job_id=job_id,
                user_id=user_id,
                task_type=task_type,
                stage=stage,
                model_name=chosen_model,
                metrics_json=metrics_json,
                artifact_path=artifact_path,
                trained_at=trained_at,
            )
        finally:
            conn.close()
    except Exception:
        pass  # history sync is non-critical — never crash the pipeline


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
            _sync_job_history(job_id)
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


# Job ids are uuid4().hex (32) from the REST upload or uuid4().hex[:12] from the
# MCP server. Anything else is rejected before it can touch the filesystem or
# the checkpointer thread_id.
_JOB_ID_RE = __import__("re").compile(r"^[0-9a-f]{12,32}$")


def _validate_job_id(job_id: str) -> None:
    if not _JOB_ID_RE.match(job_id or ""):
        raise HTTPException(status_code=400, detail="Invalid job id.")


def require_job_owner(job_id: str, user) -> None:
    """Enforce that ``user`` owns ``job_id``.

    Without this, any signed-in user who knows (or guesses) another user's
    job_id could read that job's status/results, drive its pipeline, or run
    predictions against it (IDOR / broken object-level authorization).

    Uses the in-memory owner map as a fast path and falls back to the persisted
    user_jobs table (authoritative across restarts). A mismatch is reported as
    404 rather than 403 so we don't confirm the existence of others' jobs.
    """
    _validate_job_id(job_id)

    owner = _job_owners.get(job_id)
    if owner is not None:
        if owner != user.id:
            raise HTTPException(status_code=404, detail="Job not found.")
        return

    try:
        from auth.db import get_connection, get_user_job  # type: ignore[import]
        conn = get_connection()
        try:
            job = get_user_job(conn, job_id, user.id)
        finally:
            conn.close()
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="Could not verify job ownership.")
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")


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
        "http://localhost:8081",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:8080",
        "http://127.0.0.1:8081",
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


class PlanReviewBody(BaseModel):
    approved: bool = False
    feedback: Optional[str] = None


class SanityReviewBody(BaseModel):
    fix: bool = False   # True = re-preprocess with fixes; False = continue anyway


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
    contents = await _read_capped(file)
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

    # Write initial history record so it shows up in /api/history immediately.
    try:
        from auth.db import get_connection, upsert_user_job  # type: ignore[import]
        _conn = get_connection()
        try:
            upsert_user_job(
                _conn,
                job_id=job_id,
                user_id=user.id,
                dataset_name=Path(name).stem,
                target_column=target_column,
                goal=goal.strip(),
                stage="uploaded",
            )
        finally:
            _conn.close()
    except Exception:
        pass

    return {
        "job_id": job_id,
        "filename": name,
        "target_column": target_column,
        "status": "uploaded",
    }


@app.post("/api/start/{job_id}")
def start(job_id: str, user=Depends(require_auth)) -> Dict[str, Any]:
    require_job_owner(job_id, user)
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
    require_job_owner(job_id, user)
    return _status_payload(job_id)


@app.get("/api/stream/{job_id}")
async def stream(job_id: str, user=Depends(require_auth)):
    require_job_owner(job_id, user)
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
    require_job_owner(job_id, user)
    _run_bg(job_id, runtime.resume, job_id, body.answers)
    return {"job_id": job_id, "status": "resumed"}


@app.post("/api/select/{job_id}")
def select(job_id: str, body: SelectBody, user=Depends(require_auth)) -> Dict[str, Any]:
    require_job_owner(job_id, user)
    if not body.models:
        raise HTTPException(400, "models cannot be empty.")
    _run_bg(job_id, runtime.resume, job_id, body.models)
    return {"job_id": job_id, "status": "resumed"}


@app.post("/api/review/{job_id}")
def review(job_id: str, body: ReviewBody, user=Depends(require_auth)) -> Dict[str, Any]:
    require_job_owner(job_id, user)
    _run_bg(job_id, runtime.resume, job_id, {"action": body.action, "model": body.model})
    return {"job_id": job_id, "status": "resumed"}


@app.post("/api/improve_decision/{job_id}")
def improve_decision(job_id: str, body: ImproveDecisionBody, user=Depends(require_auth)) -> Dict[str, Any]:
    require_job_owner(job_id, user)
    _run_bg(job_id, runtime.resume, job_id, {"accept": body.accept})
    return {"job_id": job_id, "status": "resumed"}


@app.post("/api/deploy/{job_id}")
def deploy(job_id: str, body: DeployBody, user=Depends(require_auth)) -> Dict[str, Any]:
    require_job_owner(job_id, user)
    _run_bg(job_id, runtime.resume, job_id, {"deploy": body.deploy})
    return {"job_id": job_id, "status": "resumed"}


@app.post("/api/plan_review/{job_id}")
def plan_review(job_id: str, body: PlanReviewBody, user=Depends(require_auth)) -> Dict[str, Any]:
    require_job_owner(job_id, user)
    _run_bg(job_id, runtime.resume, job_id, {"approved": body.approved, "feedback": body.feedback or ""})
    return {"job_id": job_id, "status": "resumed"}


@app.post("/api/sanity_review/{job_id}")
def sanity_review(job_id: str, body: SanityReviewBody, user=Depends(require_auth)) -> Dict[str, Any]:
    """User decision after the post-validation sanity check.

    fix=True  → re-preprocess with fixes applied, re-validate
    fix=False → accept current results and proceed to validation review
    """
    require_job_owner(job_id, user)
    _run_bg(job_id, runtime.resume, job_id, {"fix": body.fix})
    return {"job_id": job_id, "status": "resumed"}


@app.post("/api/rewind/{job_id}")
def rewind(job_id: str, body: RewindBody, user=Depends(require_auth)) -> Dict[str, Any]:
    require_job_owner(job_id, user)
    _run_bg(job_id, runtime.rewind_to_stage, job_id, body.stage)
    return {"job_id": job_id, "status": "rewinding", "stage": body.stage}


# ---------------------------------------------------------------------------
# Prediction  (protected)
# ---------------------------------------------------------------------------
@app.post("/api/predict/{job_id}")
def predict(job_id: str, body: PredictBody, user=Depends(require_auth)) -> Dict[str, Any]:
    require_job_owner(job_id, user)
    try:
        predictor = get_predictor(runtime.load_state(job_id))
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))
    try:
        value = predictor.predict_raw(body.features) if body.raw else predictor.predict_processed(body.features)
    except Exception as exc:
        raise HTTPException(400, f"Prediction failed: {exc}")
    return {"job_id": job_id, "prediction": value, "target_column": predictor.target_column, "raw": body.raw}


@app.post("/api/predict_batch/{job_id}")
async def predict_batch(
    job_id: str,
    file: UploadFile = File(...),
    user=Depends(require_auth),
):
    """Accept a CSV, add a 'prediction' column using raw features, return CSV."""
    import io as _io
    import pandas as pd

    require_job_owner(job_id, user)
    try:
        predictor = get_predictor(runtime.load_state(job_id))
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))

    contents = await _read_capped(file)
    if not contents:
        raise HTTPException(400, "Uploaded file is empty.")
    try:
        try:
            df = pd.read_csv(_io.BytesIO(contents), encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(_io.BytesIO(contents), encoding="latin-1")
    except Exception as exc:
        raise HTTPException(400, f"File is not a valid CSV: {exc}")

    errors: List[str] = []
    predictions = []
    for i, row in df.iterrows():
        try:
            val = predictor.predict_raw(row.to_dict())
            predictions.append(val)
        except Exception as exc:
            predictions.append(None)
            errors.append(f"Row {i}: {exc}")

    df["prediction"] = predictions

    buf = _io.StringIO()
    df.to_csv(buf, index=False)
    csv_bytes = buf.getvalue().encode("utf-8")

    stem = Path(file.filename or "predictions").stem
    return StreamingResponse(
        _io.BytesIO(csv_bytes),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{stem}_predictions.csv"'},
    )


@app.get("/api/features/{job_id}")
def features(job_id: str, user=Depends(require_auth)) -> Dict[str, Any]:
    require_job_owner(job_id, user)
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
# User history  (protected)
# ---------------------------------------------------------------------------
@app.get("/api/history")
def history(request: Request, user=Depends(require_auth)) -> List[Dict[str, Any]]:
    """Return all pipeline runs for the signed-in user, newest first."""
    try:
        from auth.db import get_connection, get_user_jobs  # type: ignore[import]
        conn = get_connection()
        try:
            jobs = get_user_jobs(conn, user.id)
        finally:
            conn.close()
    except Exception as exc:
        raise HTTPException(500, f"Could not load history: {exc}")

    result = []
    for job in jobs:
        d = job.to_dict()
        # Attach live pipeline status if the job is still in memory.
        try:
            live = runtime.get_status(job.job_id)
            d["stage"] = live.get("stage") or d["stage"]
            d["busy"] = job.job_id in _busy
            # Enrich with latest model/metrics if pipeline has moved forward
            if live.get("chosen_model") and not d.get("model_name"):
                d["model_name"] = live.get("chosen_model")
            if live.get("artifact_path") and not d.get("artifact_path"):
                d["artifact_path"] = live.get("artifact_path")
        except Exception:
            d["busy"] = False
        result.append(d)
    return result


@app.get("/api/history/{job_id}")
def history_detail(job_id: str, user=Depends(require_auth)) -> Dict[str, Any]:
    """Return history detail for a single job owned by the user."""
    try:
        from auth.db import get_connection, get_user_job  # type: ignore[import]
        conn = get_connection()
        try:
            job = get_user_job(conn, job_id, user.id)
        finally:
            conn.close()
    except Exception as exc:
        raise HTTPException(500, f"Could not load job: {exc}")
    if job is None:
        raise HTTPException(404, "Job not found.")
    d = job.to_dict()
    try:
        live = runtime.get_status(job_id)
        d.update({
            "stage": live.get("stage") or d["stage"],
            "busy": job_id in _busy,
            "task_type": live.get("task_type") or d.get("task_type"),
            "chosen_model": live.get("chosen_model") or d.get("model_name"),
            "artifact_path": live.get("artifact_path") or d.get("artifact_path"),
            "validation": live.get("validation"),
            "improvement": live.get("improvement"),
            "deployment_ready": live.get("deployment_ready", False),
        })
    except Exception:
        d["busy"] = False
    return d


# ---------------------------------------------------------------------------
# Model retraining with new data  (protected)
# ---------------------------------------------------------------------------

def _run_retrain(job_id: str, user_id: int, new_csv_bytes: bytes, new_csv_name: str) -> None:
    """Background task: retrain model and update DB on success."""
    with _retrain_lock:
        _retrain_status[job_id] = {"busy": True, "result": None, "error": None}
    try:
        result = retrain_with_new_data(job_id, new_csv_bytes, new_csv_name)
    except Exception as exc:
        with _retrain_lock:
            _retrain_status[job_id] = {"busy": False, "result": None, "error": str(exc)}
        return

    with _retrain_lock:
        _retrain_status[job_id] = {
            "busy": False,
            "result": result,
            "error": result.get("error"),
        }

    # Persist updated metrics / artifact to history DB if retrain succeeded
    if result.get("improved") and not result.get("error"):
        try:
            import json as _json
            from auth.db import get_connection, record_retrain  # type: ignore[import]
            conn = get_connection()
            try:
                record_retrain(
                    conn,
                    job_id=job_id,
                    metrics_json=_json.dumps(result.get("new_metrics")) if result.get("new_metrics") else None,
                    artifact_path=result.get("new_artifact_path"),
                )
            finally:
                conn.close()
        except Exception:
            pass  # history sync is non-critical


@app.post("/api/retrain/{job_id}", status_code=202)
async def retrain_model(
    job_id: str,
    file: UploadFile = File(...),
    user=Depends(require_auth),
) -> Dict[str, Any]:
    """Accept a new CSV and retrain the model with old + new combined data."""
    # Ownership check via DB
    try:
        from auth.db import get_connection, get_user_job  # type: ignore[import]
        conn = get_connection()
        try:
            job = get_user_job(conn, job_id, user.id)
        finally:
            conn.close()
    except Exception as exc:
        raise HTTPException(500, f"Could not verify job ownership: {exc}")
    if job is None:
        raise HTTPException(404, "Job not found.")
    if job.stage not in ("trained", "deployed"):
        raise HTTPException(400, f"Job must be in 'trained' or 'deployed' stage to retrain (current: {job.stage}).")

    with _retrain_lock:
        if _retrain_status.get(job_id, {}).get("busy"):
            raise HTTPException(409, "A retrain is already in progress for this job.")

    name = Path(file.filename or "new_data.csv").name
    if Path(name).suffix.lower() != ".csv":
        raise HTTPException(415, "Only .csv files are supported.")
    contents = await _read_capped(file)
    if not contents:
        raise HTTPException(400, "Uploaded file is empty.")

    # Validate CSV has at least the right shape
    import io as _io
    import pandas as pd
    try:
        try:
            peek = pd.read_csv(_io.BytesIO(contents), nrows=5, encoding="utf-8")
        except UnicodeDecodeError:
            peek = pd.read_csv(_io.BytesIO(contents), nrows=5, encoding="latin-1")
    except Exception as exc:
        raise HTTPException(400, f"File is not a valid CSV: {exc}")
    if peek.shape[1] < 2:
        raise HTTPException(400, "CSV must have at least 2 columns.")

    threading.Thread(
        target=_run_retrain,
        args=(job_id, user.id, contents, name),
        daemon=True,
    ).start()

    return {"job_id": job_id, "status": "retraining"}


@app.get("/api/retrain_status/{job_id}")
def retrain_status_endpoint(job_id: str, user=Depends(require_auth)) -> Dict[str, Any]:
    """Poll this endpoint to check retrain progress."""
    require_job_owner(job_id, user)
    with _retrain_lock:
        entry = _retrain_status.get(job_id)
    if entry is None:
        return {"job_id": job_id, "busy": False, "result": None, "error": None, "started": False}
    return {"job_id": job_id, **entry, "started": True}


# ---------------------------------------------------------------------------
# Health (public — no auth)
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "busy_jobs": len(_busy)}
