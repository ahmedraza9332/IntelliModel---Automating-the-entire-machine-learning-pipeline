"""
Deployment API: FastAPI app for generating predictions from a trained PKL model.
Feature names are read from the preprocessed dataset report; file paths are read from
master agent memory (processed_output_report_path).

The /predict_raw endpoint accepts raw (original dataset) feature values, runs them
through the same preprocessing code that was used during training, and returns the
model prediction — so users never have to worry about encoded/scaled column names.

Usage
-----
    cd backend
    python deployment/main.py

    # Do NOT use --reload: the workflow server writes JSON files (master_memory.json,
    # orchestrator_memory.json, etc.) into the backend directory while running.
    # Uvicorn's --reload watcher would restart this server on every such write,
    # causing brief downtime during active pipeline runs.
    # If you need live-reload while editing this file, restrict watching to .py only:
    #
    #   uvicorn deployment.main:app --host 0.0.0.0 --port 8000 --reload \
    #       --reload-exclude "*.json" --reload-exclude "*.pkl" \
    #       --reload-exclude "Datasets/*"
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Deployment folder is backend/deployment; backend root is parent
BACKEND_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MASTER_MEMORY_PATH = BACKEND_ROOT / "master_memory.json"


def _load_master_memory(master_memory_path: Optional[Path] = None) -> dict:
    """Load master memory JSON. Path from env MASTER_MEMORY_PATH or default."""
    path = master_memory_path or Path(os.environ.get("MASTER_MEMORY_PATH", str(DEFAULT_MASTER_MEMORY_PATH)))
    path = path.resolve() if not path.is_absolute() else path
    if not path.exists():
        raise FileNotFoundError(f"Master memory not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"master_memory.json is corrupted (invalid JSON): {path}\nError: {exc}"
        ) from exc


def _get_processed_output_report_path(master_memory: dict) -> Path:
    """Get processed_output_report_path from master memory (preprocessing section)."""
    prep = master_memory.get("preprocessing", {})
    path_str = prep.get("processed_output_report_path")
    if not path_str:
        raise ValueError(
            "preprocessing.processed_output_report_path not found in master memory. "
            "Run the preprocessing and save master memory first."
        )
    path = Path(path_str)
    if not path.is_absolute():
        path = (BACKEND_ROOT / path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Processed output report not found: {path}")
    return path


def _load_report_and_feature_names(report_path: Path) -> Tuple[List[str], Optional[str]]:
    """Load processed output report JSON; return (feature names, target_column)."""
    try:
        with report_path.open("r", encoding="utf-8") as f:
            report = json.load(f)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Processed output report is corrupted (invalid JSON): {report_path}\nError: {exc}"
        ) from exc
    columns = report.get("columns", {})
    if not columns:
        raise ValueError("Report has no 'columns' key or it is empty.")
    overview = report.get("dataset_overview", {})
    target = overview.get("target_column")
    return list(columns.keys()), target


def _resolve_pkl_path(master_memory: dict) -> Path:
    """Resolve path to the trained model PKL. Default: most recent *_full.pkl in full_training."""
    full_training_dir = BACKEND_ROOT / "LLM Orchestrator" / "full_training"
    if not full_training_dir.exists():
        raise FileNotFoundError(f"Full training directory not found: {full_training_dir}")
    pkl_files = list(full_training_dir.glob("*_full.pkl"))
    if not pkl_files:
        raise FileNotFoundError(f"No *_full.pkl file found in {full_training_dir}")
    return max(pkl_files, key=lambda p: p.stat().st_mtime)


def _get_preprocessing_code_path(master_memory: dict) -> Path:
    """Resolve the generated preprocessing code script from master memory."""
    prep = master_memory.get("preprocessing", {})
    code_path_str = prep.get("code_path")
    if not code_path_str:
        fh = master_memory.get("file_history", {})
        code_path_str = fh.get("preprocessing_code") or fh.get("generated_code")
    if not code_path_str:
        raise ValueError(
            "preprocessing.code_path not found in master memory. "
            "Run the preprocessing step first."
        )
    path = Path(code_path_str)
    if not path.is_absolute():
        path = (BACKEND_ROOT / path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Preprocessing code not found: {path}")
    return path


def _get_original_report(master_memory: dict) -> dict:
    """Load the original (pre-processing) dataset report from master memory."""
    prep = master_memory.get("preprocessing", {})
    report_path_str = (
        prep.get("report_path")
        or master_memory.get("file_history", {}).get("preprocessing_report")
        or master_memory.get("file_history", {}).get("report")
    )
    if report_path_str:
        rp = Path(report_path_str)
        if not rp.is_absolute():
            rp = (BACKEND_ROOT / rp).resolve()
        if rp.exists():
            with rp.open("r", encoding="utf-8") as f:
                return json.load(f)
    inline = prep.get("report")
    if inline and isinstance(inline, dict):
        return inline
    raise ValueError("Original dataset report not found in master memory.")


# Cached state — reloaded automatically when master_memory.json changes
_master_memory: Optional[dict] = None
_report_path: Optional[Path] = None
_feature_names: Optional[List[str]] = None
_model = None
_target_column: Optional[str] = None
_preprocessing_code_path: Optional[Path] = None
_original_report: Optional[dict] = None
_raw_feature_names: Optional[List[str]] = None
_mm_mtime: float = 0.0


def _ensure_loaded() -> None:
    """Load (or reload when master_memory.json has changed) all cached state."""
    global _master_memory, _report_path, _feature_names, _model, _target_column
    global _preprocessing_code_path, _original_report, _raw_feature_names
    global _mm_mtime

    mm_path = BACKEND_ROOT / "master_memory.json"
    try:
        current_mtime = mm_path.stat().st_mtime
    except FileNotFoundError:
        current_mtime = 0.0

    needs_reload = (
        _model is None
        or _feature_names is None
        or current_mtime != _mm_mtime
    )
    if not needs_reload:
        return

    _master_memory = _load_master_memory()
    _mm_mtime = current_mtime
    _report_path = _get_processed_output_report_path(_master_memory)
    _feature_names, _target_column = _load_report_and_feature_names(_report_path)
    if _target_column is None:
        _target_column = _master_memory.get("target_column")
    pkl_path = _resolve_pkl_path(_master_memory)
    _model = joblib.load(pkl_path)

    _preprocessing_code_path = _get_preprocessing_code_path(_master_memory)
    _original_report = _get_original_report(_master_memory)
    raw_cols = list(_original_report.get("columns", {}).keys())
    _raw_feature_names = [c for c in raw_cols if c != _target_column]


def _get_original_dataset_path(master_memory: dict) -> Path:
    """Resolve the path to the original (pre-preprocessing) training dataset."""
    path_str = master_memory.get("dataset_path") or master_memory.get(
        "file_history", {}
    ).get("dataset")
    if not path_str:
        raise ValueError(
            "Original dataset path not found in master memory (dataset_path). "
            "Run the preprocessing step first."
        )
    path = Path(path_str)
    if not path.is_absolute():
        path = (BACKEND_ROOT / path).resolve()
    if not path.exists():
        raise FileNotFoundError(
            f"Original training dataset not found at {path}. "
            "It is required to preprocess user inputs the same way the model was trained."
        )
    return path


def _run_preprocessing_on_raw(raw_row: Dict[str, Any]) -> pd.DataFrame:
    """
    Preprocess a single raw user row the SAME way the training dataset was
    preprocessed.

    Strategy (robust, no fit-skipping hacks):
      1. Load the original training dataset with encoding fallback.
      2. Coerce each user-supplied value to the same dtype as the corresponding
         training column so that numeric columns (e.g. year=2019) are never
         misclassified as dates and string categoricals are not force-cast to float.
      3. Tag the user row with a unique sentinel value in a temporary
         '__inference_marker__' column so that drop_duplicates() in the
         preprocessing script can never silently remove it (even if every feature
         value exactly matches a training row).
      4. Append the user row, write combined CSV, patch and run the script.
      5. Strip the sentinel column and return the last row by marker, not by
         positional index, so train-side dedup never causes an off-by-one error.
    """
    if (
        _preprocessing_code_path is None
        or _target_column is None
        or _master_memory is None
    ):
        raise RuntimeError("Preprocessing code / target / master memory not loaded.")

    dataset_path = _get_original_dataset_path(_master_memory)

    # ── 1. Load training data with encoding fallback ──────────────────────────
    try:
        original_df = pd.read_csv(dataset_path, encoding="utf-8")
    except UnicodeDecodeError:
        original_df = pd.read_csv(dataset_path, encoding="latin-1")

    if _target_column not in original_df.columns:
        raise RuntimeError(
            f"Target column '{_target_column}' missing from original dataset."
        )

    # ── 2. Placeholder for target, dtype-coerced feature values ──────────────
    target_series = original_df[_target_column]
    if pd.api.types.is_numeric_dtype(target_series):
        placeholder_target: Any = float(target_series.median())
    else:
        placeholder_target = target_series.mode(dropna=True).iloc[0]

    appended_row: Dict[str, Any] = {}
    for col in original_df.columns:
        if col == _target_column:
            appended_row[col] = placeholder_target
            continue

        if col not in raw_row:
            raise RuntimeError(
                f"Raw input is missing required feature: '{col}'"
            )

        val = raw_row[col]
        col_dtype = original_df[col].dtype

        # Coerce to match training column dtype to avoid date misclassification
        # and dtype conflicts in the combined DataFrame.
        if pd.api.types.is_integer_dtype(col_dtype):
            try:
                appended_row[col] = int(float(val))
            except (TypeError, ValueError):
                appended_row[col] = val
        elif pd.api.types.is_float_dtype(col_dtype):
            try:
                appended_row[col] = float(val)
            except (TypeError, ValueError):
                appended_row[col] = val
        elif pd.api.types.is_bool_dtype(col_dtype):
            if isinstance(val, bool):
                appended_row[col] = val
            else:
                appended_row[col] = str(val).lower() in ("1", "true", "yes")
        else:
            # String / object / categorical — keep as-is
            appended_row[col] = val

    missing_raw = [
        c for c in original_df.columns
        if c != _target_column and c not in raw_row
    ]
    if missing_raw:
        raise RuntimeError(
            f"Raw input is missing required feature(s): {missing_raw}"
        )

    # ── 3. Tag with unique sentinel so dedup cannot remove the user row ───────
    SENTINEL_COL = "__inference_marker__"
    SENTINEL_VAL = "__USER_INPUT_ROW__"
    original_df[SENTINEL_COL] = ""          # blank for all training rows
    appended_row[SENTINEL_COL] = SENTINEL_VAL

    combined_df = pd.concat(
        [original_df, pd.DataFrame([appended_row], columns=original_df.columns)],
        ignore_index=True,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="intellimodel_pred_"))
    try:
        input_csv = tmp_dir / "input.csv"
        combined_df.to_csv(input_csv, index=False, encoding="utf-8")

        original_code = _preprocessing_code_path.read_text(encoding="utf-8")
        patched_code = _patch_preprocessing_code(
            original_code, str(input_csv),
            sentinel_col=SENTINEL_COL, sentinel_val=SENTINEL_VAL,
        )

        script_path = tmp_dir / "preprocess.py"
        script_path.write_text(patched_code, encoding="utf-8")

        # Scrub secrets from the env — the preprocessing script is LLM-generated.
        _sub_env = {
            k: v for k, v in os.environ.items()
            if not any(m in k.upper() for m in (
                "KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL",
                "ANTHROPIC", "OPENAI", "GOOGLE_OAUTH", "AWS_", "AZURE",
                "SQLITE_PATH", "MASTER_MEMORY", "SESSION", "COOKIE",
            ))
        }
        result = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=str(tmp_dir),
            stdin=subprocess.DEVNULL,
            env=_sub_env,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Preprocessing script failed:\n{result.stderr[-2000:]}"
            )

        output_csv = tmp_dir / "processed_output.csv"
        if not output_csv.exists():
            raise FileNotFoundError(
                "Preprocessing script did not produce processed_output.csv in "
                f"{tmp_dir}"
            )

        df_out = pd.read_csv(output_csv, encoding="utf-8")

        # ── 5. Locate user row by sentinel, not by positional index ───────────
        if SENTINEL_COL in df_out.columns:
            user_rows = df_out[df_out[SENTINEL_COL] == SENTINEL_VAL]
            if user_rows.empty:
                raise RuntimeError(
                    "Preprocessing dropped the user's inference row (sentinel not found "
                    "in output). Check that the preprocessing script does not remove rows "
                    "based on outlier filtering or uniqueness constraints."
                )
            user_processed = user_rows.iloc[[0]].copy()
            user_processed = user_processed.drop(columns=[SENTINEL_COL])
        else:
            # Sentinel column was dropped by the preprocessing script — fall back
            # to the last row (safe only if the script preserves row order)
            if len(df_out) == 0:
                raise RuntimeError("Preprocessing produced an empty output CSV.")
            user_processed = df_out.iloc[[-1]].copy()

        if _target_column in user_processed.columns:
            user_processed = user_processed.drop(columns=[_target_column])

        # Align with the model's expected feature order. Fill any missing
        # one-hot dummies (reference category) with 0.
        for col in _feature_names:
            if col not in user_processed.columns:
                user_processed[col] = 0
        user_processed = user_processed[list(_feature_names)]
        return user_processed
    finally:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _patch_preprocessing_code(
    original_code: str,
    input_csv_path: str,
    sentinel_col: str = "__inference_marker__",
    sentinel_val: str = "__USER_INPUT_ROW__",
) -> str:
    """
    Minimal, safe patch for inference:

    1. Redirect only the FIRST pd.read_csv(...) call to the combined dataset.
       Uses a DOTALL regex so multi-line calls (with encoding=, dtype= kwargs
       spread over several lines) are matched correctly.

    2. Inject sentinel tracking:
       a. Prepend an initialisation block at the very top of the script so that
          _inference_sentinel_vals is always defined (even if step 2b is skipped).
       b. Capture the sentinel column values AFTER the complete try/except block
          that loads the CSV — NOT inside the try body, which would break the
          compound-statement grammar and produce a SyntaxError at `except`.
       c. Patch drop_duplicates() to exclude the sentinel column from duplicate
          detection so the user's row is never silently removed.

    3. Neutralise uniqueness/shape assertions that would crash at inference time.

    4. Inject code immediately before the LINE that calls .to_csv() to ensure the
       sentinel column is present in the saved output.

       CRITICAL: the injection must target the START OF THE LINE, not the position
       of the dot.  Inserting between "df" and ".to_csv(...)" splits the expression
       into two separate statements — "df" (valid but useless) and ".to_csv(...)"
       (invalid on its own) — which produces "SyntaxError: invalid syntax".
    """
    import re

    safe_input = input_csv_path.replace("\\", "\\\\")

    # ── 1. Replace first pd.read_csv(...) — DOTALL so multi-line args match ──
    patched = re.sub(
        r"pd\.read_csv\([\s\S]*?\)",   # DOTALL: matches across line breaks
        f"pd.read_csv(r'{safe_input}', encoding='utf-8')",
        original_code,
        count=1,
    )

    # ── 2a. Prepend sentinel variable initialisation at the very top ──────────
    # Guarantees _inference_sentinel_vals / _inference_sentinel_col are always
    # in scope even when the capture injection below is skipped for any reason.
    SENTINEL_INIT = (
        f"# --- IntelliModel inference: sentinel init ---\n"
        f"_inference_sentinel_col = {sentinel_col!r}\n"
        f"_inference_sentinel_vals = None\n"
        f"# ---------------------------------------------\n"
    )
    patched = SENTINEL_INIT + patched

    # ── 2b. Capture sentinel values after the try/except block ────────────────
    # We must inject AFTER the entire try/except compound statement, not inside
    # the try body.  Injecting between the indented try body and the `except`
    # clause breaks Python's compound-statement grammar (SyntaxError at except).
    #
    # Strategy: start scanning from the patched pd.read_csv call, then skip
    # forward past any indented or except/else/finally lines until we reach the
    # first top-level (column-0) statement that is NOT a compound-statement
    # continuation.  Insert SENTINEL_CAPTURE immediately before that line.
    SENTINEL_CAPTURE = (
        f"\n# --- IntelliModel inference: capture sentinel column ---\n"
        f"if _inference_sentinel_col in df.columns:\n"
        f"    _inference_sentinel_vals = df[_inference_sentinel_col].copy()\n"
        f"# -------------------------------------------------------\n"
    )
    # NOTE: re.sub halves doubled backslashes when producing the replacement,
    # so the patched code contains the original single-backslash path. We
    # search for the r-string prefix ("pd.read_csv(r'") which is unique to
    # the injected replacement; the original code uses pd.read_csv(variable).
    first_read_csv_pos = patched.find("pd.read_csv(r'")
    if first_read_csv_pos != -1:
        scan_pos = first_read_csv_pos
        inject_pos = None
        while scan_pos < len(patched):
            nl = patched.find("\n", scan_pos)
            if nl == -1:
                inject_pos = len(patched)
                break
            next_start = nl + 1
            next_nl = patched.find("\n", next_start)
            if next_nl == -1:
                next_nl = len(patched)
            line = patched[next_start:next_nl]
            stripped = line.strip()
            # Skip blank lines and comment-only lines
            if not stripped or stripped.startswith("#"):
                scan_pos = next_start
                continue
            if line and line[0] not in " \t":
                # Top-level line — still skip if it is part of the try compound
                if re.match(r"^(except|else|finally)\b", line):
                    scan_pos = next_start
                    continue
                # First real top-level statement after the try/except block
                inject_pos = next_start
                break
            scan_pos = next_start
        if inject_pos is not None:
            patched = patched[:inject_pos] + SENTINEL_CAPTURE + patched[inject_pos:]

    # ── 2c. Patch drop_duplicates() to exclude the sentinel column ────────────
    # Replace df.drop_duplicates() / df.drop_duplicates(inplace=True)
    # with a version that only considers non-sentinel columns for comparison.
    patched = re.sub(
        r"(df)\s*=\s*\1\.drop_duplicates\(\s*\)",
        (
            r"\1 = \1.drop_duplicates("
            f"subset=[c for c in \\1.columns if c != {sentinel_col!r}])"
        ),
        patched,
    )
    patched = re.sub(
        r"(df)\.drop_duplicates\(\s*inplace\s*=\s*True\s*\)",
        (
            r"\1.drop_duplicates("
            f"subset=[c for c in \\1.columns if c != {sentinel_col!r}], inplace=True)"
        ),
        patched,
    )

    # ── 3. Neutralise uniqueness / duplicate assertions ───────────────────────
    patched = re.sub(
        r"^\s*assert\b[^\n]*(?:nunique|unique\(\))[^\n]*(?:==|!=)[^\n]*(?:len\s*\(|nunique|shape)[^\n]*\n",
        "    pass  # inference: uniqueness assertion skipped\n",
        patched,
        flags=re.MULTILINE,
    )
    patched = re.sub(
        r"^\s*assert\b[^\n]*,\s*[\"'][^\n]*(?:[Dd]uplicate|[Uu]nique)[^\n]*[\"'][^\n]*\n",
        "    pass  # inference: uniqueness assertion skipped\n",
        patched,
        flags=re.MULTILINE,
    )

    # ── 4. Ensure sentinel column is in the DataFrame before saving ───────────
    # Find the variable name used in the first .to_csv() call so we attach the
    # sentinel to the correct DataFrame (may be 'df', 'output_df', etc.).
    #
    # CRITICAL: insert before the START OF THE LINE containing .to_csv(), NOT
    # before the dot character itself.  The old approach split "df.to_csv(...)"
    # into two separate statements — "df" and ".to_csv(...)" — which is invalid
    # Python and produces "SyntaxError: invalid syntax" at the .to_csv line.
    to_csv_match = re.search(r"(\w+)\s*\.to_csv\(", patched)
    if to_csv_match:
        save_var = to_csv_match.group(1)
        # Always overwrite the sentinel column with known-good string values
        # immediately before saving.  A prior pass of the preprocessing script
        # (e.g. label-encoding of residual object columns in a validation step)
        # may have converted the sentinel strings to integer category codes,
        # making the string lookup in main.py return zero rows.
        # Since the user row is always the LAST row (appended at inference time
        # and never removed by drop_duplicates because the sentinel is excluded
        # from the subset check), positional reassignment is reliable.
        SENTINEL_REATTACH = (
            f"\n# --- IntelliModel inference: restore sentinel before saving ---\n"
            f"if _inference_sentinel_vals is not None:\n"
            f"    try:\n"
            f"        {save_var}[{sentinel_col!r}] = ''\n"
            f"        if len({save_var}) > 0:\n"
            f"            {save_var}.iloc[-1, {save_var}.columns.get_loc({sentinel_col!r})] = {sentinel_val!r}\n"
            f"    except Exception:\n"
            f"        pass\n"
            f"# -------------------------------------------------------------\n"
        )
        # rfind("\n") returns the last newline BEFORE the match → +1 = line start
        line_start = patched.rfind("\n", 0, to_csv_match.start()) + 1
        patched = patched[:line_start] + SENTINEL_REATTACH + patched[line_start:]

    return patched


app = FastAPI(
    title="IntelliModel Prediction API",
    description=(
        "Generate predictions from the trained model. "
        "POST /predict_raw accepts original dataset features — preprocessing "
        "is applied automatically before prediction."
    ),
)

# Restrict CORS to explicit origins. A wildcard ("*") lets any website on the
# internet call this prediction API from a victim's browser. Override with
# DEPLOYMENT_CORS_ORIGINS (comma-separated); defaults to local dev origins.
_deploy_origins_env = os.getenv("DEPLOYMENT_CORS_ORIGINS", "").strip()
_deploy_allow_origins = (
    [o.strip() for o in _deploy_origins_env.split(",") if o.strip()]
    if _deploy_origins_env
    else [
        "http://localhost:5173",
        "http://localhost:8080",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:8080",
    ]
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_deploy_allow_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    """Request body: feature names as keys, numeric values. Extra keys are ignored."""

    class Config:
        extra = "allow"


class PredictResponse(BaseModel):
    prediction: Any  # float for regression, str/int for classification
    target_column: Optional[str] = None
    task_type: Optional[str] = None  # 'regression' | 'classification' | 'forecasting'


class FeaturesResponse(BaseModel):
    features: List[str]
    processed_output_report_path: str
    target_column: Optional[str] = None


class RawFeaturesResponse(BaseModel):
    features: List[str]
    target_column: Optional[str] = None
    original_report: Optional[Dict[str, Any]] = None


@app.on_event("startup")
def startup() -> None:
    """Load model and feature names from master memory and processed report on startup."""
    try:
        _ensure_loaded()
        print(
            f"[IntelliModel] Model loaded successfully. "
            f"Features: {_feature_names}. Target: {_target_column}. "
            f"Raw features: {_raw_feature_names}."
        )
    except Exception as e:
        print(
            f"[IntelliModel] WARNING: Model not loaded at startup — {e}\n"
            "  The server is running but /predict will return 503 until the model is available.\n"
            "  Complete the training step in the workflow first, then restart this server."
        )


@app.get("/features", response_model=FeaturesResponse)
def get_features() -> FeaturesResponse:
    """
    Return the list of feature names required for prediction, read from the
    preprocessed dataset report (path from master memory: processed_output_report_path).
    """
    try:
        _ensure_loaded()
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))
    return FeaturesResponse(
        features=_feature_names,
        processed_output_report_path=str(_report_path),
        target_column=_target_column,
    )


@app.get("/raw_features", response_model=RawFeaturesResponse)
def get_raw_features() -> RawFeaturesResponse:
    """
    Return the original (pre-preprocessing) feature names so callers know what
    raw values to supply to POST /predict_raw.
    """
    try:
        _ensure_loaded()
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))
    return RawFeaturesResponse(
        features=_raw_feature_names or [],
        target_column=_target_column,
        original_report=_original_report,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """
    Generate a prediction from the trained PKL model.
    Request body must contain the feature names returned by GET /features.
    """
    try:
        _ensure_loaded()
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))
    # Build feature vector in the order expected by the model
    data = request.model_dump(exclude_none=True)
    missing = [n for n in _feature_names if n not in data]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required features: {missing}. Required: {_feature_names}.",
        )
    try:
        X = [[float(data[name]) for name in _feature_names]]
    except (TypeError, ValueError) as e:
        raise HTTPException(
            status_code=400,
            detail=f"All feature values must be numeric. Expected features: {_feature_names}. Error: {e}",
        )
    pred_raw = _model.predict(X)
    pred_val = pred_raw[0]
    try:
        prediction_out: Any = float(pred_val)
    except (TypeError, ValueError):
        prediction_out = str(pred_val)
    return PredictResponse(
        prediction=prediction_out,
        target_column=_target_column,
    )


@app.post("/predict_raw", response_model=PredictResponse)
def predict_raw(request: PredictRequest) -> PredictResponse:
    """
    Accept original (raw) dataset features, run the preprocessing pipeline on
    them, then generate a prediction.  The caller sends the same column names
    that appear in the original CSV (before encoding/scaling).
    """
    try:
        _ensure_loaded()
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))

    data = request.model_dump(exclude_none=True)

    if not _raw_feature_names:
        raise HTTPException(
            status_code=503,
            detail="Raw feature names not loaded. Restart the server after training.",
        )

    missing = [n for n in _raw_feature_names if n not in data]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing raw features: {missing}. Required: {_raw_feature_names}.",
        )

    # Keep values as-is — dtype coercion to match training column types happens
    # inside _run_preprocessing_on_raw. Force-casting everything to float here
    # would break categorical features (e.g. "Male", "Urban") by raising ValueError
    # or silently producing NaN, which corrupts the preprocessing pipeline.
    raw_row: Dict[str, Any] = {name: data[name] for name in _raw_feature_names}

    try:
        processed_df = _run_preprocessing_on_raw(raw_row)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Preprocessing failed: {e}",
        )

    processed_cols = list(processed_df.columns)
    missing_model = [c for c in _feature_names if c not in processed_cols]
    if missing_model:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Preprocessing output is missing columns the model expects: {missing_model}. "
                f"Got: {processed_cols}"
            ),
        )

    try:
        X = processed_df[[c for c in _feature_names]].values[:1]
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Could not build feature matrix after preprocessing: {e}",
        )

    pred_raw = _model.predict(X)
    pred_val = pred_raw[0]

    # Support both regression (numeric) and classification (string/int label)
    try:
        prediction_out: Any = float(pred_val)
    except (TypeError, ValueError):
        prediction_out = str(pred_val)

    # Determine task_type for the response
    task_type = (
        _master_memory.get("task_type")
        or _original_report.get("task_type")
        if _master_memory and _original_report
        else None
    )

    return PredictResponse(
        prediction=prediction_out,
        target_column=_target_column,
        task_type=task_type,
    )


@app.get("/health")
def health() -> Dict[str, Any]:
    """Health check. Indicates whether model and report are loaded."""
    try:
        _ensure_loaded()
        return {"status": "ok", "model_loaded": True, "features_count": len(_feature_names)}
    except Exception as e:
        return {"status": "degraded", "model_loaded": False, "error": str(e)}


if __name__ == "__main__":
    import uvicorn
    # reload=False is intentional — see module-level docstring
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
